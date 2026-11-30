"""Frozen representation-only research experiment; no holdout-driven tuning."""

import numpy as np

from .evaluation import LABEL_RULE, build_examples, timestamp, validate_split_manifest
from .matrix_profile import class_profile
from .v2 import _digest, _metrics, _training_digest

canonical_digest = _digest

VARIANTS = ("raw", "semantic", "semantic_behavior")


def _selection_criterion():
    return {
        "partition": "validation",
        "primary_metric": "average_precision",
        "primary_direction": "maximize",
        "secondary_metric": "balanced_accuracy",
        "secondary_direction": "maximize",
        "tie_break_order": list(VARIANTS),
    }


def _config(config):
    defaults = {
        "checkpoint": 5,
        "m": 3,
        "reference_cap": 100,
        "variants": list(VARIANTS),
    }
    if config is not None:
        if not isinstance(config, dict) or set(config) - set(defaults):
            raise ValueError("Unsupported fixed experiment configuration")
        defaults.update(config)
    if any(type(defaults[k]) is not int for k in ("checkpoint", "m", "reference_cap")):
        raise ValueError("Checkpoint, m and reference cap must be integers")
    if (
        not 3 <= defaults["m"] <= defaults["checkpoint"]
        or not 1 <= defaults["reference_cap"] <= 100
    ):
        raise ValueError("Require 3 <= m <= checkpoint and 1 <= reference_cap <= 100")
    variants = defaults["variants"]
    if (
        not isinstance(variants, (list, tuple))
        or not variants
        or any(v not in VARIANTS for v in variants)
        or len(set(variants)) != len(variants)
    ):
        raise ValueError("Require unique supported variants")
    defaults["variants"] = list(variants)
    return defaults


def freeze_semantic_experiment(events, manifest, config=None):
    """Fit on TRAIN; choose representation on VALIDATION, never score TEST."""
    config = _config(config)
    events = list(events)
    ids = validate_split_manifest(manifest, events)
    fitting = [
        e
        for e in events
        if e.get("candidate_session_id") in ids["train"] | ids["validation"]
    ]
    examples, skipped = build_examples(fitting, config["checkpoint"])
    splits = {
        name: [e for e in examples if e["session_id"] in ids[name]]
        for name in ("train", "validation")
    }
    result = {
        "schema_version": 1,
        "status": "unavailable",
        "label_rule_version": LABEL_RULE,
        "config": config,
        "selection_criterion": _selection_criterion(),
        "test_evaluated": False,
        "selected_variant": None,
        "training_session_ids": sorted(ids["train"]),
        "training_event_digest": _training_digest(events, ids["train"]),
        "training_prefix_session_ids": sorted(e["session_id"] for e in splits["train"]),
        "validation_session_ids": sorted(e["session_id"] for e in splits["validation"]),
        "coverage": {
            name: _coverage(rows, ids[name], skipped) for name, rows in splits.items()
        },
        "models": {},
    }
    if {e["label"] for e in splits["train"]} != {0, 1}:
        result["reason"] = "training_requires_both_classes"
    elif {e["label"] for e in splits["validation"]} != {0, 1}:
        result["reason"] = "validation_requires_both_classes"
    else:
        from .semantic_features import SemanticEventEncoder

        train, validation = splits["train"], splits["validation"]
        candidates = _reference_rows(train, config["reference_cap"])
        for name in config["variants"]:
            encoder = SemanticEventEncoder(representation=name, include_time=True).fit(
                train
            )
            references = {
                c: [(e["session_id"], encoder.transform(e["events"])) for e in rows]
                for c, rows in candidates.items()
            }
            predictions = _score(validation, encoder, references, config["m"])
            result["models"][name] = {
                "representation": name,
                "include_time": True,
                "channel_weights": "unit",
                "threshold": 0,
                "m": config["m"],
                "checkpoint": config["checkpoint"],
                "encoder_state": encoder.state_dict(),
                "channel_names": list(encoder.channel_names_),
                "fit_session_ids": result["training_prefix_session_ids"],
                "fit_prefix_digest": canonical_digest(train),
                "fit_encoding_digest": _fit_encoding_digest(train, encoder),
                "training_event_digest": result["training_event_digest"],
                "reference_session_ids": {
                    c: [sid for sid, _ in rows] for c, rows in references.items()
                },
                "references": {
                    c: [
                        {"session_id": sid, "array": array.tolist()}
                        for sid, array in rows
                    ]
                    for c, rows in references.items()
                },
                "validation_predictions": predictions,
                "validation_metrics": _metrics(predictions),
            }
        result.update(status="frozen", selected_variant=_winner(result["models"]))
    return _seal(result)


def _fit_encoding_digest(train, encoder):
    return canonical_digest(
        [
            {
                "session_id": e["session_id"],
                "array": encoder.transform(e["events"]).tolist(),
            }
            for e in train
        ]
    )


def _reference_rows(train, cap):
    return {
        str(c): sorted(
            (e for e in train if e["label"] == c),
            key=lambda e: (timestamp(e["checkpoint_timestamp"]), e["session_id"]),
        )[:cap]
        for c in (0, 1)
    }


def _winner(models):
    return max(
        models,
        key=lambda name: (
            models[name]["validation_metrics"]["average_precision"],
            models[name]["validation_metrics"]["balanced_accuracy"],
            -VARIANTS.index(name),
        ),
    )


def _score(rows, encoder, references, m):
    predictions = []
    for row in rows:
        query = encoder.transform(row["events"])
        profiles = {c: class_profile(query, references[c], m) for c in ("0", "1")}
        score = profiles["0"]["mean_distance"] - profiles["1"]["mean_distance"]
        if not np.isfinite(score):
            raise ValueError("Nonfinite frozen experiment score")
        predictions.append(
            {
                "session_id": row["session_id"],
                "label": row["label"],
                "checkpoint_timestamp": row["checkpoint_timestamp"],
                "prediction": int(score > 0),
                "score": float(score),
                "class_profiles": profiles,
            }
        )
    return predictions


def evaluate_semantic_selection(frozen, events, manifest):
    """Restore serialized encoders without fitting; score the fixed TEST cohort."""
    from .semantic_features import SemanticEventEncoder

    events = list(events)
    ids = validate_split_manifest(manifest, events)
    if frozen.get("state_sha256") != canonical_digest(
        {k: v for k, v in frozen.items() if k != "state_sha256"}
    ):
        raise ValueError("Frozen state SHA256 integrity mismatch")
    if frozen.get("selection_criterion") != _selection_criterion():
        raise ValueError("Unsupported frozen selection criterion metadata")
    config = _config(frozen["config"])
    if (
        frozen.get("schema_version") != 1
        or frozen.get("test_evaluated") is not False
        or frozen.get("label_rule_version") != LABEL_RULE
    ):
        raise ValueError("Unsupported frozen state metadata")
    if (
        sorted(ids["train"]) != frozen["training_session_ids"]
        or _training_digest(events, ids["train"]) != frozen["training_event_digest"]
    ):
        raise ValueError("Frozen training membership/event digest mismatch")
    if frozen["status"] == "unavailable":
        return {
            "schema_version": 1,
            "status": "unavailable",
            "reason": frozen["reason"],
            "selected_variant": None,
            "models": {},
            "state_sha256": frozen["state_sha256"],
            "test_evaluated": False,
        }
    if (
        frozen["status"] != "frozen"
        or set(frozen["models"]) != set(config["variants"])
        or frozen["selected_variant"] != _winner(frozen["models"])
    ):
        raise ValueError("Frozen selection/model mismatch")
    train_events = [e for e in events if e.get("candidate_session_id") in ids["train"]]
    train, _ = build_examples(train_events, config["checkpoint"])
    if sorted(e["session_id"] for e in train) != frozen[
        "training_prefix_session_ids"
    ] or {e["label"] for e in train} != {0, 1}:
        raise ValueError("Frozen training prefix membership mismatch")
    candidates = _reference_rows(train, config["reference_cap"])
    test_events = [e for e in events if e.get("candidate_session_id") in ids["test"]]
    test, skipped = build_examples(test_events, config["checkpoint"])
    result = {
        "schema_version": 1,
        "status": "completed_observational_evaluation",
        "selected_variant": frozen["selected_variant"],
        "state_sha256": frozen["state_sha256"],
        "test_evaluated": True,
        "coverage": _coverage(test, ids["test"], skipped),
        "source_exposure": "already_known_retrospective_research; not independent confirmation",
        "automatic_promotion": False,
        "models": {},
    }
    restored = {}
    for name in config["variants"]:
        model = frozen["models"][name]
        expected_metadata = {
            "representation": name,
            "include_time": True,
            "channel_weights": "unit",
            "threshold": 0,
            "m": config["m"],
            "checkpoint": config["checkpoint"],
            "fit_session_ids": frozen["training_prefix_session_ids"],
            "fit_prefix_digest": canonical_digest(train),
            "training_event_digest": frozen["training_event_digest"],
            "reference_session_ids": {
                c: [e["session_id"] for e in rows] for c, rows in candidates.items()
            },
        }
        if any(model.get(k) != value for k, value in expected_metadata.items()):
            raise ValueError("Frozen model training/reference/config metadata mismatch")
        records = model["validation_predictions"]
        if (
            sorted(e["session_id"] for e in records) != frozen["validation_session_ids"]
            or model["validation_metrics"] != _metrics(records)
            or any(e["prediction"] != int(e["score"] > 0) for e in records)
        ):
            raise ValueError("Frozen validation records/metrics mismatch")
        encoder = SemanticEventEncoder.from_state(model["encoder_state"])
        if (
            encoder.representation != name
            or encoder.include_time is not True
            or list(encoder.channel_names_) != model["channel_names"]
        ):
            raise ValueError("Frozen encoder channel/representation metadata mismatch")
        if _fit_encoding_digest(train, encoder) != model.get("fit_encoding_digest"):
            raise ValueError("Frozen encoder fit encoding digest mismatch")
        references = {
            c: [
                (e["session_id"], np.asarray(e["array"], dtype=float))
                for e in model["references"][c]
            ]
            for c in ("0", "1")
        }
        for c, rows in candidates.items():
            if [sid for sid, _ in references[c]] != expected_metadata[
                "reference_session_ids"
            ][c]:
                raise ValueError("Frozen reference ownership/order mismatch")
            for row, (_, array) in zip(rows, references[c]):
                expected = encoder.transform(row["events"])
                if (
                    array.shape != expected.shape
                    or not np.all(np.isfinite(array))
                    or not np.array_equal(array, expected)
                ):
                    raise ValueError("Frozen reference array/encoder mismatch")
        restored[name] = (encoder, references)
    for name, (encoder, references) in restored.items():
        predictions = _score(test, encoder, references, config["m"])
        result["models"][name] = {
            "predictions": predictions,
            "metrics": _metrics(predictions),
        }
    if {e["label"] for e in test} != {0, 1}:
        result.update(status="unavailable", reason="test_requires_both_classes")
    return result


def _seal(payload):
    payload["state_sha256"] = canonical_digest(payload)
    return payload


def _coverage(rows, declared, skipped):
    skipped = [e for e in skipped if e["session_id"] in declared]
    return {
        "declared_sessions": len(declared),
        "eligible_sessions": len(rows),
        "class_counts": {str(c): sum(e["label"] == c for e in rows) for c in (0, 1)},
        "session_ids": sorted(e["session_id"] for e in rows),
        "skipped_sessions": len(skipped),
        "skipped_class_counts": {
            str(c): sum(e["label"] == c for e in skipped) for c in (0, 1)
        },
        "skipped": skipped,
    }
