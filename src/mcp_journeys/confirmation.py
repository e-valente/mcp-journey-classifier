"""Predeclared frozen confirmation; historical folds are sensitivity only."""

from .evaluation import build_examples, timestamp, validate_split_manifest
from .features import EventEncoder
from .v2 import (
    _coverage,
    _digest,
    _encoder_state,
    _metrics,
    _predict,
    _reference_ids,
    _score,
    _training_digest,
    select_references,
    select_threshold,
)

FRESH_START = "2026-11-29T15:00:00Z"


def _fresh_guard(manifest):
    if timestamp(manifest["splits"]["test"]["from"]) < timestamp(FRESH_START):
        raise ValueError(
            "Confirmation requires a fresh test starting at or after 2026-11-29T15:00:00Z"
        )


def _fit_mp(train, anchors, length, m, reference_length, policy, cap):
    encoder = EventEncoder(include_time=True).fit(train)
    by_id = {r["session_id"]: r for r in train}
    references = {
        str(c): [
            (r["session_id"], encoder.transform(by_id[r["session_id"]]["events"]))
            for r in select_references(
                [r for r in anchors if r["label"] == c], policy, cap
            )
        ]
        for c in (0, 1)
    }
    return {
        "L": length,
        "m": m,
        "R": reference_length,
        "policy": policy,
        "reference_cap_per_class": cap,
        "threshold": 0.0,
        "encoder_state": _encoder_state(encoder),
        "encoder_fit_session_ids": sorted(by_id),
        "reference_session_ids": _reference_ids(references),
        "reference_arrays": {
            c: [{"session_id": sid, "values": array.tolist()} for sid, array in refs]
            for c, refs in references.items()
        },
    }


def _apply_mp(model, rows):
    import numpy as np

    state = model["encoder_state"]
    encoder = EventEncoder(include_time=state["include_time"])
    encoder.vocabulary, encoder.gap_scale = state["vocabulary"], state["gap_scale"]
    references = {
        c: [(r["session_id"], np.asarray(r["values"], dtype=float)) for r in refs]
        for c, refs in model["reference_arrays"].items()
    }
    return _predict(_score(rows, encoder, references, model["m"]), model["threshold"])


def _cohorts(events, ids, splits):
    allowed = set().union(*(ids[s] for s in splits))
    fitting = [e for e in events if e.get("candidate_session_id") in allowed]
    native = {}
    for length in (5, 10, 20):
        rows, _ = build_examples(fitting, length)
        native[length] = {
            split: [r for r in rows if r["session_id"] in ids[split]]
            for split in splits
        }
    common = {
        split: set.intersection(
            *(
                {r["session_id"] for r in native[length][split]}
                for length in (5, 10, 20)
            )
        )
        for split in splits
    }
    return native, common


def freeze_confirmation(events, manifest, v1_report=None):
    """Freeze state without scoring test; no public historical bypass."""
    events = list(events)
    validate_split_manifest(manifest, events)
    _fresh_guard(manifest)
    return _freeze(events, manifest, v1_report)


def _freeze(events, manifest, v1_report=None):
    """Internal fixed-fold path still performs full structural validation."""
    ids = validate_split_manifest(manifest, events)
    native, common = _cohorts(events, ids, ("train", "validation"))
    result = {
        "schema_version": 1,
        "protocol": {
            "label_rule_version": manifest["label_rule_version"],
            "training_bounds": {
                k: manifest["splits"]["train"][k] for k in ("from", "to")
            },
            "validation_bounds": {
                k: manifest["splits"]["validation"][k] for k in ("from", "to")
            },
            "common_validation_session_ids": sorted(common["validation"]),
            "common_training_session_ids": sorted(common["train"]),
            "min_recall": 0.5,
            "selection": "fixed_m5_zero; transitions_validation_threshold_only",
            "threshold_tie_break": "maximum precision, then recall, then threshold",
            "decision_rule": "score > threshold; tied scores remain grouped",
            "score_definition": "unscaled class-0 minus class-1 mean distance margin for MP; class-1 minus class-0 log joint for transitions; neither is probability",
            "independent_confirmation": False,
            "small_sample": True,
            "significance_established": False,
            "old_test_use": "full structural boundary evidence only; excluded before labels",
        },
        "status": "unavailable",
        "test_evaluated": False,
        "training_event_digest": _training_digest(events, ids["train"]),
        "training_session_ids": sorted(ids["train"]),
        "coverage": {
            "native": {
                str(length): {s: _coverage(rows, ids[s]) for s, rows in parts.items()}
                for length, parts in native.items()
            },
            "common": {
                s: _coverage(
                    [r for r in native[20][s] if r["session_id"] in common[s]], ids[s]
                )
                for s in common
            },
        },
        "models": {},
    }
    for split in ("train", "validation"):
        if {
            r["label"] for r in native[20][split] if r["session_id"] in common[split]
        } != {0, 1}:
            result["reason"] = f"common_{split}_requires_both_classes"
            return result
    from .transitions import fit_transition_model, score_transition_model

    common_train = [
        r for r in native[20]["train"] if r["session_id"] in common["train"]
    ]
    anchors = [r for r in native[10]["train"] if r["session_id"] in common["train"]]
    result["models"]["m5"] = _fit_mp(common_train, anchors, 10, 5, 20, "diverse", 20)
    result["models"]["v1"] = _fit_mp(
        native[5]["train"], native[5]["train"], 5, 3, 5, "earliest", 100
    )
    result["models"]["v1"]["provenance"] = "v1_style_refit"
    if v1_report is not None:
        original = v1_report.get("models", {}).get("plus_time", {})
        model = result["models"]["v1"]
        if (
            v1_report.get("checkpoint_events") != 5
            or v1_report.get("reference_cap_per_class") != 100
            or original.get("selected_m") != 3
            or original.get("include_time", True) is not True
            or original.get("train_vocabulary") != model["encoder_state"]["vocabulary"]
            or original.get("train_gap_scale") != model["encoder_state"]["gap_scale"]
            or original.get("reference_session_ids") != model["reference_session_ids"]
        ):
            raise ValueError("V1 report encoder/reference/configuration mismatch")
        model["provenance"] = "original_frozen_v1_verified"
        result["v1_report_sha256"] = _digest(v1_report)
    transition = fit_transition_model(native[10]["train"])
    val10 = [
        r for r in native[10]["validation"] if r["session_id"] in common["validation"]
    ]
    scored = score_transition_model(transition, val10)
    operating = select_threshold(
        [r["label"] for r in scored], [r["score"] for r in scored], 0.5
    )
    if operating["status"] != "available":
        result["reason"] = "transition_threshold_unavailable"
        return result
    result["models"]["transitions"] = {
        "L": 10,
        "state": transition,
        "threshold": operating["threshold"],
    }
    result["validation"] = {}
    for name, model in result["models"].items():
        rows = [
            r
            for r in native[model["L"]]["validation"]
            if r["session_id"] in common["validation"]
        ]
        records = (
            _predict(scored, model["threshold"])
            if name == "transitions"
            else _apply_mp(model, rows)
        )
        result["validation"][name] = {
            "predictions": records,
            "metrics": _metrics(records),
            "calibration": "in_sample_validation"
            if name == "transitions"
            else "fixed_zero_no_calibration",
        }
    result["training_majority_prediction"] = int(
        sum(r["label"] for r in native[10]["train"]) > len(native[10]["train"]) / 2
    )
    result["status"] = "frozen"
    result["state_sha256"] = _digest(result)
    return result


def evaluate_confirmation(frozen, events, manifest):
    """Apply serialized state only, on a common fresh L10-eligible population."""
    events = list(events)
    validate_split_manifest(manifest, events)
    _fresh_guard(manifest)
    return _evaluate(frozen, events, manifest)


def _evaluate(frozen, events, manifest):
    from .transitions import score_transition_model

    ids = validate_split_manifest(manifest, events)
    if frozen.get("status") != "frozen":
        return {
            "status": "unavailable",
            "reason": "freeze_unavailable",
            "test_evaluated": False,
        }
    if frozen.get("schema_version") != 1 or frozen.get("state_sha256") != _digest(
        {k: v for k, v in frozen.items() if k != "state_sha256"}
    ):
        raise ValueError("Frozen state integrity mismatch")
    if sorted(ids["train"]) != frozen["training_session_ids"]:
        raise ValueError("Frozen training membership changed")
    if _training_digest(events, ids["train"]) != frozen["training_event_digest"]:
        raise ValueError("Frozen training event digest mismatch")
    for name in ("m5", "v1"):
        model = frozen["models"][name]
        for c in ("0", "1"):
            refs = model["reference_session_ids"][c]
            if (
                not refs
                or not set(refs) <= ids["train"]
                or refs != [r["session_id"] for r in model["reference_arrays"][c]]
            ):
                raise ValueError("Frozen reference ownership mismatch")
    if (
        not set(frozen["models"]["transitions"]["state"]["training_session_ids"])
        <= ids["train"]
    ):
        raise ValueError("Frozen transition training ownership mismatch")
    test = [e for e in events if e.get("candidate_session_id") in ids["test"]]
    cohorts = {length: build_examples(test, length)[0] for length in (5, 10)}
    common = {r["session_id"] for r in cohorts[10]}
    result = {
        "schema_version": 1,
        "status": "completed_observational_evaluation",
        "test_evaluated": True,
        "common_test_session_ids": sorted(common),
        "test_coverage_by_checkpoint": {
            str(length): _coverage(rows, ids["test"])
            for length, rows in cohorts.items()
        },
        "models": {},
        "small_sample": True,
        "significance_established": False,
        "majority_baseline": {
            "constant_prediction": frozen["training_majority_prediction"]
        },
    }
    for name, model in frozen["models"].items():
        rows = [r for r in cohorts[model["L"]] if r["session_id"] in common]
        records = (
            []
            if not rows
            else (
                _predict(
                    score_transition_model(model["state"], rows), model["threshold"]
                )
                if name == "transitions"
                else _apply_mp(model, rows)
            )
        )
        result["models"][name] = {
            "predictions": records,
            "metrics": _metrics(records),
            "threshold": model["threshold"],
        }
    majority = frozen["training_majority_prediction"]
    baseline = [
        {
            "session_id": r["session_id"],
            "label": r["label"],
            "score": float(majority),
            "prediction": majority,
        }
        for r in cohorts[10]
    ]
    result["majority_baseline"]["metrics"] = _metrics(baseline)
    if result["models"]["m5"]["metrics"]["status"] != "available":
        result.update(status="unavailable", reason="common_test_requires_both_classes")
    return result


def run_temporal_diagnostics(events, manifest):
    """Two predeclared UTC folds using original TRAIN IDs only, not confirmation."""
    from .evaluation import LABEL_RULE

    events = list(events)
    original = validate_split_manifest(manifest, events)
    source = [e for e in events if e.get("candidate_session_id") in original["train"]]
    bounds = {}
    for event in source:
        sid = event["candidate_session_id"]
        start, end = (
            timestamp(event["start_timestamp"]),
            timestamp(event["end_timestamp"]),
        )
        if sid not in bounds:
            bounds[sid] = (start, end)
        else:
            bounds[sid] = (min(start, bounds[sid][0]), max(end, bounds[sid][1]))
    intervals = (
        (
            "2026-10-30T00:00:00Z",
            "2026-10-31T00:00:00Z",
            "2026-10-31T08:00:00Z",
            "2026-10-31T16:00:00Z",
        ),
        (
            "2026-10-30T00:00:00Z",
            "2026-10-31T08:00:00Z",
            "2026-10-31T16:00:00Z",
            "2026-11-01T00:00:00Z",
        ),
    )
    result = {
        "schema_version": 1,
        "status": "completed_historical_sensitivity",
        "independent_confirmation": False,
        "historically_seen_training": True,
        "selection_from_results": False,
        "source_training_session_ids": sorted(original["train"]),
        "source_training_event_digest": _training_digest(source, original["train"]),
        "folds": [],
    }
    for index, cuts in enumerate(intervals, 1):
        splits = {}
        for name, start, end in zip(("train", "validation", "test"), cuts, cuts[1:]):
            splits[name] = {
                "from": start,
                "to": end,
                "session_ids": sorted(
                    sid
                    for sid, (a, b) in bounds.items()
                    if a >= timestamp(start)
                    and a < timestamp(end)
                    and b < timestamp(end)
                ),
            }
        fold_manifest = {
            "schema_version": 1,
            "label_rule_version": LABEL_RULE,
            "split_strategy": "chronological_candidate_session_disjoint",
            "splits": splits,
        }
        included = set().union(*(set(p["session_ids"]) for p in splits.values()))
        purged = sorted(
            sid
            for sid, (a, b) in bounds.items()
            if sid not in included and any(a < timestamp(cut) <= b for cut in cuts)
        )
        frozen = _freeze(source, fold_manifest)
        evaluation = _evaluate(frozen, source, fold_manifest)
        result["folds"].append(
            {
                "fold_id": index,
                "manifest": fold_manifest,
                "purged_session_ids": purged,
                "outside_fold_session_ids": sorted(
                    set(bounds) - included - set(purged)
                ),
                "frozen": frozen,
                "evaluation": evaluation,
                "status": evaluation["status"],
                "coverage": {
                    **frozen["coverage"]["common"],
                    "test": _coverage(
                        build_examples(
                            [
                                e
                                for e in source
                                if e["candidate_session_id"]
                                in set(splits["test"]["session_ids"])
                            ],
                            10,
                        )[0],
                        splits["test"]["session_ids"],
                    ),
                },
            }
        )
    result["available_folds"] = sum(
        fold["status"] == "completed_observational_evaluation"
        for fold in result["folds"]
    )
    return result
