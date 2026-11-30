"""Frozen TRAIN-only raw shapelet distances and L2 logistic selection."""

import numpy as np

from .evaluation import LABEL_RULE, build_examples, validate_split_manifest
from .semantic_experiment import _coverage
from .v2 import _digest, _training_digest


def _criterion():
    return {
        "partition": "validation",
        "primary_metric": "average_precision",
        "primary_direction": "maximize",
        "secondary_metric": "balanced_accuracy",
        "secondary_direction": "maximize",
        "tie_break": "smaller C",
    }


def _config(config):
    result = dict(
        checkpoint=5, m=3, candidate_cap=32, per_class=4, C_grid=[0.1, 1.0, 10.0]
    )
    if config is not None:
        if not isinstance(config, dict) or set(config) - set(result):
            raise ValueError("Unsupported configuration")
        result.update(config)
    if any(
        type(result[k]) is not int
        for k in ("checkpoint", "m", "candidate_cap", "per_class")
    ):
        raise ValueError("Integer configuration required")
    if not (
        3 <= result["m"] <= result["checkpoint"]
        and 1 <= result["candidate_cap"] <= 32
        and 1 <= result["per_class"] <= 4
    ):
        raise ValueError("Configuration outside fixed bounds")
    grid = result["C_grid"]
    if (
        not isinstance(grid, (list, tuple))
        or not grid
        or any(
            type(c) not in (int, float) or not np.isfinite(c) or c <= 0 for c in grid
        )
        or len(set(grid)) != len(grid)
    ):
        raise ValueError("C_grid requires unique finite positive numbers")
    result["C_grid"] = [float(c) for c in grid]
    return result


def _seal(result):
    result["state_sha256"] = _digest(result)
    return result


def freeze_shapelet_experiment(events, manifest, config=None):
    """Freeze TRAIN state and validation-only C selection; never score TEST."""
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
    result = dict(
        schema_version=1,
        status="unavailable",
        label_rule_version=LABEL_RULE,
        config=config,
        selection_criterion=_criterion(),
        test_evaluated=False,
        selected_C=None,
        training_session_ids=sorted(ids["train"]),
        training_event_digest=_training_digest(events, ids["train"]),
        training_prefix_session_ids=sorted(e["session_id"] for e in splits["train"]),
        validation_session_ids=sorted(e["session_id"] for e in splits["validation"]),
        coverage={
            name: _coverage(rows, ids[name], skipped) for name, rows in splits.items()
        },
        encoder_state=None,
        channel_names=[],
        fit_encoding_digest=None,
        discovery=None,
        scaler_state=None,
        training_features_digest=None,
        models={},
    )
    if any(sum(e["label"] == c for e in splits["train"]) < 2 for c in (0, 1)):
        result["reason"] = "training_requires_two_sessions_per_class"
    elif {e["label"] for e in splits["validation"]} != {0, 1}:
        result["reason"] = "validation_requires_both_classes"
    else:
        _fit(result, splits["train"], splits["validation"])
    return _seal(result)


def evaluate_shapelet_selection(frozen, events, manifest):
    """Validate frozen evidence and score only the selected C without fitting."""
    required = {
        "schema_version",
        "status",
        "label_rule_version",
        "config",
        "selection_criterion",
        "test_evaluated",
        "selected_C",
        "training_session_ids",
        "training_event_digest",
        "training_prefix_session_ids",
        "validation_session_ids",
        "coverage",
        "encoder_state",
        "channel_names",
        "fit_encoding_digest",
        "discovery",
        "scaler_state",
        "training_features_digest",
        "models",
        "state_sha256",
    }
    if not isinstance(frozen, dict) or not required <= set(frozen):
        raise ValueError("Missing required frozen state fields")
    try:
        return _evaluate(frozen, events, manifest)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed frozen state evidence") from exc


def _evaluate(frozen, events, manifest):
    events = list(events)
    ids = validate_split_manifest(manifest, events)
    if frozen.get("state_sha256") != _digest(
        {k: v for k, v in frozen.items() if k != "state_sha256"}
    ):
        raise ValueError("Frozen state SHA256 integrity mismatch")
    if (
        type(frozen.get("schema_version")) is not int
        or frozen.get("schema_version") != 1
        or frozen.get("label_rule_version") != LABEL_RULE
        or frozen.get("test_evaluated") is not False
        or frozen.get("selection_criterion") != _criterion()
    ):
        raise ValueError("Unsupported frozen metadata/selection criterion")
    if _config(frozen["config"]) != frozen["config"]:
        raise ValueError("Frozen configuration must be complete")
    if (
        sorted(ids["train"]) != frozen["training_session_ids"]
        or _training_digest(events, ids["train"]) != frozen["training_event_digest"]
    ):
        raise ValueError("Frozen training membership/event digest mismatch")
    report = dict(
        status="unavailable",
        selected_C=frozen["selected_C"],
        state_sha256=frozen["state_sha256"],
        test_evaluated=False,
        coverage={},
        predictions=[],
        metrics=None,
        source_exposure="already_known_retrospective_research; not independent confirmation",
        automatic_promotion=False,
    )
    if frozen["status"] == "unavailable":
        train, _ = build_examples(
            [e for e in events if e.get("candidate_session_id") in ids["train"]],
            frozen["config"]["checkpoint"],
        )
        reason = (
            "training_requires_two_sessions_per_class"
            if any(sum(r["label"] == c for r in train) < 2 for c in (0, 1))
            else "validation_requires_both_classes"
        )
        if (
            frozen["reason"] != reason
            or frozen["selected_C"] is not None
            or frozen["models"] != {}
            or frozen["encoder_state"] is not None
            or frozen["discovery"] is not None
            or frozen["scaler_state"] is not None
            or sorted(r["session_id"] for r in train)
            != frozen["training_prefix_session_ids"]
        ):
            raise ValueError("Inconsistent unavailable frozen evidence")
        report["reason"] = frozen["reason"]
        return report
    from .semantic_features import SemanticEventEncoder
    from .shapelets import shapelet_features
    from .v2 import _metrics

    if frozen["status"] != "frozen":
        raise ValueError("Unsupported frozen status")
    encoder = SemanticEventEncoder.from_state(frozen["encoder_state"])
    _validate_fitted_state(frozen, events, ids, encoder)
    test, skipped = build_examples(
        [e for e in events if e.get("candidate_session_id") in ids["test"]],
        frozen["config"]["checkpoint"],
    )
    X, matches = shapelet_features(
        _encoded(test, encoder), frozen["discovery"]["selected"]
    )
    predictions = _predictions(
        test,
        X,
        matches,
        frozen["scaler_state"],
        frozen["models"][str(float(frozen["selected_C"]))],
    )
    report.update(
        status="completed_observational_evaluation",
        test_evaluated=True,
        coverage=_coverage(test, ids["test"], skipped),
        predictions=predictions,
        metrics=_metrics(predictions),
    )
    if {r["label"] for r in test} != {0, 1}:
        report.update(status="unavailable", reason="test_requires_both_classes")
    return report


def _validate_fitted_state(frozen, events, ids, encoder):
    from .shapelets import shapelet_features
    from .v2 import _metrics

    config = frozen["config"]
    train, skipped = build_examples(
        [e for e in events if e.get("candidate_session_id") in ids["train"]],
        config["checkpoint"],
    )
    if frozen["coverage"]["train"] != _coverage(train, ids["train"], skipped):
        raise ValueError("Frozen training coverage mismatch")
    if sorted(r["session_id"] for r in train) != frozen[
        "training_prefix_session_ids"
    ] or any(sum(r["label"] == c for r in train) < 2 for c in (0, 1)):
        raise ValueError("Frozen training prefix mismatch")
    if (
        encoder.representation != "raw"
        or encoder.include_time is not True
        or list(encoder.channel_names_) != frozen["channel_names"]
    ):
        raise ValueError("Frozen encoder metadata mismatch")
    encoded = _encoded(train, encoder)
    if _encoding_digest(train, encoded) != frozen["fit_encoding_digest"]:
        raise ValueError("Frozen training encoding mismatch")
    _validate_discovery(frozen["discovery"], train, encoded, config)
    X, _ = shapelet_features(encoded, frozen["discovery"]["selected"])
    if _digest(X.tolist()) != frozen["training_features_digest"]:
        raise ValueError("Frozen training feature digest mismatch")
    state = frozen["scaler_state"]
    mean, var = np.mean(X, axis=0), np.var(X, axis=0)
    scale = np.sqrt(var)
    scale[scale == 0] = 1
    if state.get("n_samples_seen") != len(train) or any(
        np.asarray(state.get(k)).shape != (X.shape[1],)
        or not np.all(np.isfinite(state[k]))
        or not np.allclose(state[k], expected, rtol=1e-12, atol=1e-12)
        for k, expected in (("mean", mean), ("var", var), ("scale", scale))
    ):
        raise ValueError("Frozen scaler statistics mismatch")
    models = frozen["models"]
    if set(models) != {str(float(c)) for c in config["C_grid"]}:
        raise ValueError("Frozen model grid mismatch")
    baseline_records = None
    for key, model in models.items():
        coef = np.asarray(model.get("coef"))
        convergence = model.get("convergence", {})
        if (
            model.get("classifier") != _classifier_metadata()
            or model.get("C") != float(key)
            or model.get("classes") != [0, 1]
            or model.get("threshold") != 0
            or coef.shape != (X.shape[1],)
            or not np.all(np.isfinite(coef))
            or type(model.get("intercept")) not in (float, int)
            or not np.isfinite(model["intercept"])
            or convergence.get("converged") is not True
            or not isinstance(convergence.get("n_iter"), list)
            or len(convergence["n_iter"]) != 1
            or type(convergence["n_iter"][0]) is not int
            or not 0 <= convergence["n_iter"][0] < 2000
        ):
            raise ValueError(
                "Frozen classifier metadata/dimensions/convergence mismatch"
            )
        records = model["validation_predictions"]
        if frozen["coverage"]["validation"] != _coverage(
            records, ids["validation"], frozen["coverage"]["validation"]["skipped"]
        ):
            raise ValueError("Frozen validation coverage mismatch")
        if (
            sorted(r["session_id"] for r in records) != frozen["validation_session_ids"]
            or not set(frozen["validation_session_ids"]) <= ids["validation"]
            or {r["label"] for r in records} != {0, 1}
        ):
            raise ValueError("Frozen validation membership/classes mismatch")
        for row in records:
            distances = np.asarray(row["distances"], dtype=float)
            matches = row["matches"]
            if (
                distances.shape != coef.shape
                or not np.all(np.isfinite(distances))
                or np.any(distances < 0)
                or len(matches) != len(coef)
                or any(
                    m["distance"] != d
                    or type(m["offset"]) is not int
                    or not 0 <= m["offset"] <= config["checkpoint"] - config["m"]
                    for m, d in zip(matches, distances)
                )
            ):
                raise ValueError("Frozen validation feature evidence mismatch")
            expected = float(
                ((distances - state["mean"]) / state["scale"]) @ coef
                + model["intercept"]
            )
            if (
                not np.isfinite(row["score"])
                or not np.isclose(row["score"], expected, rtol=1e-12, atol=1e-12)
                or row["prediction"] != int(expected > 0)
            ):
                raise ValueError("Frozen validation score mismatch")
        evidence = [
            {k: v for k, v in r.items() if k not in ("score", "prediction")}
            for r in records
        ]
        if baseline_records is not None and evidence != baseline_records:
            raise ValueError("Frozen validation shared cohort/features mismatch")
        baseline_records = evidence
        if model["validation_metrics"] != _metrics(records):
            raise ValueError("Frozen validation metrics mismatch")
    if frozen["selected_C"] != _winner(models):
        raise ValueError("Frozen selected C mismatch")


def _validate_discovery(discovery, train, encoded, config):
    from .evaluation import timestamp
    from .matrix_profile import joint_distance_profile

    m = config["m"]
    by_id = {r["session_id"]: (r, a) for r, a in zip(train, encoded)}
    sources = {
        str(c): sorted(
            (r for r in train if r["label"] == c),
            key=lambda r: (timestamp(r["checkpoint_timestamp"]), r["session_id"]),
        )[: config["candidate_cap"]]
        for c in (0, 1)
    }
    if discovery.get("m") != m or discovery.get("candidate_session_ids") != {
        c: [r["session_id"] for r in rows] for c, rows in sources.items()
    }:
        raise ValueError("Frozen candidate chronological cap policy mismatch")
    identities = []
    for c, rows in sources.items():
        seen = set()
        for row in rows:
            array = by_id[row["session_id"]][1]
            for offset in range(array.shape[1] - m + 1):
                key = _digest(array[:, offset : offset + m].tolist())
                if key not in seen:
                    seen.add(key)
                    identities.append((row["session_id"], offset, int(c)))
    candidates = discovery["candidates"]
    if [
        (r["source_session_id"], r["source_offset"], r["source_class"])
        for r in candidates
    ] != identities:
        raise ValueError("Frozen candidate ownership/dedup identity mismatch")
    for candidate in candidates:
        row, array = by_id[candidate["source_session_id"]]
        offset = candidate["source_offset"]
        if candidate["source_checkpoint_timestamp"] != row[
            "checkpoint_timestamp"
        ] or not np.array_equal(candidate["array"], array[:, offset : offset + m]):
            raise ValueError("Frozen candidate source array mismatch")
        for relation, label in (
            ("within", row["label"]),
            ("between", 1 - row["label"]),
        ):
            neighbors = []
            for reference, reference_array in zip(train, encoded):
                if (
                    reference["label"] != label
                    or reference["session_id"] == row["session_id"]
                ):
                    continue
                profile = joint_distance_profile(candidate["array"], reference_array)
                best = int(np.argmin(profile))
                neighbors.append((float(profile[best]), reference["session_id"], best))
            distance, sid, best = min(neighbors)
            if candidate[relation + "_distance"] != distance or candidate[
                relation + "_neighbor"
            ] != dict(session_id=sid, offset=best):
                raise ValueError("Frozen candidate neighbor evidence mismatch")
        if (
            candidate["contrast"]
            != candidate["between_distance"] - candidate["within_distance"]
        ):
            raise ValueError("Frozen candidate contrast mismatch")
    expected, seen = [], set()
    for c in (0, 1):
        ranked = sorted(
            (r for r in candidates if r["source_class"] == c),
            key=lambda r: (
                -r["contrast"],
                r["within_distance"],
                timestamp(r["source_checkpoint_timestamp"]),
                r["source_session_id"],
                r["source_offset"],
            ),
        )
        count = 0
        for candidate in ranked:
            key = _digest(candidate["array"])
            if key in seen:
                continue
            seen.add(key)
            expected.append(candidate)
            count += 1
            if count == config["per_class"]:
                break
    if not expected or discovery["selected"] != expected:
        raise ValueError("Frozen selected shapelet rank/dedup identity mismatch")


def _encoded(rows, encoder):
    return [encoder.transform(row["events"]) for row in rows]


def _encoding_digest(rows, encoded):
    return _digest(
        [
            dict(session_id=r["session_id"], array=a.tolist())
            for r, a in zip(rows, encoded)
        ]
    )


def _classifier_metadata():
    return dict(
        estimator="sklearn.linear_model.LogisticRegression",
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2000,
        tol=1e-8,
        random_state=0,
        fit_intercept=True,
        score="decision_function",
        prediction_rule="score > 0",
        probability_calibration=False,
        feature_contract="raw_train_shapelet_distance; TRAIN StandardScaler; unit_channel_weights",
    )


def _predictions(rows, X, matches, scaler, model):
    scores = ((X - scaler["mean"]) / scaler["scale"]) @ np.asarray(
        model["coef"]
    ) + model["intercept"]
    if not np.all(np.isfinite(scores)):
        raise ValueError("Nonfinite classifier scores")
    return [
        dict(
            session_id=r["session_id"],
            label=r["label"],
            checkpoint_timestamp=r["checkpoint_timestamp"],
            score=float(s),
            prediction=int(s > 0),
            distances=x.tolist(),
            matches=match,
        )
        for r, x, match, s in zip(rows, X, matches, scores)
    ]


def _winner(models):
    return float(
        max(
            models,
            key=lambda k: (
                models[k]["validation_metrics"]["average_precision"],
                models[k]["validation_metrics"]["balanced_accuracy"],
                -float(k),
            ),
        )
    )


def _fit(result, train, validation):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from .semantic_features import SemanticEventEncoder
    from .shapelets import discover_shapelets, shapelet_features
    from .v2 import _metrics

    config = result["config"]
    encoder = SemanticEventEncoder(representation="raw", include_time=True).fit(train)
    encoded = _encoded(train, encoder)
    discovery = discover_shapelets(
        train,
        encoded,
        m=config["m"],
        candidate_cap=config["candidate_cap"],
        per_class=config["per_class"],
    )
    if not discovery["selected"]:
        result["reason"] = "no_selected_shapelets"
        return
    X, _ = shapelet_features(encoded, discovery["selected"])
    V, matches = shapelet_features(_encoded(validation, encoder), discovery["selected"])
    scaler = StandardScaler().fit(X)
    state = dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        var=scaler.var_.tolist(),
        n_samples_seen=int(scaler.n_samples_seen_),
    )
    result.update(
        encoder_state=encoder.state_dict(),
        channel_names=list(encoder.channel_names_),
        fit_encoding_digest=_encoding_digest(train, encoded),
        discovery=discovery,
        scaler_state=state,
        training_features_digest=_digest(X.tolist()),
    )
    for C in config["C_grid"]:
        classifier = LogisticRegression(
            C=C,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=2000,
            tol=1e-8,
            random_state=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                classifier.fit(scaler.transform(X), [r["label"] for r in train])
            except ConvergenceWarning as exc:
                raise ValueError("Logistic classifier did not converge") from exc
        if np.any(classifier.n_iter_ >= 2000):
            raise ValueError("Logistic classifier exhausted iteration limit")
        model = dict(
            C=C,
            coef=classifier.coef_[0].tolist(),
            intercept=float(classifier.intercept_[0]),
            classes=classifier.classes_.tolist(),
            threshold=0,
            classifier=_classifier_metadata(),
            convergence=dict(converged=True, n_iter=classifier.n_iter_.tolist()),
        )
        predictions = _predictions(validation, V, matches, state, model)
        if not np.allclose(
            [p["score"] for p in predictions],
            classifier.decision_function(scaler.transform(V)),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError("Serialized classifier score mismatch")
        model.update(
            validation_predictions=predictions, validation_metrics=_metrics(predictions)
        )
        result["models"][str(float(C))] = model
    result.update(status="frozen", selected_C=_winner(result["models"]))
