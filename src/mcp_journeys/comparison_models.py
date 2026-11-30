"""Controlled fold-local models and validation-only strict threshold decisions.

Frozen states are JSON-native, contain full fitted parameters, and bind TRAIN
and VALIDATION membership/content. TEST is used only for manifest-bound checks
until evaluate_comparison. The recall constraint is experimental calibration,
not a business floor or a guarantee about TEST recall.
"""

import numpy as np

from . import v2
from .evaluation import LABEL_RULE, build_examples, validate_split_manifest
from .semantic_experiment import _coverage
from .transitions import fit_transition_model, score_transition_model

VARIANTS = [
    ("shapelet_logistic", True),
    ("shapelet_logistic", False),
    ("count_logistic", True),
    ("count_logistic", False),
    ("v1_margin", True),
    ("v1_margin", False),
    ("transitions", False),
]


def _config():
    return dict(
        checkpoint=5,
        m=3,
        candidate_cap=32,
        per_class=4,
        reference_cap=100,
        C_grid=[0.1, 1.0, 10.0],
        logistic=dict(
            penalty="l2",
            solver="lbfgs",
            class_weight="balanced",
            tol=1e-8,
            max_iter=2000,
            random_state=0,
            fit_intercept=True,
        ),
        transition_alpha=1,
        threshold_rule="score > threshold",
        threshold_partition="validation",
        min_recall=0.5,
        threshold_objective=["precision", "recall", "higher_finite_threshold"],
        threshold_scope="experimental; not business floor; no TEST recall guarantee",
        C_selection=[
            "validation_average_precision",
            "validation_zero_balanced_accuracy",
            "smaller_C",
        ],
    )


def _variant(family, include_time):
    if type(include_time) is not bool or (family, include_time) not in VARIANTS:
        raise ValueError("Unsupported family/include_time variant")


def _cohorts(events, manifest):
    ids = validate_split_manifest(manifest, events)
    rows, skipped = build_examples(
        [
            e
            for e in events
            if e.get("candidate_session_id") in ids["train"] | ids["validation"]
        ],
        5,
    )
    splits = {
        n: [r for r in rows if r["session_id"] in ids[n]]
        for n in ("train", "validation")
    }
    coverage = {n: _coverage(r, ids[n], skipped) for n, r in splits.items()}
    return ids, splits, coverage


def _reason(family, splits):
    minimum = 2 if family == "shapelet_logistic" else 1
    if any(sum(r["label"] == c for r in splits["train"]) < minimum for c in (0, 1)):
        return (
            "training_requires_two_sessions_per_class"
            if minimum == 2
            else "training_requires_both_classes"
        )
    if {r["label"] for r in splits["validation"]} != {0, 1}:
        return "validation_requires_both_classes"
    return None


def _predict(rows, scores, threshold=0):
    if len(rows) != len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("Require aligned finite scores")
    return [
        dict(
            session_id=r["session_id"],
            label=r["label"],
            checkpoint_timestamp=r["checkpoint_timestamp"],
            score=float(s),
            prediction=int(s > threshold),
        )
        for r, s in zip(rows, scores)
    ]


def freeze_comparison(events, manifest, family, include_time):
    """Fit TRAIN only, select C then threshold on VALIDATION, and seal state."""
    _variant(family, include_time)
    events = list(events)
    ids, splits, coverage = _cohorts(events, manifest)
    state = dict(
        schema_version=1,
        status="unavailable",
        test_evaluated=False,
        label_rule_version=LABEL_RULE,
        family=family,
        include_time=include_time,
        config=_config(),
        training_session_ids=sorted(ids["train"]),
        validation_session_ids=sorted(ids["validation"]),
        training_event_digest=v2._training_digest(events, ids["train"]),
        validation_event_digest=v2._training_digest(events, ids["validation"]),
        coverage=coverage,
        selected_C=None,
        validation_predictions=[],
        threshold_selection=dict(status="unavailable", reason="model_unavailable"),
    )
    reason = _reason(family, splits)
    if reason:
        state["reason"] = reason
    else:
        predictions = _fit_family(state, splits["train"], splits["validation"])
        state["validation_predictions"] = _predict(
            splits["validation"], [r["score"] for r in predictions]
        )
        state["threshold_selection"] = v2.select_threshold(
            [r["label"] for r in predictions],
            [r["score"] for r in predictions],
            min_recall=0.5,
        )
        state["status"] = "frozen"
    state["state_sha256"] = v2._digest(state)
    return state


def _fit_family(state, train, validation):
    from .semantic_experiment import _reference_rows
    from .semantic_features import SemanticEventEncoder
    from .shapelets import discover_shapelets, shapelet_features

    family = state["family"]
    if family == "transitions":
        state["transition_state"] = fit_transition_model(train)
        return _score_family(state, validation)
    if family == "count_logistic":
        from .comparison_features import fit_count_features, transform_count_features

        state["count_feature_state"] = fit_count_features(train, state["include_time"])
        return _fit_logistic(
            state,
            train,
            validation,
            transform_count_features(state["count_feature_state"], train),
            transform_count_features(state["count_feature_state"], validation),
        )
    encoder = SemanticEventEncoder("raw", state["include_time"]).fit(train)
    state["encoder_state"] = encoder.state_dict()
    if family == "v1_margin":
        state["references"] = {
            c: [
                dict(
                    session_id=r["session_id"],
                    array=encoder.transform(r["events"]).tolist(),
                )
                for r in rows
            ]
            for c, rows in _reference_rows(train, 100).items()
        }
        return _score_family(state, validation)
    encoded = [encoder.transform(r["events"]) for r in train]
    state["discovery"] = discover_shapelets(
        train, encoded, m=3, candidate_cap=32, per_class=4
    )
    X, _ = shapelet_features(encoded, state["discovery"]["selected"])
    V, _ = shapelet_features(
        [encoder.transform(r["events"]) for r in validation],
        state["discovery"]["selected"],
    )
    return _fit_logistic(state, train, validation, X, V)


def _fit_logistic(state, train, validation, X, V):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from .shapelet_experiment import _classifier_metadata, _winner

    scaler = StandardScaler().fit(X)
    state["scaler_state"] = dict(
        mean=scaler.mean_.tolist(),
        var=scaler.var_.tolist(),
        scale=scaler.scale_.tolist(),
        n_samples_seen=int(scaler.n_samples_seen_),
    )
    state["training_features_digest"] = v2._digest(X.tolist())
    state["models"] = {}
    for C in state["config"]["C_grid"]:
        classifier = LogisticRegression(
            C=C,
            solver="lbfgs",
            class_weight="balanced",
            tol=1e-8,
            max_iter=2000,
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
            classifier=_classifier_metadata(),
            convergence=dict(converged=True, n_iter=classifier.n_iter_.tolist()),
        )
        model["classifier"]["feature_contract"] = (
            state["family"]
            + "; TRAIN StandardScaler; raw counts or unit channel distances"
        )
        scores = _linear_scores(state["scaler_state"], model, V)
        if not np.allclose(
            scores,
            classifier.decision_function(scaler.transform(V)),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError("Serialized classifier score mismatch")
        model["validation_predictions"] = _predict(validation, scores)
        model["validation_metrics"] = v2._metrics(model["validation_predictions"])
        state["models"][str(float(C))] = model
    state["selected_C"] = _winner(state["models"])
    return state["models"][str(float(state["selected_C"]))]["validation_predictions"]


def _linear_scores(scaler, model, X):
    return (
        (X - np.asarray(scaler["mean"])) / np.asarray(scaler["scale"])
    ) @ np.asarray(model["coef"]) + model["intercept"]


def _score_family(state, rows):
    from .semantic_experiment import _score
    from .semantic_features import SemanticEventEncoder
    from .shapelets import shapelet_features

    if not rows:
        return []
    if state["family"] == "transitions":
        return score_transition_model(state["transition_state"], rows)
    if state["family"] == "count_logistic":
        from .comparison_features import transform_count_features

        X = transform_count_features(state["count_feature_state"], rows)
        model = state["models"][str(float(state["selected_C"]))]
        return _predict(rows, _linear_scores(state["scaler_state"], model, X))
    encoder = SemanticEventEncoder.from_state(state["encoder_state"])
    if state["family"] == "v1_margin":
        references = {
            c: [(r["session_id"], np.asarray(r["array"], dtype=float)) for r in rs]
            for c, rs in state["references"].items()
        }
        return _score(rows, encoder, references, 3)
    X, _ = shapelet_features(
        [encoder.transform(r["events"]) for r in rows], state["discovery"]["selected"]
    )
    model = state["models"][str(float(state["selected_C"]))]
    return _predict(rows, _linear_scores(state["scaler_state"], model, X))


def _validate_bank(discovery, train, encoded):
    """Inspect saved source/neighbor/rank evidence, never rediscover distances."""
    from .evaluation import timestamp
    from .semantic_experiment import _reference_rows

    by_id = {r["session_id"]: (r, array) for r, array in zip(train, encoded)}
    sources = _reference_rows(train, 32)
    if discovery["m"] != 3 or discovery["candidate_session_ids"] != {
        c: [r["session_id"] for r in rs] for c, rs in sources.items()
    }:
        raise ValueError("Frozen candidate cap/order mismatch")
    identities = []
    for c, rows in sources.items():
        seen = set()
        for row in rows:
            array = by_id[row["session_id"]][1]
            for offset in range(array.shape[1] - 2):
                digest = v2._digest(array[:, offset : offset + 3].tolist())
                if digest not in seen:
                    seen.add(digest)
                    identities.append((row["session_id"], offset, int(c)))
    candidates = discovery["candidates"]
    if [
        (r["source_session_id"], r["source_offset"], r["source_class"])
        for r in candidates
    ] != identities:
        raise ValueError("Frozen candidate ownership/dedup mismatch")
    for candidate in candidates:
        owner, array = by_id[candidate["source_session_id"]]
        offset = candidate["source_offset"]
        if candidate["source_checkpoint_timestamp"] != owner[
            "checkpoint_timestamp"
        ] or not np.array_equal(candidate["array"], array[:, offset : offset + 3]):
            raise ValueError("Frozen shapelet source array mismatch")
        for relation, label in (
            ("within", owner["label"]),
            ("between", 1 - owner["label"]),
        ):
            distance = candidate[relation + "_distance"]
            neighbor = candidate[relation + "_neighbor"]
            sid = neighbor["session_id"]
            if (
                type(distance) not in (int, float)
                or not np.isfinite(distance)
                or distance < 0
                or sid not in by_id
                or sid == owner["session_id"]
                or by_id[sid][0]["label"] != label
                or type(neighbor["offset"]) is not int
                or not 0 <= neighbor["offset"] <= by_id[sid][1].shape[1] - 3
            ):
                raise ValueError("Frozen discovery neighbor evidence mismatch")
        if (
            candidate["contrast"]
            != candidate["between_distance"] - candidate["within_distance"]
        ):
            raise ValueError("Frozen contrast evidence mismatch")
    # Validate the recorded ranking against saved evidence only. No nearest
    # reference search, STUMPY discovery, fitting, or parameter selection occurs.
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
            digest = v2._digest(candidate["array"])
            if digest in seen:
                continue
            seen.add(digest)
            expected.append(candidate)
            count += 1
            if count == 4:
                break
    if not expected or discovery["selected"] != expected:
        raise ValueError("Frozen selected bank rank/dedup mismatch")


def _validate_family(state, train, validation):
    """Check saved evidence by transforms only, never rerun model selection."""
    from .features import EventEncoder
    from .semantic_experiment import _reference_rows
    from .semantic_features import SemanticEventEncoder
    from .shapelet_experiment import _classifier_metadata
    from .shapelets import shapelet_features

    family = state["family"]
    X = V = None
    if family == "transitions":
        if state["transition_state"]["training_session_ids"] != sorted(
            r["session_id"] for r in train
        ):
            raise ValueError("Transition training ownership mismatch")
    elif family == "count_logistic":
        from .comparison_features import transform_count_features

        count = state["count_feature_state"]
        tools = [
            "__UNK__",
            *sorted({e["tool_name"] for r in train for e in r["events"]} - {"__UNK__"}),
        ]
        names = [f"tool:{t}" for t in tools] + [
            "outcome:success",
            "outcome:error",
            "outcome:unknown",
        ]
        if state["include_time"]:
            names += [
                "time:log_gap_mean",
                "time:log_gap_std",
                "time:log_gap_max",
                "time:log_elapsed",
            ]
        if count != dict(
            schema_version=1,
            include_time=state["include_time"],
            vocabulary={t: i for i, t in enumerate(tools)},
            feature_names=names,
        ):
            raise ValueError("Count training state mismatch")
        X = transform_count_features(count, train)
        V = transform_count_features(count, validation)
    else:
        encoder = SemanticEventEncoder.from_state(state["encoder_state"])
        tools = [
            "__UNK__",
            *sorted({e["tool_name"] for r in train for e in r["events"]} - {"__UNK__"}),
        ]
        gaps = [g for r in train for g in EventEncoder.gaps(r["events"])]
        if (
            encoder.representation != "raw"
            or encoder.include_time is not state["include_time"]
            or state["encoder_state"]["raw_vocabulary"]
            != {t: i for i, t in enumerate(tools)}
            or state["encoder_state"]["raw_gap_scale"]
            != max(float(np.sqrt(np.mean(np.square(gaps)))), 1e-12)
        ):
            raise ValueError("Raw encoder TRAIN state mismatch")
        encoded = [encoder.transform(r["events"]) for r in train]
        if family == "v1_margin":
            expected = {
                c: [
                    dict(
                        session_id=r["session_id"],
                        array=encoder.transform(r["events"]).tolist(),
                    )
                    for r in rs
                ]
                for c, rs in _reference_rows(train, 100).items()
            }
            if state["references"] != expected:
                raise ValueError("Frozen reference ownership/arrays mismatch")
        else:
            _validate_bank(state["discovery"], train, encoded)
            X, _ = shapelet_features(encoded, state["discovery"]["selected"])
            V, _ = shapelet_features(
                [encoder.transform(r["events"]) for r in validation],
                state["discovery"]["selected"],
            )
    if X is not None:
        if v2._digest(X.tolist()) != state["training_features_digest"] or not np.all(
            np.isfinite(X)
        ):
            raise ValueError("Training feature evidence mismatch")
        scaler = state["scaler_state"]
        mean, var = np.mean(X, axis=0), np.var(X, axis=0)
        eps = np.finfo(np.float64).eps
        constant = var <= len(train) * eps * var + (len(train) * mean * eps) ** 2
        scale = np.sqrt(var)
        scale[constant] = 1
        if scaler["n_samples_seen"] != len(train) or any(
            np.asarray(scaler[k]).shape != (X.shape[1],)
            or not np.all(np.isfinite(scaler[k]))
            or not np.allclose(scaler[k], expected, rtol=1e-12, atol=1e-12)
            for k, expected in (("mean", mean), ("var", var), ("scale", scale))
        ):
            raise ValueError("TRAIN scaler statistics mismatch")
        models = state["models"]
        if (
            set(models) != {str(float(c)) for c in state["config"]["C_grid"]}
            or state["selected_C"] not in state["config"]["C_grid"]
        ):
            raise ValueError("Frozen C grid mismatch")
        selected_key = str(float(state["selected_C"]))
        objectives = {}
        for key, model in models.items():
            metadata = _classifier_metadata()
            metadata["feature_contract"] = (
                family + "; TRAIN StandardScaler; raw counts or unit channel distances"
            )
            convergence = model["convergence"]
            if (
                model["classifier"] != metadata
                or model["C"] != float(key)
                or model["classes"] != [0, 1]
                or np.asarray(model["coef"]).shape != (X.shape[1],)
                or not np.all(np.isfinite(model["coef"]))
                or type(model["intercept"]) not in (int, float)
                or not np.isfinite(model["intercept"])
                or convergence["converged"] is not True
                or len(convergence["n_iter"]) != 1
                or type(convergence["n_iter"][0]) is not int
                or not 0 <= convergence["n_iter"][0] < 2000
            ):
                raise ValueError(
                    "Frozen classifier dimensions/convergence/configuration mismatch"
                )
            expected = _predict(validation, _linear_scores(scaler, model, V))
            if model["validation_predictions"] != expected or model[
                "validation_metrics"
            ] != v2._metrics(expected):
                raise ValueError("Frozen grid validation evidence mismatch")
            objectives[key] = (
                model["validation_metrics"]["average_precision"],
                model["validation_metrics"]["balanced_accuracy"],
                -float(key),
            )
        if any(value > objectives[selected_key] for value in objectives.values()):
            raise ValueError("Frozen selected C inconsistent with saved criterion")
    elif state["selected_C"] is not None:
        raise ValueError("Nonlogistic model cannot select C")
    scores = [r["score"] for r in _score_family(state, validation)]
    if state["validation_predictions"] != _predict(validation, scores):
        raise ValueError("Frozen validation predictions mismatch")


def _validate_threshold(state):
    """Verify the saved cut's evidence/optimality, without selecting a new cut."""
    from .evaluation import classification_metrics

    records = state["validation_predictions"]
    scores = np.asarray([r["score"] for r in records], dtype=float)
    labels = [r["label"] for r in records]
    selection = state["threshold_selection"]
    with np.errstate(over="ignore"):
        below = float(np.nextafter(scores.min(), -np.inf))
    cuts = sorted(set(scores.tolist() + ([below] if np.isfinite(below) else [])))
    if selection["status"] != "available":
        if selection != dict(
            status="unavailable", reason="recall_constraint_infeasible"
        ) or any(
            sum(y == 1 and s > cut for y, s in zip(labels, scores)) / sum(labels) >= 0.5
            for cut in cuts
        ):
            raise ValueError("Inconsistent unavailable threshold")
        return
    threshold = selection["threshold"]
    if (
        type(threshold) not in (int, float)
        or not np.isfinite(threshold)
        or threshold not in cuts
    ):
        raise ValueError("Invalid frozen threshold")
    predictions = [int(s > threshold) for s in scores]
    expected = classification_metrics(labels, predictions, scores.tolist())
    if selection["metrics"] != expected or expected["recall"] < 0.5:
        raise ValueError("Frozen threshold metric evidence mismatch")
    objective = (expected["precision"], expected["recall"], threshold)
    for cut in cuts:
        tp = sum(y == 1 and s > cut for y, s in zip(labels, scores))
        predicted = sum(s > cut for s in scores)
        recall = tp / sum(labels)
        if (
            recall >= 0.5
            and (tp / predicted if predicted else 0, recall, cut) > objective
        ):
            raise ValueError("Frozen threshold violates validation tie criterion")


def evaluate_comparison(frozen, events, manifest):
    """Restore exact sealed state without fitting, discovery or selection."""
    try:
        return _evaluate_comparison(frozen, list(events), manifest)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed frozen comparison evidence") from exc


def _evaluate_comparison(frozen, events, manifest):
    _variant(frozen["family"], frozen["include_time"])
    if (
        type(frozen["schema_version"]) is not int
        or frozen["schema_version"] != 1
        or frozen["test_evaluated"] is not False
        or frozen["label_rule_version"] != LABEL_RULE
    ):
        raise ValueError("Unsupported frozen metadata")
    if frozen.get("state_sha256") != v2._digest(
        {k: v for k, v in frozen.items() if k != "state_sha256"}
    ):
        raise ValueError("Frozen state SHA256 integrity mismatch")
    ids, splits, coverage = _cohorts(events, manifest)
    if frozen["config"] != _config() or frozen["coverage"] != coverage:
        raise ValueError("Frozen configuration/coverage mismatch")
    for partition, prefix in (("train", "training"), ("validation", "validation")):
        if frozen[prefix + "_session_ids"] != sorted(ids[partition]) or frozen[
            prefix + "_event_digest"
        ] != v2._training_digest(events, ids[partition]):
            raise ValueError("Frozen membership/event digest mismatch")
    report = dict(
        status="unavailable",
        test_evaluated=False,
        state_sha256=frozen["state_sha256"],
        coverage={},
        predictions_zero=[],
        predictions_tuned=[],
        metrics_zero=None,
        metrics_tuned=None,
        family=frozen["family"],
        include_time=frozen["include_time"],
    )
    if frozen["status"] == "unavailable":
        if (
            frozen.get("reason") != _reason(frozen["family"], splits)
            or frozen["selected_C"] is not None
            or frozen["validation_predictions"] != []
            or frozen["threshold_selection"]
            != dict(status="unavailable", reason="model_unavailable")
            or any(
                k in frozen
                for k in (
                    "models",
                    "encoder_state",
                    "transition_state",
                    "count_feature_state",
                    "discovery",
                    "references",
                )
            )
        ):
            raise ValueError("Inconsistent unavailable state")
        report["reason"] = frozen["reason"]
        return report
    if frozen["status"] != "frozen" or _reason(frozen["family"], splits) is not None:
        raise ValueError("Invalid frozen status/cohort")
    _validate_family(frozen, splits["train"], splits["validation"])
    _validate_threshold(frozen)
    test, skipped = build_examples(
        [e for e in events if e.get("candidate_session_id") in ids["test"]], 5
    )
    scores = [r["score"] for r in _score_family(frozen, test)] if test else []
    zero = _predict(test, scores)
    selection = frozen["threshold_selection"]
    tuned = (
        _predict(test, scores, selection["threshold"])
        if selection["status"] == "available"
        else []
    )
    report.update(
        status="completed_observational_evaluation",
        test_evaluated=True,
        coverage=_coverage(test, ids["test"], skipped),
        predictions_zero=zero,
        predictions_tuned=tuned,
        metrics_zero=v2._metrics(zero),
        metrics_tuned=v2._metrics(tuned)
        if selection["status"] == "available"
        else dict(selection),
    )
    return report
