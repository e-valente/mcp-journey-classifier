"""Validation-only model selection and reconstructable frozen final scoring."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from .evaluation import (
    LABEL_RULE,
    build_examples,
    classification_metrics,
    timestamp,
    validate_split_manifest,
)
from .features import EventEncoder
from .matrix_profile import class_profile


def select_references(rows, policy, cap):
    """Deterministic pattern coverage heuristic, not statistical sampling."""
    if cap < 1 or policy not in {"earliest", "diverse"}:
        raise ValueError("Require positive cap and earliest/diverse policy")
    rows = sorted(
        rows, key=lambda e: (timestamp(e["checkpoint_timestamp"]), e["session_id"])
    )
    if policy == "earliest":
        return rows[:cap]
    groups = defaultdict(list)
    for row in rows:
        pattern = tuple((e["tool_name"], e["request_outcome"]) for e in row["events"])
        groups[pattern].append(row)
    patterns = sorted(groups, key=lambda p: (-len(groups[p]), p))
    result = []
    for depth in range(max((len(g) for g in groups.values()), default=0)):
        for pattern in patterns:
            if depth < len(groups[pattern]):
                result.append(groups[pattern][depth])
                if len(result) == cap:
                    return result
    return result


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _training_digest(events, ids):
    return _digest(
        sorted(
            (e for e in events if e.get("candidate_session_id") in ids),
            key=lambda e: e["event_id"],
        )
    )


def _encoder_state(encoder):
    return {
        "include_time": encoder.include_time,
        "vocabulary": dict(encoder.vocabulary),
        "gap_scale": encoder.gap_scale,
        "channel_weights": "unit",
    }


def _references(train, encoder, policy, cap):
    return {
        str(c): [
            (e["session_id"], encoder.transform(e["events"]))
            for e in select_references(
                [e for e in train if e["label"] == c], policy, cap
            )
        ]
        for c in (0, 1)
    }


def _reference_ids(references):
    return {c: [sid for sid, _ in rows] for c, rows in references.items()}


def _score(rows, encoder, references, m):
    result = []
    for row in rows:
        query = encoder.transform(row["events"])
        profiles = {c: class_profile(query, references[c], m) for c in ("0", "1")}
        score = profiles["0"]["mean_distance"] - profiles["1"]["mean_distance"]
        if not np.isfinite(score):
            raise ValueError("Nonfinite score")
        result.append(
            {
                "session_id": row["session_id"],
                "label": row["label"],
                "checkpoint_timestamp": row["checkpoint_timestamp"],
                "score": float(score),
                "class_profiles": profiles,
            }
        )
    return result


def _predict(scored, threshold):
    return [{**row, "prediction": int(row["score"] > threshold)} for row in scored]


def _metrics(predictions):
    result = classification_metrics(
        [e["label"] for e in predictions],
        [e["prediction"] for e in predictions],
        [e["score"] for e in predictions],
    )
    result["confusion_counts"] = {
        name: sum(e["label"] == y and e["prediction"] == p for e in predictions)
        for name, y, p in [("tn", 0, 0), ("fp", 0, 1), ("fn", 1, 0), ("tp", 1, 1)]
    }
    result["prevalence"] = (
        sum(e["label"] for e in predictions) / len(predictions) if predictions else None
    )
    return result


def _coverage(rows, declared):
    return {
        "declared_sessions": len(declared),
        "eligible_sessions": len(rows),
        "skipped_sessions": len(declared) - len(rows),
        "class_counts": {str(c): sum(e["label"] == c for e in rows) for c in (0, 1)},
        "session_ids": sorted(e["session_id"] for e in rows),
    }


def run_validation_experiment(
    events,
    manifest,
    checkpoints=(5, 10, 20),
    m_grid=(3, 5),
    reference_cap=100,
    min_recall=0.5,
):
    """Fit train prefixes, select on common validation; never score test rows."""
    checkpoints, m_grid = sorted(set(checkpoints)), sorted(set(m_grid))
    if (
        not checkpoints
        or not m_grid
        or reference_cap < 1
        or any(not isinstance(c, int) or c < 3 for c in checkpoints)
        or any(not isinstance(m, int) or m < 3 or m > min(checkpoints) for m in m_grid)
    ):
        raise ValueError(
            "Require checkpoints >= 3, positive cap and 3 <= m <= every checkpoint"
        )
    if not np.isfinite(min_recall) or not 0 <= min_recall <= 1:
        raise ValueError("min_recall must be in [0, 1]")
    events = list(events)
    ids = validate_split_manifest(manifest, events)
    # Remove test before build_examples: test labels are not even constructed here.
    fitting_events = [
        e
        for e in events
        if e.get("candidate_session_id") in ids["train"] | ids["validation"]
    ]
    cohorts = {}
    for checkpoint in checkpoints:
        examples, _ = build_examples(fitting_events, checkpoint)
        cohorts[checkpoint] = {
            name: [e for e in examples if e["session_id"] in ids[name]]
            for name in ("train", "validation")
        }
    common = set.intersection(
        *({e["session_id"] for e in cohorts[c]["validation"]} for c in checkpoints)
    )
    digest = _training_digest(events, ids["train"])
    protocol = {
        "checkpoints": checkpoints,
        "m_grid": m_grid,
        "reference_cap_per_class": reference_cap,
        "min_recall": min_recall,
        "label_rule_version": LABEL_RULE,
        "common_validation_session_ids": sorted(common),
        "common_validation": _coverage(
            [
                e
                for e in cohorts[checkpoints[0]]["validation"]
                if e["session_id"] in common
            ],
            ids["validation"],
        ),
        "training_event_digest": digest,
        "score_definition": "mean_distance_class_0 - mean_distance_class_1; positive iff score > threshold; not probability",
        "selection": "common validation precision, recall, smaller checkpoint, smaller m, lexical policy",
        "reference_policy_note": "diverse is a deterministic pattern coverage heuristic, not statistical representativeness",
        "native_cohort_note": "Native checkpoint cohorts differ; do not interpret their differences as controlled improvements.",
        "training_session_ids": sorted(ids["train"]),
        "coverage": {
            str(c): {n: _coverage(rows, ids[n]) for n, rows in cohorts[c].items()}
            for c in checkpoints
        },
    }
    result = {
        "status": "unavailable",
        "candidates": [],
        "selected": None,
        "protocol": protocol,
    }
    for checkpoint in checkpoints:
        train, validation = (cohorts[checkpoint][n] for n in ("train", "validation"))
        encoder = EventEncoder(include_time=True).fit(train)
        for policy in ("earliest", "diverse"):
            candidate = {
                "checkpoint": checkpoint,
                "policy": policy,
                "status": "unavailable",
                "validation_grid": [],
            }
            result["candidates"].append(candidate)
            if {e["label"] for e in train} != {0, 1}:
                candidate["reason"] = "training_requires_both_classes"
                continue
            common_rows = [e for e in validation if e["session_id"] in common]
            if {e["label"] for e in common_rows} != {0, 1}:
                candidate["reason"] = "common_validation_requires_both_classes"
                continue
            references = _references(train, encoder, policy, reference_cap)
            for m in m_grid:
                scored = _score(common_rows, encoder, references, m)
                operating = select_threshold(
                    [e["label"] for e in scored],
                    [e["score"] for e in scored],
                    min_recall,
                )
                entry = {"m": m, **operating}
                if operating["status"] == "available":
                    entry["validation_predictions"] = _predict(
                        scored, operating["threshold"]
                    )
                candidate["validation_grid"].append(entry)
            available = [
                e for e in candidate["validation_grid"] if e["status"] == "available"
            ]
            if not available:
                candidate["reason"] = "no_feasible_threshold"
                continue
            best = max(
                available,
                key=lambda e: (
                    e["metrics"]["precision"],
                    e["metrics"]["recall"],
                    -e["m"],
                ),
            )
            native = _predict(
                _score(validation, encoder, references, best["m"]), best["threshold"]
            )
            candidate.update(
                status="available",
                m=best["m"],
                threshold=best["threshold"],
                common_validation_metrics=_metrics(best["validation_predictions"]),
                validation_predictions=best["validation_predictions"],
                native_validation_metrics=_metrics(native),
                native_validation_predictions=native,
                encoder_state=_encoder_state(encoder),
                reference_session_ids=_reference_ids(references),
                training_event_digest=digest,
                training_majority_prediction=int(
                    sum(e["label"] for e in train) > len(train) / 2
                ),
            )
    available = [c for c in result["candidates"] if c["status"] == "available"]
    if available:
        result["selected"] = min(
            available,
            key=lambda c: (
                -c["common_validation_metrics"]["precision"],
                -c["common_validation_metrics"]["recall"],
                c["checkpoint"],
                c["m"],
                c["policy"],
            ),
        )
        result["status"] = "selected"
    else:
        result["reason"] = "no_available_validation_candidate"
    return result


def evaluate_frozen_selection(events, manifest, validation_report):
    """Reconstruct training state; apply a previously serialized choice without tuning."""
    events = list(events)
    ids = validate_split_manifest(manifest, events)
    selected = validation_report.get("selected")
    if validation_report.get("status") != "selected" or not selected:
        return {
            "status": "unavailable",
            "reason": "validation_selection_unavailable",
            "selected": None,
        }
    protocol = validation_report["protocol"]
    if sorted(ids["train"]) != protocol["training_session_ids"]:
        raise ValueError("Frozen training membership changed")
    digest = _training_digest(events, ids["train"])
    if (
        digest != protocol["training_event_digest"]
        or digest != selected["training_event_digest"]
    ):
        raise ValueError("Frozen training event digest mismatch")
    checkpoint, m, policy = selected["checkpoint"], selected["m"], selected["policy"]
    threshold = selected["threshold"]
    if (
        checkpoint not in protocol["checkpoints"]
        or m not in protocol["m_grid"]
        or not 3 <= m <= checkpoint
        or not np.isfinite(threshold)
    ):
        raise ValueError("Invalid frozen configuration")
    train_events = [e for e in events if e.get("candidate_session_id") in ids["train"]]
    train, _ = build_examples(train_events, checkpoint)
    if {e["label"] for e in train} != {0, 1}:
        return {
            "status": "unavailable",
            "reason": "training_requires_both_classes",
            "selected": selected,
        }
    encoder = EventEncoder(include_time=True).fit(train)
    if _encoder_state(encoder) != selected["encoder_state"]:
        raise ValueError("Frozen encoder state mismatch")
    references = _references(
        train, encoder, policy, protocol["reference_cap_per_class"]
    )
    if _reference_ids(references) != selected["reference_session_ids"]:
        raise ValueError("Frozen reference ownership/reconstruction mismatch")
    majority = int(sum(e["label"] for e in train) > len(train) / 2)
    if majority != selected["training_majority_prediction"]:
        raise ValueError("Frozen training majority mismatch")
    test_events = [e for e in events if e.get("candidate_session_id") in ids["test"]]
    test_cohorts = {
        c: build_examples(test_events, c)[0] for c in protocol["checkpoints"]
    }
    common_ids = set.intersection(
        *({e["session_id"] for e in rows} for rows in test_cohorts.values())
    )
    native = _predict(
        _score(test_cohorts[checkpoint], encoder, references, m), threshold
    )
    common = [e for e in native if e["session_id"] in common_ids]
    result = {
        "status": "completed_observational_evaluation",
        "selected": selected,
        "training_reconstruction_verified": True,
        "native_test": {
            "metrics": _metrics(native),
            "predictions": native,
            "coverage": _coverage(test_cohorts[checkpoint], ids["test"]),
        },
        "common_test": {
            "metrics": _metrics(common),
            "predictions": common,
            "coverage": _coverage(
                [e for e in test_cohorts[checkpoint] if e["session_id"] in common_ids],
                ids["test"],
            ),
        },
        "test_coverage_by_checkpoint": {
            str(c): _coverage(rows, ids["test"]) for c, rows in test_cohorts.items()
        },
        "majority_baseline": {"constant_prediction": majority},
    }
    for name, rows in [("native_test", native), ("common_test", common)]:
        baseline = [
            {**e, "prediction": majority, "score": float(majority)} for e in rows
        ]
        result["majority_baseline"][name] = _metrics(baseline)
    if result["native_test"]["metrics"]["status"] != "available":
        result.update(status="unavailable", reason="new_test_requires_both_classes")
    return result


def select_threshold(labels, scores, min_recall=0.5):
    """Maximize precision, then recall, then strict finite score threshold."""
    if not np.isfinite(min_recall) or not 0 <= min_recall <= 1:
        raise ValueError("min_recall must be in [0, 1]")
    labels, scores = list(labels), np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("Labels and scores must have matching one-dimensional lengths")
    if not labels:
        return {"status": "unavailable", "reason": "empty_partition"}
    if set(labels) != {0, 1}:
        return {"status": "unavailable", "reason": "both_classes_required"}
    if not np.all(np.isfinite(scores)):
        return {"status": "unavailable", "reason": "nonfinite_scores"}
    with np.errstate(over="ignore"):
        below = float(np.nextafter(scores.min(), -np.inf))
    cuts = sorted(set(scores.tolist() + ([below] if np.isfinite(below) else [])))
    candidates = []
    for threshold in cuts:
        predictions = (scores > threshold).astype(int).tolist()
        positives = sum(p == 1 for p in predictions)
        tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
        recall = tp / sum(labels)
        if recall >= min_recall:
            candidates.append((tp / positives if positives else 0.0, recall, threshold))
    if not candidates:
        return {"status": "unavailable", "reason": "recall_constraint_infeasible"}
    _, _, threshold = max(candidates)
    return {
        "status": "available",
        "threshold": threshold,
        "metrics": classification_metrics(
            labels, (scores > threshold).astype(int).tolist(), scores.tolist()
        ),
    }
