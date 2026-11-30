"""Causal event-count checkpoints and fail-closed chronological evaluation."""

from collections import defaultdict
from datetime import datetime

LABEL_RULE = "submitOrder_success_observed_window_v2"


def timestamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.utcoffset() is None:
        raise ValueError("Timezone-aware timestamps required")
    return result


def build_examples(events, checkpoint=5):
    if checkpoint < 3:
        raise ValueError("Checkpoint must be at least three")
    sessions = defaultdict(list)
    for row in events:
        if row.get("candidate_session_id"):
            sessions[row["candidate_session_id"]].append(row)
    examples, skipped = [], []
    for sid, rows in sorted(sessions.items()):
        rows = sorted(
            rows, key=lambda e: (timestamp(e["start_timestamp"]), e["event_id"])
        )
        targets = [
            timestamp(e["start_timestamp"])
            for e in rows
            if e["tool_name"] == "submitOrder" and e["request_outcome"] == "success"
        ]
        target = min(targets) if targets else None
        eligible = [
            e
            for e in rows
            if e["tool_name"] not in {"submitOrder", "trackOrder"}
            and (target is None or timestamp(e["end_timestamp"]) < target)
        ]
        label = int(target is not None)
        if len(eligible) < checkpoint:
            skipped.append(
                {
                    "session_id": sid,
                    "label": label,
                    "reason": "insufficient_preterminal_context",
                    "eligible_events": len(eligible),
                }
            )
            continue
        prefix = eligible[:checkpoint]
        cutoff = max(timestamp(e["end_timestamp"]) for e in prefix)
        examples.append(
            {
                "session_id": sid,
                "label": label,
                "events": prefix,
                "checkpoint_timestamp": cutoff.isoformat(),
            }
        )
    return examples, skipped


def validate_split_manifest(manifest, events):
    if (
        manifest.get("schema_version") != 1
        or manifest.get("label_rule_version") != LABEL_RULE
        or manifest.get("split_strategy") != "chronological_candidate_session_disjoint"
    ):
        raise ValueError("Unsupported split manifest schema/strategy/label rule")
    partitions = manifest["splits"]
    ids, previous_end, seen = {}, None, set()
    for name in ("train", "validation", "test"):
        part = partitions[name]
        members = part["session_ids"]
        ids[name] = set(members)
        if len(members) != len(ids[name]) or seen.intersection(members):
            raise ValueError("Split session IDs must be unique and disjoint")
        seen.update(members)
    sessions = defaultdict(list)
    event_ids = set()
    for row in events:
        if row["event_id"] in event_ids:
            raise ValueError("Duplicate event ID")
        event_ids.add(row["event_id"])
        start, end = timestamp(row["start_timestamp"]), timestamp(row["end_timestamp"])
        if end < start:
            raise ValueError("Negative event duration")
        sessions[row.get("candidate_session_id")].append((start, end))
    for name in ("train", "validation", "test"):
        part = partitions[name]
        start, end = timestamp(part["from"]), timestamp(part["to"])
        if end <= start or (previous_end is not None and start < previous_end):
            raise ValueError(
                "Split boundaries must be chronological and nonoverlapping"
            )
        previous_end = end
        for sid in ids[name]:
            if sid not in sessions:
                raise ValueError("Manifest session missing from events")
            if any(a < start or a >= end or b >= end for a, b in sessions[sid]):
                raise ValueError("Session contains events outside its split boundaries")
    return ids


def classification_metrics(labels, predictions, scores):
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    if not labels:
        return {"status": "unavailable", "reason": "empty_partition", "n": 0}
    counts = {str(c): labels.count(c) for c in (0, 1)}
    if len(set(labels)) != 2:
        return {
            "status": "unavailable",
            "reason": "both_classes_required",
            "n": len(labels),
            "class_counts": counts,
        }
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "status": "available",
        "n": len(labels),
        "class_counts": counts,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def run_experiment(
    events, manifest=None, checkpoint=5, m_grid=(3, 5), reference_cap=100
):
    from .features import EventEncoder
    from .matrix_profile import class_profile

    if reference_cap < 1 or not m_grid or any(m < 3 or m > checkpoint for m in m_grid):
        raise ValueError("Require positive reference cap and 3 <= m <= checkpoint")
    examples, skipped = build_examples(events, checkpoint)

    def count(rows):
        return {str(c): sum(row["label"] == c for row in rows) for c in (0, 1)}

    result = {
        "schema_version": 1,
        "label_rule_version": LABEL_RULE,
        "checkpoint_events": checkpoint,
        "m_grid": sorted(set(m_grid)),
        "reference_cap_per_class": reference_cap,
        "score_definition": "mean_distance_class_0 - mean_distance_class_1; positive predicts 1; ties predict 0; not calibrated probability",
        "caveats": [
            "No fixed future horizon; labels use available extracted-session follow-up.",
            "Observational zero is not absence of intent or other-channel purchase.",
            "Sampling/correlation/session completeness is unverified; not generalization evidence.",
            "Unassigned sessions excluded; no random/synthetic fallback split.",
        ],
        "readiness": {
            "events": len(events),
            "eligible_sessions": len(examples),
            "eligible_class_counts": count(examples),
            "skipped_sessions": len(skipped),
            "skipped_class_counts": count(skipped),
            "unassigned_events": sum(not e.get("candidate_session_id") for e in events),
        },
        "skipped_sessions": skipped,
        "models": {},
    }
    if manifest is None:
        return {**result, "status": "unavailable", "reason": "split_manifest_required"}
    ids = validate_split_manifest(manifest, events)
    splits = {
        name: [e for e in examples if e["session_id"] in members]
        for name, members in ids.items()
    }
    result["complete_production_data"] = manifest.get("complete_production_data", False)
    result["partitions"] = {
        name: {
            "declared_sessions": len(ids[name]),
            "eligible_sessions": len(rows),
            "eligible_class_counts": count(rows),
            "skipped_sessions": sum(e["session_id"] in ids[name] for e in skipped),
        }
        for name, rows in splits.items()
    }
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    if train:
        majority = int(sum(e["label"] for e in train) > len(train) / 2)
        result["majority_baseline"] = {
            name: classification_metrics(
                [e["label"] for e in rows],
                [majority] * len(rows),
                [float(majority)] * len(rows),
            )
            for name, rows in (("validation", validation), ("test", test))
        }
        result["majority_baseline"]["constant_prediction"] = majority
    else:
        result["majority_baseline"] = {
            "status": "unavailable",
            "reason": "empty_training_partition",
        }
    for include_time, name in ((False, "no_time"), (True, "plus_time")):
        if {e["label"] for e in train} != {0, 1}:
            result["models"][name] = {
                "status": "unavailable",
                "reason": "training_requires_both_classes",
            }
            continue
        if {e["label"] for e in validation} != {0, 1}:
            result["models"][name] = {
                "status": "unavailable",
                "reason": "validation_requires_both_classes_for_tuning",
            }
            continue
        encoder = EventEncoder(include_time=include_time).fit(train)
        references = {}
        for label in (0, 1):
            candidates = sorted(
                (e for e in train if e["label"] == label),
                key=lambda e: (timestamp(e["checkpoint_timestamp"]), e["session_id"]),
            )[:reference_cap]
            references[label] = [
                (e["session_id"], encoder.transform(e["events"])) for e in candidates
            ]

        def predict(rows, m):
            predictions = []
            for example in rows:
                query = encoder.transform(example["events"])
                profiles = {
                    str(c): class_profile(query, references[c], m) for c in (0, 1)
                }
                score = profiles["0"]["mean_distance"] - profiles["1"]["mean_distance"]
                predictions.append(
                    {
                        "session_id": example["session_id"],
                        "label": example["label"],
                        "checkpoint_timestamp": example["checkpoint_timestamp"],
                        "prediction": int(score > 0),
                        "score": score,
                        "class_profiles": profiles,
                    }
                )
            metrics = classification_metrics(
                [e["label"] for e in predictions],
                [e["prediction"] for e in predictions],
                [e["score"] for e in predictions],
            )
            return predictions, metrics

        grid = []
        for m in sorted(set(m_grid)):
            _, metrics = predict(validation, m)
            grid.append({"m": m, "metrics": metrics})
        selected = max(
            grid, key=lambda item: (item["metrics"]["balanced_accuracy"], -item["m"])
        )["m"]
        predictions, test_metrics = predict(test, selected)
        result["models"][name] = {
            "status": "fitted",
            "selected_m": selected,
            "selection_metric": "validation_balanced_accuracy",
            "validation_grid": grid,
            "test_metrics": test_metrics,
            "reference_counts": {str(c): len(references[c]) for c in (0, 1)},
            "reference_session_ids": {
                str(c): [sid for sid, _ in references[c]] for c in (0, 1)
            },
            "train_vocabulary": encoder.vocabulary,
            "train_gap_scale": encoder.gap_scale,
            "test_predictions": predictions,
        }
    available = any(
        model.get("test_metrics", {}).get("status") == "available"
        for model in result["models"].values()
    )
    result["status"] = (
        "completed_observational_evaluation" if available else "unavailable"
    )
    if not available:
        result["reason"] = "insufficient_eligible_classes_or_partitions"
    return result
