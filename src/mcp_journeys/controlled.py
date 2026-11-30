"""Fixed validation-only component diagnostics, not joint model selection."""

import hashlib
import json

import numpy as np

from .evaluation import (
    build_examples,
    classification_metrics,
    timestamp,
    validate_split_manifest,
)
from .features import EventEncoder
from .matrix_profile import class_profile
from .v2 import select_references, select_threshold


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _coverage(rows, declared):
    return {
        "declared_sessions": len(declared),
        "eligible_sessions": len(rows),
        "skipped_sessions": len(declared) - len(rows),
        "session_ids": sorted(r["session_id"] for r in rows),
        "class_counts": {str(c): sum(r["label"] == c for r in rows) for c in (0, 1)},
        "elapsed_history_seconds": {
            r["session_id"]: (
                timestamp(r["checkpoint_timestamp"])
                - timestamp(r["events"][0]["start_timestamp"])
            ).total_seconds()
            for r in rows
        },
    }


def _metrics(records, threshold=0.0):
    metrics = classification_metrics(
        [r["label"] for r in records],
        [int(r["score"] > threshold) for r in records],
        [r["score"] for r in records],
    )
    metrics["confusion_counts"] = {
        name: sum(r["label"] == y and int(r["score"] > threshold) == p for r in records)
        for name, y, p in (("tn", 0, 0), ("fp", 0, 1), ("fn", 1, 0), ("tp", 1, 1))
    }
    metrics["prevalence"] = (
        sum(r["label"] for r in records) / len(records) if records else None
    )
    return metrics


def run_controlled_experiments(events, manifest):
    """Validate full source bounds, then exclude test before constructing labels."""
    events = list(events)
    ids = validate_split_manifest(manifest, events)
    allowed = ids["train"] | ids["validation"]
    fitting = [e for e in events if e.get("candidate_session_id") in allowed]
    native = {}
    for length in (5, 10, 20):
        rows, _ = build_examples(fitting, length)
        native[length] = {
            split: [r for r in rows if r["session_id"] in ids[split]]
            for split in ("train", "validation")
        }
    common = {
        split: set.intersection(
            *(
                {r["session_id"] for r in native[length][split]}
                for length in (5, 10, 20)
            )
        )
        for split in ("train", "validation")
    }
    common_rows = {
        split: [r for r in native[20][split] if r["session_id"] in common[split]]
        for split in ("train", "validation")
    }
    protocol = {
        "test_evaluated": False,
        "independent_confirmation": False,
        "exploratory_validation_only": True,
        "query_histories": [5, 10, 20],
        "local_lengths": [3, 5],
        "reference_history": 20,
        "selection_anchor": 10,
        "reference_cap_per_class": 20,
        "channel_weights": "unit",
        "include_time": True,
        "min_recall": 0.5,
        "baseline_configuration_id": "L10_m3_diverse",
        "score_definition": "mean_distance_class_0 - mean_distance_class_1; positive iff score > threshold; not probability",
        "selection": "Fixed component comparisons; no global winner or raw-distance pooling across m.",
        "common_cohort_sha256": {
            split: _digest(sorted(members)) for split, members in common.items()
        },
        "limitations": [
            "Previously exposed V1/V2 test is excluded from all modeling, including labels.",
            "Common eligible cohorts select a population; native coverage is descriptive only.",
            "Few validation positives limit inference; no significance or deployment claim.",
            "More query history makes predictions later, not necessarily better.",
            "Changing m changes local dimension and window counts; raw margins are not comparable scales.",
            "D is in-sample validation calibration, not unseen performance.",
            "Observed zero does not establish absence of intent or other-channel purchase.",
        ],
    }
    result = {
        "status": "unavailable",
        "test_evaluated": False,
        "independent_confirmation": False,
        "exploratory_validation_only": True,
        "protocol": protocol,
        "cohorts": {
            "common": {
                split: _coverage(rows, ids[split])
                for split, rows in common_rows.items()
            },
            "native": {
                str(length): {
                    split: _coverage(rows, ids[split]) for split, rows in parts.items()
                }
                for length, parts in native.items()
            },
        },
        "configurations": {},
        "experiments": {name: {"status": "unavailable"} for name in "ABCD"},
    }
    for split in ("train", "validation"):
        if {r["label"] for r in common_rows[split]} != {0, 1}:
            protocol["reason"] = f"common_{split}_requires_both_classes"
            return result
    encoder = EventEncoder(include_time=True).fit(common_rows["train"])
    state = {
        "include_time": True,
        "vocabulary": dict(encoder.vocabulary),
        "gap_scale": encoder.gap_scale,
        "channel_weights": "unit",
    }
    protocol.update(
        {
            "encoder_state": state,
            "encoder_sha256": _digest(state),
            "encoder_fit_session_ids": sorted(common["train"]),
            "encoder_fit_ids_sha256": _digest(sorted(common["train"])),
            "encoder_fit_prefixes_sha256": _digest(common_rows["train"]),
        }
    )
    train_by_id = {r["session_id"]: r for r in common_rows["train"]}
    policies = {}
    for policy in ("diverse", "earliest"):
        references = {}
        for c in (0, 1):
            anchors = [
                r
                for r in native[10]["train"]
                if r["session_id"] in common["train"] and r["label"] == c
            ]
            chosen = select_references(anchors, policy, 20)
            references[str(c)] = [
                (
                    r["session_id"],
                    encoder.transform(train_by_id[r["session_id"]]["events"]),
                )
                for r in chosen
            ]
        policies[policy] = references
    for length, m, policy in (
        (10, 3, "diverse"),
        (10, 5, "diverse"),
        (5, 3, "diverse"),
        (20, 3, "diverse"),
        (10, 3, "earliest"),
    ):
        references = policies[policy]
        records = []
        for row in native[length]["validation"]:
            if row["session_id"] not in common["validation"]:
                continue
            query = encoder.transform(row["events"])
            profiles = {c: class_profile(query, references[c], m) for c in ("0", "1")}
            score = float(
                profiles["0"]["mean_distance"] - profiles["1"]["mean_distance"]
            )
            if not np.isfinite(score):
                raise ValueError("Nonfinite controlled score")
            records.append(
                {
                    "session_id": row["session_id"],
                    "label": row["label"],
                    "checkpoint_timestamp": row["checkpoint_timestamp"],
                    "score": score,
                    "class_profiles": profiles,
                    "prediction": int(score > 0),
                }
            )
        config_id = f"L{length}_m{m}_{policy}"
        result["configurations"][config_id] = {
            "L": length,
            "m": m,
            "policy": policy,
            "threshold": 0.0,
            "reference_history": 20,
            "query_windows": length - m + 1,
            "reference_windows_per_session": 20 - m + 1,
            "encoder_sha256": protocol["encoder_sha256"],
            "reference_session_ids": {
                c: [sid for sid, _ in refs] for c, refs in references.items()
            },
            "reference_counts": {c: len(refs) for c, refs in references.items()},
            "reference_arrays": {
                c: [
                    {
                        "session_id": sid,
                        "shape": list(a.shape),
                        "content_sha256": _digest(a.tolist()),
                    }
                    for sid, a in refs
                ]
                for c, refs in references.items()
            },
            "predictions": records,
            "metrics": _metrics(records),
        }
    result["experiments"].update(
        {
            "A": {
                "status": "available",
                "vary": "m_only",
                "configuration_ids": ["L10_m3_diverse", "L10_m5_diverse"],
                "primary_metrics": ["roc_auc", "average_precision"],
            },
            "B": {
                "status": "available",
                "vary": "query_history_only",
                "configuration_ids": [
                    "L5_m3_diverse",
                    "L10_m3_diverse",
                    "L20_m3_diverse",
                ],
            },
            "C": {
                "status": "available",
                "vary": "reference_policy_only",
                "configuration_ids": ["L10_m3_earliest", "L10_m3_diverse"],
            },
        }
    )
    contrast = result["experiments"]["C"]
    contrast["policy_note"] = (
        "Deterministic pattern coverage heuristic, not statistical representativeness."
    )
    contrast["overlap"] = {}
    contrast["anchor_pattern_coverage"] = {p: {} for p in policies}
    for c in ("0", "1"):
        selected_ids = {p: {sid for sid, _ in refs[c]} for p, refs in policies.items()}
        overlap = sorted(selected_ids["earliest"] & selected_ids["diverse"])
        contrast["overlap"][c] = {"count": len(overlap), "session_ids": overlap}
        anchors = [
            r
            for r in native[10]["train"]
            if r["session_id"] in common["train"] and str(r["label"]) == c
        ]
        patterns = {
            r["session_id"]: tuple(
                (e["tool_name"], e["request_outcome"]) for e in r["events"]
            )
            for r in anchors
        }
        for policy in policies:
            contrast["anchor_pattern_coverage"][policy][c] = {
                "retained_patterns": len(
                    {patterns[sid] for sid in selected_ids[policy]}
                ),
                "candidate_patterns": len(set(patterns.values())),
            }
    records = result["configurations"]["L10_m3_diverse"]["predictions"]
    score_rows = [{k: r[k] for k in ("session_id", "label", "score")} for r in records]
    scores_digest = _digest(score_rows)
    labels, scores = [r["label"] for r in records], [r["score"] for r in records]
    selected = select_threshold(labels, scores, min_recall=0.5)
    with np.errstate(over="ignore"):
        below = float(np.nextafter(min(scores), -np.inf))
    cuts = sorted(set(scores + ([below] if np.isfinite(below) else [])))
    calibration = {
        "status": selected["status"],
        "configuration_id": "L10_m3_diverse",
        "calibration": "in_sample_validation",
        "scores_sha256": scores_digest,
        "zero_metrics": _metrics(records),
        "threshold": selected.get("threshold"),
        "tuned_metrics": _metrics(records, selected["threshold"])
        if selected["status"] == "available"
        else None,
        "min_recall": 0.5,
        "decision_rule": "score > threshold; tied scores remain grouped",
        "tie_break": "maximum precision, then recall, then threshold",
        "curve": [
            {
                "threshold": cut,
                "scores_sha256": scores_digest,
                "predicted_positives": sum(s > cut for s in scores),
                "metrics": _metrics(records, cut),
            }
            for cut in cuts
        ],
    }
    if selected["status"] != "available":
        calibration["reason"] = selected["reason"]
    result["experiments"]["D"] = calibration
    result["status"] = "completed_exploratory_validation"
    return result
