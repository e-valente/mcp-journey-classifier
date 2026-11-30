"""Pure label-blind temporal ownership and descriptive fold summaries."""

from copy import deepcopy
from math import isclose, isfinite

from .evaluation import (
    LABEL_RULE,
    classification_metrics,
    timestamp,
    validate_split_manifest,
)

_ROLES = ("train", "validation", "test")


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Identifiers must be nonempty strings")
    return value


def _manifest_members(manifest):
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a dictionary")
    try:
        result = {}
        for role in _ROLES:
            members = manifest["splits"][role]["session_ids"]
            if not isinstance(members, list):
                raise ValueError("Manifest session_ids must be lists")
            result[role] = {_identifier(sid) for sid in members}
            if len(result[role]) != len(members):
                raise ValueError("Duplicate manifest session ID")
        if any(
            result[a] & result[b]
            for a, b in (
                ("train", "validation"),
                ("train", "test"),
                ("validation", "test"),
            )
        ):
            raise ValueError("Manifest roles must be disjoint")
        return result
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed manifest") from exc


def _event_rows(events):
    if not isinstance(events, list) or any(not isinstance(row, dict) for row in events):
        raise ValueError("Events must be a list of dictionaries")
    seen = set()
    for row in events:
        eid = _identifier(row.get("event_id"))
        if eid in seen:
            raise ValueError("Duplicate event ID within source")
        seen.add(eid)
        if row.get("candidate_session_id") is not None:
            _identifier(row["candidate_session_id"])
    return events


def merge_sources(sources):
    """Validate each original source, merge identical events, preserve all bounds."""
    if not isinstance(sources, list) or not sources:
        raise ValueError("Sources must be a nonempty list")
    merged, universe, counts = {}, set(), []
    for source in sources:
        if not isinstance(source, dict) or not {"events", "manifest"} <= source.keys():
            raise ValueError("Each source requires events and manifest")
        rows = _event_rows(source["events"])
        members = _manifest_members(source["manifest"])
        try:
            validate_split_manifest(source["manifest"], rows)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Malformed source manifest/events") from exc
        universe.update(set().union(*members.values()))
        counts.append(len(rows))
        for row in rows:
            eid = row["event_id"]
            if eid in merged and merged[eid] != row:
                raise ValueError("Conflicting event content across sources")
            merged[eid] = deepcopy(row)
    rows = [merged[eid] for eid in sorted(merged)]
    linked = {
        row["candidate_session_id"] for row in rows if row.get("candidate_session_id")
    }
    inventory = {
        "source_count": len(sources),
        "source_event_counts": counts,
        "unique_events": len(rows),
        "duplicate_occurrences": sum(counts) - len(rows),
        "universe_candidates": len(universe),
        "boundary_only_candidate_count": len(linked - universe),
        "unlinked_events": sum(not row.get("candidate_session_id") for row in rows),
    }
    return rows, sorted(universe), inventory


def _time_range(record, start_key="from", end_key="to", allow_zero=False):
    try:
        start, end = timestamp(record[start_key]), timestamp(record[end_key])
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed timezone-aware time range") from exc
    if end < start or (end == start and not allow_zero):
        raise ValueError("Invalid time range duration")
    return start, end


def build_temporal_plan(events, universe, blocks):
    """Assign complete candidate bounds before any eligibility or label construction."""
    _event_rows(events)
    if not isinstance(universe, list):
        raise ValueError("Universe must be a list")
    identifiers = {_identifier(sid) for sid in universe}
    if len(identifiers) != len(universe):
        raise ValueError("Universe must be unique")
    if not isinstance(blocks, list) or len(blocks) < 3:
        raise ValueError("At least three ordered blocks are required")
    names, ranges = set(), []
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Block must be a dictionary")
        name = _identifier(block.get("name"))
        start, end = _time_range(block)
        if name in names or (ranges and start < ranges[-1][1]):
            raise ValueError(
                "Block names must be unique and ranges chronological/nonoverlapping"
            )
        names.add(name)
        ranges.append((start, end))
    bounds = {}
    for row in events:
        start, end = _time_range(
            row, "start_timestamp", "end_timestamp", allow_zero=True
        )
        sid = row.get("candidate_session_id")
        if sid:
            old = bounds.get(sid, (start, end))
            bounds[sid] = min(start, old[0]), max(end, old[1])
    if identifiers - bounds.keys():
        raise ValueError("Universe contains candidates missing from master events")
    owned = [dict(deepcopy(block), session_ids=[]) for block in blocks]
    purged, outside = [], []
    for sid in sorted(universe):
        start, end = bounds[sid]
        owner = next(
            (i for i, (a, b) in enumerate(ranges) if start >= a and end < b), None
        )
        if owner is not None:
            owned[owner]["session_ids"].append(sid)
        elif any(start < b and end >= a for a, b in ranges):
            purged.append(sid)
        else:
            outside.append(sid)
    folds = []
    for i in range(2, len(owned)):
        manifest = {
            "schema_version": 1,
            "label_rule_version": LABEL_RULE,
            "split_strategy": "chronological_candidate_session_disjoint",
            "splits": {
                "train": {
                    "from": owned[0]["from"],
                    "to": owned[i - 2]["to"],
                    "session_ids": sorted(
                        sid for block in owned[: i - 1] for sid in block["session_ids"]
                    ),
                },
                "validation": {
                    k: deepcopy(owned[i - 1][k]) for k in ("from", "to", "session_ids")
                },
                "test": {
                    k: deepcopy(owned[i][k]) for k in ("from", "to", "session_ids")
                },
            },
        }
        validate_split_manifest(manifest, events)
        folds.append(
            {
                "fold_id": f"fold-{i - 1:02d}",
                "test_block_name": owned[i]["name"],
                "manifest": manifest,
            }
        )
    return {
        "schema_version": 1,
        "folds": folds,
        "blocks": owned,
        "universe_session_ids": sorted(universe),
        "purged_session_ids": purged,
        "outside_session_ids": outside,
        "warmup_session_ids": list(owned[0]["session_ids"]),
        "initial_validation_session_ids": list(owned[1]["session_ids"]),
        "unique_test_session_ids": sorted(
            sid for block in owned[2:] for sid in block["session_ids"]
        ),
    }


def _decision_metrics(rows):
    counts = {str(c): sum(row["label"] == c for row in rows) for c in (0, 1)}
    confusion = {
        name: sum(row["label"] == truth and row["prediction"] == pred for row in rows)
        for name, truth, pred in (
            ("tn", 0, 0),
            ("fp", 0, 1),
            ("fn", 1, 0),
            ("tp", 1, 1),
        )
    }
    tp, fp, fn, tn = (confusion[k] for k in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "status": "available" if rows else "unavailable",
        "n": len(rows),
        "class_counts": counts,
        "confusion_counts": confusion,
        "precision": precision,
        "recall": recall,
        "f1": None
        if recall is None
        else (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0),
        "balanced_accuracy": (recall + tn / (tn + fp)) / 2
        if counts["0"] and recall is not None
        else None,
    }


def _summary_manifest(manifest):
    members = _manifest_members(manifest)
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("label_rule_version") != LABEL_RULE
        or manifest.get("split_strategy") != "chronological_candidate_session_disjoint"
    ):
        raise ValueError("Unsupported summary manifest metadata")
    previous = None
    for role in _ROLES:
        start, end = _time_range(manifest["splits"][role])
        if previous is not None and start < previous:
            raise ValueError("Manifest boundaries must be chronological/nonoverlapping")
        previous = end
    return members


def _matching_metric(saved, expected):
    if isinstance(expected, float):
        try:
            return (
                type(saved) in (int, float)
                and isfinite(saved)
                and isclose(saved, expected, rel_tol=1e-12, abs_tol=1e-12)
            )
        except OverflowError:
            return False
    if isinstance(expected, dict):
        return (
            isinstance(saved, dict)
            and saved.keys() == expected.keys()
            and all(_matching_metric(saved[k], v) for k, v in expected.items())
        )
    return type(saved) is type(expected) and saved == expected


def _verified_evaluation(evaluation, test_ids, seen_predictions):
    if not isinstance(evaluation, dict):
        raise ValueError("Evaluation must be a dictionary")
    evaluated = evaluation.get("test_evaluated")
    predictions = evaluation.get("predictions")
    status = evaluation.get("status")
    if type(evaluated) is not bool or not isinstance(predictions, list):
        raise ValueError(
            "Evaluation requires boolean test_evaluated and list predictions"
        )
    if status not in ("completed_observational_evaluation", "unavailable"):
        raise ValueError("Unsupported evaluation status")
    if status == "unavailable":
        _identifier(evaluation.get("reason"))
    if not evaluated:
        if (
            predictions
            or evaluation.get("metrics") is not None
            or status != "unavailable"
        ):
            raise ValueError(
                "Unevaluated test cannot contain predictions/metrics or completed status"
            )
        return predictions, None
    for row in predictions:
        if not isinstance(row, dict):
            raise ValueError("Prediction must be a dictionary")
        sid = _identifier(row.get("session_id"))
        if sid not in test_ids or sid in seen_predictions:
            raise ValueError("Prediction must uniquely belong to its fold TEST")
        seen_predictions.add(sid)
        for key in ("label", "prediction"):
            if type(row.get(key)) is not int or row[key] not in (0, 1):
                raise ValueError(
                    "Labels and predictions must be binary integers, not booleans"
                )
        score = row.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise ValueError("Scores must be finite numbers, not booleans")
        try:
            valid = isfinite(score)
        except OverflowError:
            valid = False
        if not valid or row["prediction"] != int(score > 0):
            raise ValueError(
                "Scores must be finite and prediction must equal int(score > 0)"
            )
    expected = classification_metrics(
        [row["label"] for row in predictions],
        [row["prediction"] for row in predictions],
        [row["score"] for row in predictions],
    )
    saved = evaluation.get("metrics")
    if not isinstance(saved, dict) or any(
        not _matching_metric(saved.get(k), value) for k, value in expected.items()
    ):
        raise ValueError("Saved per-fold metrics disagree with predictions")
    for key, value in {
        "confusion_counts": _decision_metrics(predictions)["confusion_counts"],
        "prevalence": sum(row["label"] for row in predictions) / len(predictions)
        if predictions
        else None,
    }.items():
        if key in saved and not _matching_metric(saved[key], value):
            raise ValueError(
                "Saved per-fold counts/prevalence disagree with predictions"
            )
    return predictions, expected


def summarize_fold_evaluations(fold_results):
    """Micro-average decisions; only macro-average comparable within-fold ranks."""
    if not isinstance(fold_results, list):
        raise ValueError("Fold results must be a list")
    rows, rankings, unavailable = [], [], []
    fold_ids, tested_ids, seen_predictions = set(), set(), set()
    for fold in fold_results:
        if (
            not isinstance(fold, dict)
            or not {"fold_id", "manifest", "evaluation"} <= fold.keys()
        ):
            raise ValueError("Fold requires fold_id, manifest and evaluation")
        fid = _identifier(fold["fold_id"])
        if fid in fold_ids:
            raise ValueError("Fold IDs must be distinct")
        fold_ids.add(fid)
        members = _summary_manifest(fold["manifest"])
        if tested_ids & members["test"]:
            raise ValueError("Candidate TEST ownership must be unique across folds")
        tested_ids.update(members["test"])
        evaluation = fold["evaluation"]
        predictions, metrics = _verified_evaluation(
            evaluation, members["test"], seen_predictions
        )
        rows.extend(predictions)
        if metrics and metrics["status"] == "available":
            rankings.append(metrics)
        if (
            evaluation["status"] == "unavailable"
            or not metrics
            or metrics["status"] != "available"
        ):
            unavailable.append(
                {
                    "fold_id": fid,
                    "reason": evaluation.get("reason")
                    or (metrics or {}).get("reason", "test_not_evaluated"),
                }
            )
    return {
        "n_folds": len(fold_results),
        "scored_folds": sum(
            bool(fold["evaluation"]["predictions"]) for fold in fold_results
        ),
        "ranking_available_folds": len(rankings),
        "unavailable_fold_reasons": unavailable,
        "decision_metrics": _decision_metrics(rows),
        "macro_ranking": {
            key: sum(metrics[key] for metrics in rankings) / len(rankings)
            if rankings
            else None
            for key in ("roc_auc", "average_precision")
        }
        | {
            "fold_count": len(rankings),
            "interpretation": "Unweighted descriptive means of available within-fold rankings; overlapping training histories make folds dependent, not independent confidence-interval units.",
        },
        "pooled_ranking_metrics": {
            "status": "not_computed",
            "reason": "Scores from different refitted models are not a common ranking scale; pooled ROC AUC and average precision are not computed.",
        },
    }
