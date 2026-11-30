"""TRAIN-only tool/outcome counts for already-selected causal predictor prefixes.

The optional timing branch reports mean/population standard deviation/maximum
of log1p inter-start gaps (no artificial first zero), then log1p elapsed seconds.
These four values are unscaled: downstream scaling must be fitted on TRAIN.
Labels, checkpoint metadata, arguments, targets, and future events are not used.
"""

import numpy as np

from .evaluation import timestamp
from .semantic_features import SemanticEventEncoder


def _validate_rows(rows):
    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("Examples must be an iterable of mappings")
    try:
        rows = list(rows)
    except TypeError as exc:
        raise ValueError("Examples must be iterable") from exc
    for row in rows:
        if not isinstance(row, dict) or not isinstance(
            row.get("events"), (list, tuple)
        ):
            raise ValueError("Each example needs an ordered event sequence")
        if not row["events"]:
            raise ValueError("Each example needs nonempty events")
        SemanticEventEncoder._validate_events(row["events"])
    return rows


def _feature_names(vocabulary, include_time):
    names = [f"tool:{tool}" for tool in vocabulary] + [
        "outcome:success",
        "outcome:error",
        "outcome:unknown",
    ]
    if include_time:
        names += [
            "time:log_gap_mean",
            "time:log_gap_std",
            "time:log_gap_max",
            "time:log_elapsed",
        ]
    return names


def fit_count_features(train, include_time):
    """Fit JSON-native vocabulary state using TRAIN examples only."""
    if not isinstance(include_time, bool):
        raise ValueError("include_time must be boolean")
    train = _validate_rows(train)
    if not train:
        raise ValueError("TRAIN examples must be nonempty")
    tools = sorted(
        {event["tool_name"] for row in train for event in row["events"]} - {"__UNK__"}
    )
    vocabulary = {tool: i for i, tool in enumerate(["__UNK__", *tools])}
    return {
        "schema_version": 1,
        "include_time": include_time,
        "vocabulary": vocabulary,
        "feature_names": _feature_names(vocabulary, include_time),
    }


def _validate_state(state):
    required = {"schema_version", "include_time", "vocabulary", "feature_names"}
    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("Invalid count state fields")
    if type(state["schema_version"]) is not int or state["schema_version"] != 1:
        raise ValueError("Unsupported count state schema")
    if not isinstance(state["include_time"], bool):
        raise ValueError("Count state include_time must be boolean")
    vocabulary = state["vocabulary"]
    if not isinstance(vocabulary, dict) or vocabulary.get("__UNK__") != 0:
        raise ValueError("Count vocabulary needs an explicit unknown slot at zero")
    if any(
        not isinstance(tool, str)
        or not tool
        or tool in {"submitOrder", "trackOrder"}
        or type(index) is not int
        for tool, index in vocabulary.items()
    ):
        raise ValueError("Invalid count vocabulary entry")
    ordered = ["__UNK__", *sorted(set(vocabulary) - {"__UNK__"})]
    canonical = {tool: i for i, tool in enumerate(ordered)}
    if vocabulary != canonical:
        raise ValueError("Count vocabulary must use sorted contiguous indices")
    names = state["feature_names"]
    if (
        not isinstance(names, list)
        or any(not isinstance(name, str) for name in names)
        or names != _feature_names(canonical, state["include_time"])
    ):
        raise ValueError("Count feature names do not match saved dimensions")
    return canonical


def transform_count_features(state, rows):
    """Transform examples using the saved TRAIN vocabulary, without refitting."""
    vocabulary = _validate_state(state)
    rows = _validate_rows(rows)
    output = np.zeros((len(rows), len(state["feature_names"])), dtype=np.float64)
    for i, row in enumerate(rows):
        for event in row["events"]:
            output[i, vocabulary.get(event["tool_name"], 0)] += 1
            outcome = {"success": 0, "error": 1}.get(event.get("request_outcome"), 2)
            output[i, len(vocabulary) + outcome] += 1
        if state["include_time"]:
            starts = [timestamp(event["start_timestamp"]) for event in row["events"]]
            gaps = np.log1p(
                [(b - a).total_seconds() for a, b in zip(starts, starts[1:])]
            )
            output[i, -4:] = [
                float(gaps.mean()) if gaps.size else 0.0,
                float(gaps.std(ddof=0)) if gaps.size else 0.0,
                float(gaps.max()) if gaps.size else 0.0,
                np.log1p((starts[-1] - starts[0]).total_seconds()),
            ]
    return output
