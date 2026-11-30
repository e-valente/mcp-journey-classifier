"""Train-only first-order categorical Markov baseline."""

from collections import Counter
from collections.abc import Mapping
from math import log

from .evaluation import timestamp


def _validate_rows(rows):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("Rows must be a list or tuple of session prefixes")
    for row in rows:
        if not isinstance(row, Mapping) or not {
            "session_id",
            "label",
            "checkpoint_timestamp",
            "events",
        }.issubset(row):
            raise ValueError("Each row requires session, label, checkpoint and events")
        if not isinstance(row["session_id"], str) or not row["session_id"]:
            raise ValueError("Session IDs must be nonempty strings")
        if not isinstance(row["checkpoint_timestamp"], str):
            raise ValueError("Checkpoint must be a timezone-aware timestamp string")
        timestamp(row["checkpoint_timestamp"])
        events = row["events"]
        if not isinstance(events, (list, tuple)) or not events:
            raise ValueError("Each session prefix must contain events")
        for event in events:
            if not isinstance(event, Mapping) or any(
                not isinstance(event.get(key), str) or not event[key]
                for key in ("tool_name", "request_outcome")
            ):
                raise ValueError(
                    "Event tokens require nonempty tool and outcome strings"
                )


def _validate_model(model):
    required = {
        "schema_version",
        "alpha",
        "vocabulary",
        "training_session_ids",
        "classes",
    }
    if not isinstance(model, dict) or not required.issubset(model):
        raise ValueError("Missing transition model fields")
    if any(
        type(model[key]) is not int or model[key] != 1
        for key in ("schema_version", "alpha")
    ):
        raise ValueError("Only schema version 1 and fixed alpha=1 are supported")
    vocabulary = model["vocabulary"]
    if (
        not isinstance(vocabulary, list)
        or len(vocabulary) < 2
        or vocabulary[0] is not None
    ):
        raise ValueError("Vocabulary requires a null unknown slot and observed tokens")
    tokens = vocabulary[1:]
    if any(
        not isinstance(token, list)
        or len(token) != 2
        or any(not isinstance(value, str) or not value for value in token)
        for token in tokens
    ):
        raise ValueError("Invalid vocabulary token")
    if tokens != [list(token) for token in sorted({tuple(token) for token in tokens})]:
        raise ValueError("Observed vocabulary must be sorted and unique")
    ids = model["training_session_ids"]
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(sid, str) or not sid for sid in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("Training session IDs must be sorted, nonempty and unique")
    classes = model["classes"]
    if not isinstance(classes, dict) or set(classes) != {"0", "1"}:
        raise ValueError("Model must contain both classes")
    if any(
        not isinstance(part, dict)
        or not {"session_count", "initial_counts", "transition_counts"}.issubset(part)
        for part in classes.values()
    ):
        raise ValueError("Missing class count fields")
    _validate_counts(model)


def _validate_counts(model):
    size = len(model["vocabulary"])
    total = 0
    for label in ("0", "1"):
        part = model["classes"][label]
        count = part["session_count"]
        initials = part["initial_counts"]
        if type(count) is not int or count < 1:
            raise ValueError("Both classes require positive integer session counts")
        if (
            not isinstance(initials, list)
            or len(initials) != size
            or any(type(value) is not int or value < 0 for value in initials)
            or sum(initials) != count
            or initials[0] != 0
        ):
            raise ValueError("Invalid initial counts")
        transitions = part["transition_counts"]
        if not isinstance(transitions, dict):
            raise ValueError("Transition counts must be a dictionary")
        for key, value in transitions.items():
            if type(value) is not int or value < 1:
                raise ValueError("Transition counts must be positive integers")
            if not isinstance(key, str) or len(key.split(":")) != 2:
                raise ValueError("Invalid transition count key")
            source, destination = map(int, key.split(":"))
            if key != f"{source}:{destination}" or not (
                0 < source < size and 0 < destination < size
            ):
                raise ValueError("Transition count index outside observed vocabulary")
        total += count
    if total != len(model["training_session_ids"]):
        raise ValueError("Session counts disagree with training IDs")


def score_transition_model(model, rows):
    """Return ordered class-1 minus class-0 log joints, not probabilities."""
    _validate_model(model)
    _validate_rows(rows)
    session_ids = [row["session_id"] for row in rows]
    if not rows or len(session_ids) != len(set(session_ids)):
        raise ValueError("Scoring requires nonempty, unique session prefixes")
    if set(session_ids).intersection(model["training_session_ids"]):
        raise ValueError("Scoring and training sessions must be disjoint")
    vocabulary = model["vocabulary"]
    lookup = {
        tuple(token): i for i, token in enumerate(vocabulary) if token is not None
    }
    size = len(vocabulary)
    total = sum(part["session_count"] for part in model["classes"].values())
    outgoing_by_class = {}
    for label, part in model["classes"].items():
        outgoing = Counter()
        for key, value in part["transition_counts"].items():
            outgoing[int(key.split(":")[0])] += value
        outgoing_by_class[label] = outgoing
    result = []
    for row in rows:
        tokens = [
            lookup.get((event["tool_name"], event["request_outcome"]), 0)
            for event in row["events"]
        ]
        joints = []
        for label in ("0", "1"):
            part = model["classes"][label]
            count = part["session_count"]
            transitions = part["transition_counts"]
            outgoing = outgoing_by_class[label]
            joint = log((count + 1) / (total + 2))
            joint += log((part["initial_counts"][tokens[0]] + 1) / (count + size))
            for source, destination in zip(tokens, tokens[1:]):
                joint += log(
                    (transitions.get(f"{source}:{destination}", 0) + 1)
                    / (outgoing[source] + size)
                )
            joints.append(joint)
        result.append(
            {
                "session_id": row["session_id"],
                "label": row["label"],
                "checkpoint_timestamp": row["checkpoint_timestamp"],
                "score": joints[1] - joints[0],
            }
        )
    return result


def fit_transition_model(rows):
    """Fit initial/transition counts on separate labeled session prefixes."""
    _validate_rows(rows)
    session_ids = [row["session_id"] for row in rows]
    if len(session_ids) != len(set(session_ids)):
        raise ValueError("Training session IDs must be unique")
    if any(type(row["label"]) is not int or row["label"] not in (0, 1) for row in rows):
        raise ValueError("Training labels must be binary integers 0 or 1")
    if {row["label"] for row in rows} != {0, 1}:
        raise ValueError("Training requires both classes 0 and 1")
    vocabulary = [None] + [
        list(token)
        for token in sorted(
            {
                (event["tool_name"], event["request_outcome"])
                for row in rows
                for event in row["events"]
            }
        )
    ]
    lookup = {
        tuple(token): i for i, token in enumerate(vocabulary) if token is not None
    }
    classes = {}
    for label in (0, 1):
        selected = [row for row in rows if row["label"] == label]
        initials = [0] * len(vocabulary)
        counts = Counter()
        for row in selected:
            tokens = [
                lookup[(event["tool_name"], event["request_outcome"])]
                for event in row["events"]
            ]
            initials[tokens[0]] += 1
            counts.update(zip(tokens, tokens[1:]))
        classes[str(label)] = {
            "session_count": len(selected),
            "initial_counts": initials,
            "transition_counts": {
                f"{source}:{destination}": count
                for (source, destination), count in sorted(counts.items())
            },
        }
    return {
        "schema_version": 1,
        "alpha": 1,
        "vocabulary": vocabulary,
        "training_session_ids": sorted(row["session_id"] for row in rows),
        "classes": classes,
    }
