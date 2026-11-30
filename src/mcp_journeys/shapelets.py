"""Train-only multivariate matrix-profile contrast shapelets."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from mcp_journeys.evaluation import timestamp
from mcp_journeys.matrix_profile import joint_distance_profile


def _numeric_array(value, min_length=3, channels=None):
    """Validate a finite real channels × events array without coercing text."""
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise ValueError("Arrays must contain real numbers")
        array = np.asarray(array, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected a rectangular numeric array") from exc
    if (
        array.ndim != 2
        or array.shape[0] == 0
        or array.shape[1] < min_length
        or (channels is not None and array.shape[0] != channels)
        or not np.all(np.isfinite(array))
    ):
        raise ValueError("Require finite matching channels × events and valid lengths")
    return array


def shapelet_features(encoded, shapelets):
    """Return nearest aligned-window distances and their per-query offsets."""
    if len(shapelets) == 0:
        raise ValueError("At least one shapelet is required")
    arrays = []
    for shapelet in shapelets:
        if not isinstance(shapelet, dict) or "array" not in shapelet:
            raise ValueError("Shapelet records require an array")
        arrays.append(
            _numeric_array(
                shapelet["array"], channels=arrays[0].shape[0] if arrays else None
            )
        )
    queries = [
        _numeric_array(query, max(a.shape[1] for a in arrays), arrays[0].shape[0])
        for query in encoded
    ]
    matrix = np.empty((len(queries), len(arrays)), dtype=float)
    matches = []
    for row, query in enumerate(queries):
        row_matches = []
        for col, shapelet in enumerate(arrays):
            profile = joint_distance_profile(shapelet, query)
            offset = int(np.argmin(profile))
            distance = float(profile[offset])
            matrix[row, col] = distance
            row_matches.append({"distance": distance, "offset": offset})
        matches.append(row_matches)
    return matrix, matches


def discover_shapelets(examples, encoded, m=3, candidate_cap=32, per_class=4):
    """Discover training windows using owner-excluded within/between contrast."""
    for name, value, minimum in (
        ("m", m, 3),
        ("candidate_cap", candidate_cap, 1),
        ("per_class", per_class, 1),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if len(examples) != len(encoded) or not examples:
        raise ValueError(
            "Training examples and encoded arrays must be nonempty and aligned"
        )
    arrays, ids, counts = [], set(), {0: 0, 1: 0}
    required = {"session_id", "label", "checkpoint_timestamp", "events"}
    for example, array in zip(examples, encoded, strict=True):
        if not isinstance(example, Mapping) or not required.issubset(example):
            raise ValueError(
                "Each example requires session ID, label, checkpoint and events"
            )
        sid, label = example["session_id"], example["label"]
        if not isinstance(sid, str) or not sid or sid in ids:
            raise ValueError("Session IDs must be unique nonempty strings")
        if (
            isinstance(label, bool)
            or not isinstance(label, Integral)
            or label not in (0, 1)
        ):
            raise ValueError("Training labels must be integers 0 or 1")
        if not isinstance(example["checkpoint_timestamp"], str):
            raise ValueError("Checkpoints must be timezone-aware timestamp strings")
        timestamp(example["checkpoint_timestamp"])
        array = _numeric_array(array, m, arrays[0].shape[0] if arrays else None)
        if (
            not isinstance(example["events"], (list, tuple))
            or len(example["events"]) != array.shape[1]
        ):
            raise ValueError("Encoded columns must align with example events")
        arrays.append(array)
        ids.add(sid)
        counts[int(label)] += 1
    if any(count < 2 for count in counts.values()):
        raise ValueError("At least two training sessions per class are required")
    encoded = arrays
    candidates = []
    source_ids = {str(cls): [] for cls in (0, 1)}
    for cls in (0, 1):
        sources = sorted(
            (
                (example, array)
                for example, array in zip(examples, encoded, strict=True)
                if example["label"] == cls
            ),
            key=lambda pair: (
                timestamp(pair[0]["checkpoint_timestamp"]),
                pair[0]["session_id"],
            ),
        )[:candidate_cap]
        seen = set()
        for example, array in sources:
            source_ids[str(cls)].append(example["session_id"])
            for offset in range(array.shape[1] - m + 1):
                window = array[:, offset : offset + m]
                key = tuple(map(tuple, window))
                if key in seen:
                    continue
                seen.add(key)
                candidate = {
                    "source_session_id": example["session_id"],
                    "source_class": cls,
                    "source_offset": offset,
                    "source_checkpoint_timestamp": example["checkpoint_timestamp"],
                    "array": array[:, offset : offset + m].tolist(),
                }
                for relation, label in (("within", cls), ("between", 1 - cls)):
                    neighbors = []
                    for reference, reference_array in zip(
                        examples, encoded, strict=True
                    ):
                        if (
                            reference["label"] != label
                            or reference["session_id"] == example["session_id"]
                        ):
                            continue
                        profile = joint_distance_profile(
                            candidate["array"], reference_array
                        )
                        best = int(np.argmin(profile))
                        neighbors.append(
                            (float(profile[best]), reference["session_id"], best)
                        )
                    distance, sid, best = min(neighbors)
                    candidate[f"{relation}_distance"] = distance
                    candidate[f"{relation}_neighbor"] = {
                        "session_id": sid,
                        "offset": best,
                    }
                candidate["contrast"] = (
                    candidate["between_distance"] - candidate["within_distance"]
                )
                candidates.append(candidate)
    selected, selected_arrays = [], set()
    for cls in (0, 1):
        ranked = sorted(
            (candidate for candidate in candidates if candidate["source_class"] == cls),
            key=lambda candidate: (
                -candidate["contrast"],
                candidate["within_distance"],
                timestamp(candidate["source_checkpoint_timestamp"]),
                candidate["source_session_id"],
                candidate["source_offset"],
            ),
        )
        count = 0
        for candidate in ranked:
            key = tuple(map(tuple, candidate["array"]))
            if key in selected_arrays:
                continue
            selected.append(candidate)
            selected_arrays.add(key)
            count += 1
            if count == per_class:
                break
    return {
        "m": m,
        "candidate_session_ids": source_ids,
        "candidates": candidates,
        "selected": selected,
    }
