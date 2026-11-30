"""Exact aligned multivariate AB distance profiles using real STUMPY MASS."""

from functools import lru_cache

import numpy as np
import stumpy


@lru_cache(maxsize=65536)
def _mass_cached(query_shape, query_bytes, reference_shape, reference_bytes):
    """Immutable content keys/results prevent aliasing and cache poisoning."""
    query = np.frombuffer(query_bytes, dtype=np.float64).reshape(query_shape).copy()
    reference = (
        np.frombuffer(reference_bytes, dtype=np.float64).reshape(reference_shape).copy()
    )
    return stumpy.mass(query, reference, normalize=False, p=2.0).tobytes()


mass_cache_clear = _mass_cached.cache_clear
mass_cache_info = _mass_cached.cache_info


def joint_distance_profile(query, reference, weights=None):
    """Channels × events; combine squared distances before minimizing offsets."""
    query, reference = (
        np.asarray(query, dtype=float),
        np.asarray(reference, dtype=float),
    )
    if query.ndim != 2 or reference.ndim != 2 or query.shape[0] != reference.shape[0]:
        raise ValueError("Expected matching channels × events arrays")
    m = query.shape[1]
    if m < 3 or reference.shape[1] < m:
        raise ValueError("Require m >= 3 and a reference at least m long")
    weights = (
        np.ones(query.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    )
    if (
        not np.all(np.isfinite(query))
        or not np.all(np.isfinite(reference))
        or not np.all(np.isfinite(weights))
    ):
        raise ValueError("Query, reference and weights must be finite")
    if weights.shape != (query.shape[0],) or np.any(weights < 0):
        raise ValueError("Weights must be nonnegative, one per channel")
    total = np.zeros(reference.shape[1] - m + 1)
    for channel, weight in enumerate(weights):
        q, r = query[channel], reference[channel]
        distances = np.frombuffer(
            _mass_cached(q.shape, q.tobytes(), r.shape, r.tobytes()), dtype=np.float64
        )
        total += weight * np.square(distances)
    return np.sqrt(np.maximum(total, 0))


def class_profile(query, references, m):
    """Mean of each query-window nearest joint distance, preserving sessions."""
    references = [(sid, array) for sid, array in references if array.shape[1] >= m]
    if not references or query.shape[1] < m:
        raise ValueError("No eligible reference/query windows")
    distances, neighbors = [], []
    for i in range(query.shape[1] - m + 1):
        candidates = []
        for sid, reference in references:
            profile = joint_distance_profile(query[:, i : i + m], reference)
            offset = int(np.argmin(profile))
            candidates.append((float(profile[offset]), sid, offset))
        distance, sid, offset = min(candidates)
        distances.append(distance)
        neighbors.append({"session_id": sid, "offset": offset})
    return {
        "mean_distance": float(np.mean(distances)),
        "distances": distances,
        "neighbors": neighbors,
    }
