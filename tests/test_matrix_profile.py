"""Synthetic numerical fixtures only; never research data."""

import numpy as np
import pytest


def test_aligned_joint_mass_matches_brute_force_and_not_channel_minima():
    from mcp_journeys.matrix_profile import joint_distance_profile

    query = np.zeros((2, 3))
    reference = np.array(
        [[0.0, 0.0, 0.0, 9.0, 9.0, 9.0], [9.0, 9.0, 9.0, 0.0, 0.0, 0.0]]
    )
    actual = joint_distance_profile(query, reference)
    expected = [np.linalg.norm(reference[:, i : i + 3] - query) for i in range(4)]
    np.testing.assert_allclose(actual, expected)
    assert actual.min() > 0  # independently minimized channel distances would be zero


def test_constant_zero_channels_have_zero_unnormalized_distance():
    from mcp_journeys.matrix_profile import joint_distance_profile

    np.testing.assert_allclose(
        joint_distance_profile(np.zeros((3, 3)), np.zeros((3, 5))), 0
    )


def test_reference_boundaries_and_source_offsets():
    from mcp_journeys.matrix_profile import class_profile

    query = np.zeros((1, 3))
    references = [("a", np.array([[0.0, 0.0]])), ("b", np.array([[0.0, 8.0]]))]
    with pytest.raises(ValueError, match="reference"):
        class_profile(query, references, 3)
    result = class_profile(query, [("c", np.array([[8.0, 0.0, 0.0, 0.0]]))], 3)
    assert result["mean_distance"] == pytest.approx(0)
    assert result["neighbors"] == [{"session_id": "c", "offset": 1}]


def test_weighted_joint_mass_matches_direct_multivariate_distances():
    from mcp_journeys.matrix_profile import joint_distance_profile

    rng = np.random.default_rng(31)
    query, reference = rng.normal(size=(4, 3)), rng.normal(size=(4, 9))
    weights = np.array([0.0, 0.5, 2.0, 1.0])
    expected = [
        np.sqrt(np.sum(weights[:, None] * (reference[:, i : i + 3] - query) ** 2))
        for i in range(7)
    ]
    np.testing.assert_allclose(
        joint_distance_profile(query, reference, weights),
        expected,
        rtol=1e-10,
        atol=1e-10,
    )


def test_joint_profile_rejects_nonfinite_values_instead_of_silent_nan_scores():
    from mcp_journeys.matrix_profile import joint_distance_profile

    with pytest.raises(ValueError, match="finite"):
        joint_distance_profile(np.array([[np.nan, 0.0, 1.0]]), np.zeros((1, 5)))
    with pytest.raises(ValueError, match="finite"):
        joint_distance_profile(np.zeros((1, 3)), np.zeros((1, 5)), [np.inf])


def test_mass_cache_exact_float64_content_shape_bounded_and_not_poisonable():
    import stumpy

    from mcp_journeys.matrix_profile import (
        joint_distance_profile,
        mass_cache_clear,
        mass_cache_info,
    )

    mass_cache_clear()
    q = np.array([[0, 1, 0]], dtype=np.int32)
    r = np.array([[1, 0, 1, 0, 1]], dtype=np.float32)
    original_q, original_r = q.copy(), r.copy()
    expected = stumpy.mass(q[0].astype(float), r[0].astype(float), normalize=False)
    first = joint_distance_profile(q, r)
    np.testing.assert_allclose(first, expected)
    first[:] = 999
    second = joint_distance_profile(q.astype(float), r.astype(float))
    np.testing.assert_allclose(second, expected)
    assert mass_cache_info().hits >= 1
    assert mass_cache_info().maxsize == 65536
    misses = mass_cache_info().misses
    joint_distance_profile(q, r[:, :4])
    joint_distance_profile(q, r + 2)
    assert mass_cache_info().misses == misses + 2
    np.testing.assert_array_equal(q, original_q)
    np.testing.assert_array_equal(r, original_r)


def test_profile_rejects_invalid_shapes_weights_and_short_mass_windows():
    from mcp_journeys.matrix_profile import joint_distance_profile

    with pytest.raises(ValueError, match="matching"):
        joint_distance_profile(np.zeros((1, 3)), np.zeros((2, 5)))
    with pytest.raises(ValueError, match="nonnegative"):
        joint_distance_profile(np.zeros((1, 3)), np.zeros((1, 5)), [-1.0])
    with pytest.raises(ValueError, match="m >= 3"):
        joint_distance_profile(np.zeros((1, 2)), np.zeros((1, 5)))
