"""Independent numerical and contract tests for train-only MP shapelets."""

import numpy as np
import pytest
import stumpy


@pytest.mark.parametrize(
    "queries, shapes",
    [
        ([], []),
        ([np.ones((1, 4))], [{"array": [[1, 2]]}]),
        ([np.ones((1, 2))], [{"array": [[1, 2, 3]]}]),
        ([np.ones((2, 3))], [{"array": [[1, 2, 3]]}]),
        ([np.ones((1, 3))], [{"array": [[1, np.inf, 3]]}]),
        ([np.array([[1, np.nan, 3]])], [{"array": [[1, 2, 3]]}]),
        ([np.ones(3)], [{"array": [[1, 2, 3]]}]),
        ([], [{"array": np.empty((0, 3))}]),
        ([], [{"array": [["1", "2", "3"]]}]),
        ([], [{"array": [[1j, 2j, 3j]]}]),
        ([], [{"array": [[1, 2, 3]]}, {"array": np.ones((2, 3))}]),
        ([], [{}]),
    ],
)
def test_features_reject_invalid_inputs_even_with_no_queries(queries, shapes):
    from mcp_journeys.shapelets import shapelet_features

    with pytest.raises(ValueError):
        shapelet_features(queries, shapes)


def test_empty_query_batch_has_explicit_shape():
    from mcp_journeys.shapelets import shapelet_features

    matrix, matches = shapelet_features([], [{"array": [[1, 2, 3]]}])
    assert matrix.shape == (0, 1)
    assert matches == []


def test_features_align_channels_before_minimizing_and_use_first_tie():
    from mcp_journeys.shapelets import shapelet_features

    query = np.array([[0, 0, 0, 10, 10, 10], [10, 10, 10, 0, 0, 0]])
    shapes = [{"array": [[0, 0, 0], [0, 0, 0]]}]
    matrix, matches = shapelet_features([query, np.zeros((2, 5))], shapes)
    assert matrix[0, 0] == pytest.approx(np.sqrt(300))
    assert matches[0][0]["offset"] == 0
    assert matches[1][0] == {"distance": 0.0, "offset": 0}


def _training_rows():
    arrays = [
        np.array([[0, 0, 0, 0]], dtype=float),
        np.array([[2, 2, 2, 2]], dtype=float),
        np.array([[10, 10, 10, 10]], dtype=float),
        np.array([[11, 11, 11, 11]], dtype=float),
    ]
    examples = [
        {
            "session_id": sid,
            "label": label,
            "checkpoint_timestamp": f"2026-01-0{i + 1}T00:00:00Z",
            "events": [{} for _ in array.T],
        }
        for i, (sid, label, array) in enumerate(
            zip(["a", "b", "c", "d"], [0, 0, 1, 1], arrays, strict=True)
        )
    ]
    return examples, arrays


def test_discovery_reports_owner_excluded_train_neighbors_and_exact_schema():
    from mcp_journeys.shapelets import discover_shapelets

    examples, arrays = _training_rows()
    result = discover_shapelets(examples, arrays)
    assert set(result) >= {"m", "candidate_session_ids", "candidates", "selected"}
    assert result["m"] == 3
    assert result["candidate_session_ids"] == {"0": ["a", "b"], "1": ["c", "d"]}
    expected_keys = {
        "source_session_id",
        "source_class",
        "source_offset",
        "source_checkpoint_timestamp",
        "array",
        "within_distance",
        "between_distance",
        "contrast",
        "within_neighbor",
        "between_neighbor",
    }
    for candidate in result["candidates"]:
        assert set(candidate) == expected_keys
        assert type(candidate["source_class"]) is int
        source = candidate["source_session_id"]
        cls = candidate["source_class"]
        window = np.asarray(candidate["array"])
        assert candidate["within_neighbor"]["session_id"] != source
        for relation, label in (("within", cls), ("between", 1 - cls)):
            neighbors = [
                (
                    float(np.linalg.norm(window - array[:, off : off + 3])),
                    example["session_id"],
                    off,
                )
                for example, array in zip(examples, arrays, strict=True)
                if example["label"] == label and example["session_id"] != source
                for off in range(array.shape[1] - 2)
            ]
            distance, sid, offset = min(neighbors)
            assert candidate[f"{relation}_distance"] == pytest.approx(distance)
            assert candidate[f"{relation}_neighbor"] == {
                "session_id": sid,
                "offset": offset,
            }
        assert candidate["contrast"] == pytest.approx(
            candidate["between_distance"] - candidate["within_distance"]
        )
    first = next(c for c in result["candidates"] if c["source_session_id"] == "a")
    assert first["within_distance"] == pytest.approx(np.sqrt(12))


def test_source_budget_is_chronological_and_dedup_keeps_first_owner_offset():
    from mcp_journeys.shapelets import discover_shapelets

    examples, arrays = _training_rows()
    arrays[1] = arrays[0].copy()
    examples[0]["checkpoint_timestamp"] = "2026-01-01T03:00:00+03:00"
    examples[1]["checkpoint_timestamp"] = "2025-12-31T23:30:00-01:00"
    examples.reverse()
    arrays.reverse()
    result = discover_shapelets(examples, arrays, candidate_cap=1)
    assert result["candidate_session_ids"] == {"0": ["a"], "1": ["c"]}
    assert len(result["candidates"]) == 2
    first = result["candidates"][0]
    assert first["source_session_id"] == "a"
    assert first["source_offset"] == 0
    assert first["within_distance"] == 0.0
    assert first["within_neighbor"] == {"session_id": "b", "offset": 0}
    assert result["candidates"][1]["within_neighbor"]["session_id"] == "d"
    expanded = discover_shapelets(examples, arrays, candidate_cap=2)
    assert expanded["candidate_session_ids"]["0"] == ["a", "b"]
    zero_candidates = [c for c in expanded["candidates"] if c["source_class"] == 0]
    assert [(c["source_session_id"], c["source_offset"]) for c in zero_candidates] == [
        ("a", 0)
    ]


def test_selection_ranks_negative_contrasts_with_per_class_limits():
    from mcp_journeys.shapelets import discover_shapelets

    examples, _ = _training_rows()
    arrays = [np.full((1, 4), value, dtype=float) for value in (-2, 2, 0, 10)]
    examples[1]["checkpoint_timestamp"] = examples[0]["checkpoint_timestamp"]
    order = [3, 1, 2, 0]
    result = discover_shapelets(
        [examples[i] for i in order], [arrays[i] for i in order], per_class=1
    )
    assert len(result["candidates"]) == 4
    assert all(c["contrast"] < 0 for c in result["candidates"])
    assert [c["source_session_id"] for c in result["selected"]] == ["a", "d"]
    for cls in (0, 1):
        ranked = sorted(
            (c for c in result["candidates"] if c["source_class"] == cls),
            key=lambda c: (
                -c["contrast"],
                c["within_distance"],
                c["source_checkpoint_timestamp"],
                c["source_session_id"],
                c["source_offset"],
            ),
        )
        assert result["selected"][cls] == ranked[0]


def test_global_dedup_skips_repeated_content_without_widening_source_budget():
    from mcp_journeys.shapelets import discover_shapelets

    examples, _ = _training_rows()
    arrays = [np.full((1, 4), value, dtype=float) for value in (0, 1, 0, 1)]
    limited = discover_shapelets(examples, arrays, candidate_cap=1, per_class=2)
    assert len(limited["candidates"]) == 2
    assert len(limited["selected"]) == 1
    assert limited["selected"][0]["source_class"] == 0
    expanded = discover_shapelets(examples, arrays, candidate_cap=2, per_class=1)
    assert len(expanded["candidates"]) == 4
    assert [c["source_session_id"] for c in expanded["selected"]] == ["a", "d"]
    zeros = discover_shapelets(examples, [np.zeros((1, 4)) for _ in examples])
    assert len(zeros["candidates"]) == 2
    assert all(c["contrast"] == 0.0 for c in zeros["candidates"])
    assert len(zeros["selected"]) == 1


@pytest.mark.parametrize(
    "parameter, value",
    [
        ("m", 2),
        ("m", 0),
        ("m", 3.0),
        ("m", True),
        ("candidate_cap", 0),
        ("candidate_cap", -1),
        ("candidate_cap", 1.5),
        ("candidate_cap", True),
        ("per_class", 0),
        ("per_class", -1),
        ("per_class", 1.5),
        ("per_class", True),
    ],
)
def test_discovery_rejects_invalid_integer_budgets(parameter, value):
    from mcp_journeys.shapelets import discover_shapelets

    examples, arrays = _training_rows()
    with pytest.raises(ValueError):
        discover_shapelets(examples, arrays, **{parameter: value})


@pytest.mark.parametrize(
    "case",
    [
        "mismatched_count",
        "duplicate_id",
        "empty_id",
        "numeric_id",
        "bad_label",
        "float_label",
        "bool_label",
        "string_label",
        "one_class_session",
        "missing_class",
        "not_finite",
        "channel_mismatch",
        "short_array",
        "empty_channel",
        "flat_array",
        "text_array",
        "complex_array",
        "event_count",
        "missing_events",
        "missing_label",
        "missing_checkpoint",
        "naive_checkpoint",
        "bad_checkpoint",
        "empty_training",
    ],
)
def test_discovery_rejects_malformed_training_inputs(case):
    from mcp_journeys.shapelets import discover_shapelets

    examples, arrays = _training_rows()
    if case == "mismatched_count":
        arrays.pop()
    elif case == "duplicate_id":
        examples[1]["session_id"] = examples[0]["session_id"]
    elif case == "empty_id":
        examples[0]["session_id"] = ""
    elif case == "numeric_id":
        examples[0]["session_id"] = 5
    elif case.endswith("label") and case != "missing_label":
        examples[0]["label"] = {
            "bad_label": 2,
            "float_label": 0.0,
            "bool_label": False,
            "string_label": "0",
        }[case]
    elif case in {"one_class_session", "missing_class"}:
        keep = [0, 2, 3] if case == "one_class_session" else [0, 1]
        examples, arrays = [examples[i] for i in keep], [arrays[i] for i in keep]
    elif case in {
        "not_finite",
        "channel_mismatch",
        "short_array",
        "empty_channel",
        "flat_array",
        "text_array",
        "complex_array",
    }:
        arrays[-1] = {
            "not_finite": np.array([[1, np.nan, 2, 3]]),
            "channel_mismatch": np.zeros((2, 4)),
            "short_array": np.zeros((1, 2)),
            "empty_channel": np.zeros((0, 4)),
            "flat_array": np.zeros(4),
            "text_array": np.array([["0", "0", "0", "0"]]),
            "complex_array": np.ones((1, 4), dtype=complex),
        }[case]
    elif case == "event_count":
        examples[0]["events"].pop()
    elif case.startswith("missing_"):
        examples[0].pop(
            {
                "missing_events": "events",
                "missing_label": "label",
                "missing_checkpoint": "checkpoint_timestamp",
            }[case]
        )
    elif case in {"naive_checkpoint", "bad_checkpoint"}:
        examples[0]["checkpoint_timestamp"] = (
            "2026-01-01T00:00:00" if case == "naive_checkpoint" else "invalid"
        )
    elif case == "empty_training":
        examples, arrays = [], []
    with pytest.raises(ValueError):
        discover_shapelets(examples, arrays, candidate_cap=1)


@pytest.mark.parametrize("m, channels", [(3, 1), (3, 3), (4, 2)])
def test_discovery_matches_independent_numpy_oracle(m, channels):
    from mcp_journeys.shapelets import discover_shapelets, shapelet_features

    rng = np.random.default_rng(710)
    examples, arrays = [], []
    for i in range(6):
        array = rng.normal(size=(channels, m + i % 3))
        arrays.append(array)
        examples.append(
            {
                "session_id": f"s{i}",
                "label": i % 2,
                "checkpoint_timestamp": f"2026-01-0{6 - i}T00:00:00Z",
                "events": [{} for _ in array.T],
            }
        )
    before = [array.copy() for array in arrays]
    result = discover_shapelets(examples, arrays, m=m, candidate_cap=2, per_class=2)
    expected_candidates = []
    expected_sources = {}
    for cls in (0, 1):
        sources = sorted(
            (i for i, example in enumerate(examples) if example["label"] == cls),
            key=lambda i: (
                examples[i]["checkpoint_timestamp"],
                examples[i]["session_id"],
            ),
        )[:2]
        expected_sources[str(cls)] = [examples[i]["session_id"] for i in sources]
        for i in sources:
            for offset in range(arrays[i].shape[1] - m + 1):
                window = arrays[i][:, offset : offset + m]
                candidate = {
                    "source_session_id": examples[i]["session_id"],
                    "source_class": cls,
                    "source_offset": offset,
                    "source_checkpoint_timestamp": examples[i]["checkpoint_timestamp"],
                    "array": window.tolist(),
                }
                for relation, label in (("within", cls), ("between", 1 - cls)):
                    nearest = min(
                        (
                            float(np.linalg.norm(window - array[:, off : off + m])),
                            example["session_id"],
                            off,
                        )
                        for example, array in zip(examples, arrays, strict=True)
                        if example["label"] == label
                        and example["session_id"] != examples[i]["session_id"]
                        for off in range(array.shape[1] - m + 1)
                    )
                    distance, sid, off = nearest
                    candidate[f"{relation}_distance"] = distance
                    candidate[f"{relation}_neighbor"] = {
                        "session_id": sid,
                        "offset": off,
                    }
                candidate["contrast"] = (
                    candidate["between_distance"] - candidate["within_distance"]
                )
                expected_candidates.append(candidate)
    assert result["candidate_session_ids"] == expected_sources
    assert len(result["candidates"]) == len(expected_candidates)
    for actual, expected in zip(result["candidates"], expected_candidates, strict=True):
        for key in actual:
            if key in {"within_distance", "between_distance", "contrast"}:
                assert actual[key] == pytest.approx(expected[key], abs=1e-7)
            else:
                assert actual[key] == expected[key]
    expected_selected = []
    for cls in (0, 1):
        expected_selected.extend(
            sorted(
                (c for c in expected_candidates if c["source_class"] == cls),
                key=lambda c: (
                    -c["contrast"],
                    c["within_distance"],
                    c["source_checkpoint_timestamp"],
                    c["source_session_id"],
                    c["source_offset"],
                ),
            )[:2]
        )

    def identity(candidate):
        return candidate["source_session_id"], candidate["source_offset"]

    assert list(map(identity, result["selected"])) == list(
        map(identity, expected_selected)
    )
    matrix, matches = shapelet_features(arrays, result["selected"])
    for i, array in enumerate(arrays):
        for j, shape in enumerate(result["selected"]):
            window = np.asarray(shape["array"])
            distances = [
                np.linalg.norm(window - array[:, off : off + m])
                for off in range(array.shape[1] - m + 1)
            ]
            off = int(np.argmin(distances))
            assert matrix[i, j] == pytest.approx(distances[off], abs=1e-7)
            assert matches[i][j] == {"distance": matrix[i, j], "offset": off}
    for array, original in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(array, original)


def test_features_match_actual_nonnormalized_mass_channel_combination():
    from mcp_journeys.shapelets import shapelet_features

    window = np.array([[0.2, 1.3, -0.5], [3.0, -2.1, 0.7]])
    reference = np.array([[4.0, -1.1, 0.8, 1.3, -0.5], [0.3, 2.2, 3.0, -2.1, 0.7]])
    profiles = [
        stumpy.mass(q, r, normalize=False, p=2.0)
        for q, r in zip(window, reference, strict=True)
    ]
    profile = np.sqrt(np.square(profiles).sum(axis=0))
    offset = int(np.argmin(profile))
    matrix, matches = shapelet_features([reference], [{"array": window.tolist()}])
    assert matrix[0, 0] == profile[offset]
    assert matches == [[{"distance": matrix[0, 0], "offset": offset}]]


def test_nearest_distance_ties_use_session_id_then_offset_not_input_order():
    from mcp_journeys.shapelets import discover_shapelets

    examples, arrays = _training_rows()
    arrays[2] = arrays[3] = np.ones((1, 4))
    arrays[0] = arrays[1] = np.zeros((1, 4))
    result = discover_shapelets(examples[::-1], arrays[::-1])
    for candidate in result["candidates"]:
        assert candidate["within_neighbor"] == {
            "session_id": "b" if candidate["source_class"] == 0 else "d",
            "offset": 0,
        }
        assert candidate["between_neighbor"] == {
            "session_id": "c" if candidate["source_class"] == 0 else "a",
            "offset": 0,
        }


def test_equal_contrast_prefers_smaller_within_distance_before_checkpoint():
    from mcp_journeys.shapelets import discover_shapelets

    examples, _ = _training_rows()
    examples.append(
        dict(
            examples[0], session_id="early", checkpoint_timestamp="2025-01-01T00:00:00Z"
        )
    )
    arrays = [np.full((1, 4), value, dtype=float) for value in (0, 1, 1, 1, 4)]
    result = discover_shapelets(examples, arrays, per_class=2)
    assert [c["source_session_id"] for c in result["selected"][:2]] == ["a", "early"]
    assert result["selected"][0]["contrast"] == result["selected"][1]["contrast"] == 0.0


def test_default_source_cap_and_selection_cap_are_not_widened():
    from mcp_journeys.shapelets import discover_shapelets

    examples = [
        {
            "session_id": f"c{cls}-{i:02d}",
            "label": cls,
            "checkpoint_timestamp": "2026-01-01T00:00:00Z",
            "events": [{}, {}, {}],
        }
        for cls in (0, 1)
        for i in range(33)
    ]
    arrays = [np.zeros((1, 3)) for _ in examples]
    result = discover_shapelets(examples[::-1], arrays[::-1])
    assert result["candidate_session_ids"] == {
        str(cls): [f"c{cls}-{i:02d}" for i in range(32)] for cls in (0, 1)
    }
    assert len(result["candidates"]) == 2
    assert len(result["selected"]) == 1
    rows, values = _training_rows()
    values = [
        np.array([[i, i + 1, i + 3, i + 6, i + 10]], dtype=float) for i in range(4)
    ]
    for row in rows:
        row["events"] = [{}] * 5
    larger = discover_shapelets(rows, values)
    assert [c["source_class"] for c in larger["selected"]] == [0] * 4 + [1] * 4


def test_reference_windows_never_cross_session_boundaries():
    from mcp_journeys.shapelets import discover_shapelets

    arrays = [
        np.array([values], dtype=float)
        for values in (
            [1, 2, 3, 1, 2, 3],
            [8, 8, 1],
            [2, 3, 8],
            [9, 9, 9],
            [10, 10, 10],
        )
    ]
    examples = [
        {
            "session_id": sid,
            "label": label,
            "checkpoint_timestamp": f"2026-01-0{i + 1}T00:00:00Z",
            "events": [{} for _ in array.T],
        }
        for i, (sid, label, array) in enumerate(
            zip(["a", "b", "c", "d", "e"], [0, 0, 0, 1, 1], arrays, strict=True)
        )
    ]
    result = discover_shapelets(examples, arrays, candidate_cap=1)
    first = result["candidates"][0]
    assert first["array"] == [[1.0, 2.0, 3.0]]
    assert first["within_neighbor"] == {"session_id": "c", "offset": 0}
    assert first["within_distance"] == pytest.approx(np.sqrt(27))


def test_selection_checkpoint_ties_use_actual_instants_not_iso_text():
    from mcp_journeys.shapelets import discover_shapelets

    examples, _ = _training_rows()
    examples[0]["checkpoint_timestamp"] = "2026-01-01T03:00:00+03:00"
    examples[1]["checkpoint_timestamp"] = "2025-12-31T23:30:00-01:00"
    arrays = [np.full((1, 4), value, dtype=float) for value in (-2, 2, 0, 10)]
    result = discover_shapelets(examples, arrays, per_class=1)
    assert result["selected"][0]["source_session_id"] == "a"


def test_same_owner_equal_rank_windows_prefer_smaller_source_offset():
    from mcp_journeys.shapelets import discover_shapelets

    examples, _ = _training_rows()
    arrays = [np.zeros((2, 4)) for _ in examples]
    arrays[0] = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
    result = discover_shapelets(examples, arrays, per_class=1)
    owned = [c for c in result["candidates"] if c["source_session_id"] == "a"]
    assert [c["source_offset"] for c in owned] == [0, 1]
    assert owned[0]["within_distance"] == owned[1]["within_distance"]
    assert owned[0]["contrast"] == owned[1]["contrast"] == 0.0
    assert result["selected"][0]["source_session_id"] == "a"
    assert result["selected"][0]["source_offset"] == 0


def test_features_match_direct_aligned_distances_for_variable_length_queries():
    from mcp_journeys.shapelets import shapelet_features

    shapes = [
        {"array": [[0, 1, 2], [2, 1, 0]]},
        {"array": [[3, 2, 1], [0, 1, 2]]},
    ]
    queries = [
        np.array([[9, 0, 1, 2, 8], [8, 2, 1, 0, 9]], dtype=float),
        np.array([[3, 2, 1], [0, 1, 2]], dtype=float),
    ]
    matrix, matches = shapelet_features(queries, shapes)
    assert matrix.shape == (2, 2)
    for row, query in enumerate(queries):
        for col, shape in enumerate(shapes):
            window = np.asarray(shape["array"])
            profile = np.array(
                [
                    np.linalg.norm(query[:, i : i + 3] - window)
                    for i in range(query.shape[1] - 2)
                ]
            )
            offset = int(np.argmin(profile))
            np.testing.assert_allclose(matrix[row, col], profile[offset], atol=1e-7)
            assert matches[row][col] == {"distance": matrix[row, col], "offset": offset}
