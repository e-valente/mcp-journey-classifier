"""Synthetic-only tests for the class-conditional transition baseline."""

import copy
import json
import math

import pytest

from mcp_journeys import transitions


def example(sid, label, tools):
    return {
        "session_id": sid,
        "label": label,
        "checkpoint_timestamp": "2026-01-01T00:00:00+00:00",
        "events": [{"tool_name": tool, "request_outcome": "success"} for tool in tools],
    }


def training():
    return [
        example("negative", 0, ["a", "b", "a"]),
        example("positive", 1, ["b", "b", "a"]),
        example("positive-2", 1, ["b"]),
    ]


def test_fit_counts_initial_tokens_and_within_session_transitions():
    model = transitions.fit_transition_model(training())
    assert model["schema_version"] == 1
    assert model["alpha"] == 1
    assert model["vocabulary"] == [None, ["a", "success"], ["b", "success"]]
    assert model["training_session_ids"] == ["negative", "positive", "positive-2"]
    assert model["classes"] == {
        "0": {
            "session_count": 1,
            "initial_counts": [0, 1, 0],
            "transition_counts": {"1:2": 1, "2:1": 1},
        },
        "1": {
            "session_count": 2,
            "initial_counts": [0, 0, 2],
            "transition_counts": {"2:1": 1, "2:2": 1},
        },
    }


def test_score_is_smoothed_log_joint_difference_in_input_order():
    model = transitions.fit_transition_model(training())
    rows = [example("z", 1, ["b", "b", "a"]), example("a", 0, ["a"])]
    scored = transitions.score_transition_model(model, rows)
    # K=3 includes unknown. Priors are 2/5 and 3/5, not raw 1/3 and 2/3.
    negative = math.log(2 / 5) + math.log(1 / 4)
    negative += math.log(1 / 4) + math.log(2 / 4)
    positive = math.log(3 / 5) + math.log(3 / 5)
    positive += math.log(2 / 5) + math.log(2 / 5)
    single_negative = math.log(2 / 5) + math.log(2 / 4)
    single_positive = math.log(3 / 5) + math.log(1 / 5)
    assert scored == [
        {
            "session_id": "z",
            "label": 1,
            "checkpoint_timestamp": rows[0]["checkpoint_timestamp"],
            "score": pytest.approx(positive - negative),
        },
        {
            "session_id": "a",
            "label": 0,
            "checkpoint_timestamp": rows[1]["checkpoint_timestamp"],
            "score": pytest.approx(single_positive - single_negative),
        },
    ]


@pytest.mark.parametrize(
    "rows", [[], [example("only", 0, ["a"])], [example("only", 1, ["a"])]]
)
def test_fit_requires_nonempty_training_with_both_classes(rows):
    with pytest.raises(ValueError, match="both classes"):
        transitions.fit_transition_model(rows)


@pytest.mark.parametrize("label", [0, 1])
def test_fit_rejects_duplicate_session_even_across_classes(label):
    rows = training()
    rows.append(example("negative", label, ["a"]))
    with pytest.raises(ValueError, match="unique"):
        transitions.fit_transition_model(rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("session_id", ""),
        ("session_id", None),
        ("session_id", 2),
        ("events", []),
        ("events", None),
        ("events", [None]),
        ("events", [{"tool_name": "a"}]),
        ("events", [{"tool_name": "", "request_outcome": "success"}]),
        ("events", [{"tool_name": "a", "request_outcome": float("nan")}]),
        ("checkpoint_timestamp", "bad"),
        ("checkpoint_timestamp", "2026-01-01T00:00:00"),
        ("checkpoint_timestamp", float("inf")),
    ],
)
def test_fit_and_score_reject_invalid_prefix_fields(field, value):
    rows = training()
    rows[0][field] = value
    with pytest.raises(ValueError):
        transitions.fit_transition_model(rows)
    model = transitions.fit_transition_model(training())
    row = example("held-out", None, ["a"])
    row[field] = value
    with pytest.raises(ValueError):
        transitions.score_transition_model(model, [row])


@pytest.mark.parametrize(
    "label", [False, True, 0.0, 1.0, "0", None, float("nan"), [], 2]
)
def test_fit_rejects_nonbinary_integer_labels(label):
    rows = training()
    rows[0]["label"] = label
    with pytest.raises(ValueError, match="labels"):
        transitions.fit_transition_model(rows)


@pytest.mark.parametrize(
    "rows",
    [[], [example("negative", None, ["a"])], [example("held-out", 0, ["a"])] * 2],
)
def test_score_requires_nonempty_unique_held_out_sessions(rows):
    model = transitions.fit_transition_model(training())
    with pytest.raises(ValueError):
        transitions.score_transition_model(model, rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("session_count", 0),
        ("session_count", -1),
        ("session_count", 1.5),
        ("session_count", float("inf")),
        ("session_count", True),
        ("initial_counts", [0, -1, 2]),
        ("initial_counts", [0, float("nan"), 0]),
        ("initial_counts", [0, 1]),
        ("initial_counts", [0, 2, 0]),
        ("transition_counts", {"1:2": -1}),
        ("transition_counts", {"1:2": float("inf")}),
        ("transition_counts", {"1:2": 0.5}),
        ("transition_counts", {"1:2": True}),
        ("transition_counts", {"1:9": 1}),
        ("transition_counts", {"invalid": 1}),
    ],
)
def test_score_rejects_invalid_model_counts(field, value):
    model = transitions.fit_transition_model(training())
    model["classes"]["0"][field] = value
    with pytest.raises(ValueError):
        transitions.score_transition_model(model, [example("new", None, ["b"])])


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("alpha", 2),
        ("alpha", True),
        ("vocabulary", []),
        ("vocabulary", [None]),
        ("vocabulary", ["__UNK__", ["a", "success"], ["b", "success"]]),
        ("vocabulary", [None, ["a", "success"], ["a", "success"]]),
        ("vocabulary", [None, ["a", float("nan")], ["b", "success"]]),
        ("training_session_ids", ["negative", "positive", "positive"]),
        ("training_session_ids", ["negative", "positive", None]),
        ("classes", {}),
        ("classes", None),
    ],
)
def test_score_rejects_malformed_model_schema(field, value):
    model = transitions.fit_transition_model(training())
    model[field] = value
    with pytest.raises(ValueError):
        transitions.score_transition_model(model, [example("new", None, ["a"])])


@pytest.mark.parametrize("model", [None, {}, {"schema_version": 1}])
def test_score_rejects_missing_model_fields(model):
    with pytest.raises(ValueError):
        transitions.score_transition_model(model, [example("new", None, ["a"])])


def test_unknown_and_unseen_transitions_have_hand_computed_finite_scores():
    model = transitions.fit_transition_model(training())
    rows = [example("unknown", None, ["new-tool", "a", "a"])]
    negative = math.log(2 / 5) + math.log(1 / 4) + math.log(1 / 3) + math.log(1 / 4)
    positive = math.log(3 / 5) + math.log(1 / 5) + math.log(1 / 3) + math.log(1 / 3)
    score = transitions.score_transition_model(model, rows)[0]["score"]
    assert math.isfinite(score)
    assert score == pytest.approx(positive - negative)


def test_unknown_is_not_an_observed_lexical_reserved_token():
    rows = [example("zero", 0, ["__UNK__"]), example("one", 1, ["a"])]
    model = transitions.fit_transition_model(rows)
    assert model["vocabulary"] == [None, ["__UNK__", "success"], ["a", "success"]]
    held_out = [
        example("known", None, ["__UNK__"]),
        example("unknown", None, ["other"]),
    ]
    scores = transitions.score_transition_model(model, held_out)
    assert scores[0]["score"] == pytest.approx(-math.log(2))
    assert scores[1]["score"] == pytest.approx(0)


def test_transitions_never_cross_session_boundaries():
    rows = [
        example("zero-a", 0, ["a", "b"]),
        example("zero-b", 0, ["c", "a"]),
        example("one", 1, ["c", "b"]),
    ]
    model = transitions.fit_transition_model(rows)
    assert model["classes"]["0"]["transition_counts"] == {"1:2": 1, "3:1": 1}
    assert model["classes"]["1"]["transition_counts"] == {"3:2": 1}


def test_fit_and_score_do_not_mutate_inputs_or_learn_from_scoring_labels():
    rows = training()
    original = copy.deepcopy(rows)
    model = transitions.fit_transition_model(rows)
    assert rows == original
    original_model = copy.deepcopy(model)
    held_out = [example("query", "unobserved-label", ["a", "novel", "b"])]
    original_held_out = copy.deepcopy(held_out)
    first = transitions.score_transition_model(model, held_out)
    assert held_out == original_held_out
    for label in [0, 1, None, {"arbitrary": "metadata"}]:
        held_out[0]["label"] = label
        second = transitions.score_transition_model(model, held_out)
        assert second[0]["score"] == first[0]["score"]
        assert second[0]["label"] == label
    held_out[0]["events"][0]["request_outcome"] = "new-outcome"
    assert math.isfinite(
        transitions.score_transition_model(model, held_out)[0]["score"]
    )
    assert model == original_model


def test_json_roundtrip_and_training_order_are_deterministic():
    model = transitions.fit_transition_model(training())
    serialized = json.dumps(model, allow_nan=False)
    assert serialized == json.dumps(
        transitions.fit_transition_model(training()[::-1]), allow_nan=False
    )
    restored = json.loads(serialized)
    queries = [example("roundtrip", None, ["b", "a", "unseen"])]
    assert transitions.score_transition_model(
        restored, queries
    ) == transitions.score_transition_model(model, queries)
