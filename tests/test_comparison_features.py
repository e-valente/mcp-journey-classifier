"""Synthetic contracts for the TRAIN-only count baseline."""

import importlib
import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest


def api():
    return importlib.import_module("mcp_journeys.comparison_features")


def example(tools=None, outcomes=None, gaps=None):
    tools = tools or ["z", "a", "z", "a", "__UNK__"]
    outcomes = outcomes or ["success", "error", None, "other", "success"]
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events = []
    for i, tool in enumerate(tools):
        if i:
            now += timedelta(seconds=gaps[i - 1] if gaps else 1)
        events.append(
            {
                "tool_name": tool,
                "request_outcome": outcomes[i],
                "start_timestamp": now.isoformat(),
                "end_timestamp": now.isoformat(),
            }
        )
    return {
        "session_id": "synthetic",
        "label": 0,
        "checkpoint_timestamp": now.isoformat(),
        "events": events,
    }


def test_train_vocabulary_and_hand_computable_counts():
    module = api()
    state = module.fit_count_features([example()], include_time=False)
    assert state == {
        "schema_version": 1,
        "include_time": False,
        "vocabulary": {"__UNK__": 0, "a": 1, "z": 2},
        "feature_names": [
            "tool:__UNK__",
            "tool:a",
            "tool:z",
            "outcome:success",
            "outcome:error",
            "outcome:unknown",
        ],
    }
    heldout = example(["heldout", "z", "__UNK__", "a", "heldout"])
    actual = module.transform_count_features(state, [example(), heldout])
    np.testing.assert_array_equal(actual, [[1, 2, 2, 2, 1, 2], [3, 1, 1, 2, 1, 2]])
    assert actual.dtype == np.float64
    assert np.isfinite(actual).all()
    assert "heldout" not in state["vocabulary"]


def test_time_statistics_exclude_first_zero_and_remain_unscaled():
    module = api()
    row = example(gaps=[1, 3, 7, 15])
    state = module.fit_count_features([row], include_time=True)
    actual = module.transform_count_features(state, [row])
    assert state["feature_names"][-4:] == [
        "time:log_gap_mean",
        "time:log_gap_std",
        "time:log_gap_max",
        "time:log_elapsed",
    ]
    unit = np.log(2)
    np.testing.assert_allclose(
        actual[0, -4:], [2.5 * unit, np.sqrt(1.25) * unit, 4 * unit, np.log(27)]
    )
    # No fitting/scaling of timing statistics: TRAIN gaps do not affect this query.
    other = module.fit_count_features([example(gaps=[100, 200, 300, 400])], True)
    np.testing.assert_array_equal(actual, module.transform_count_features(other, [row]))


@pytest.mark.parametrize("include_time", [False, True])
@pytest.mark.parametrize(
    "mutation",
    [
        "empty",
        "missing_events",
        "not_mapping",
        "not_sequence",
        "bad_event",
        "empty_tool",
        "nan_tool",
        "bad_outcome",
        "naive",
        "nan_timestamp",
        "missing_start",
        "backward",
        "negative_duration",
        "infinite_end",
        "submitOrder",
        "trackOrder",
    ],
)
def test_invalid_predictors_rejected_on_fit_and_transform(mutation, include_time):
    module = api()
    state = module.fit_count_features([example()], include_time)
    bad = example()
    first = bad["events"][0]
    if mutation == "empty":
        bad["events"] = []
    elif mutation == "missing_events":
        del bad["events"]
    elif mutation == "not_mapping":
        bad = None
    elif mutation == "not_sequence":
        bad["events"] = {"fake": first}
    elif mutation == "bad_event":
        bad["events"][0] = None
    elif mutation == "empty_tool":
        first["tool_name"] = ""
    elif mutation == "nan_tool":
        first["tool_name"] = float("nan")
    elif mutation == "bad_outcome":
        first["request_outcome"] = float("inf")
    elif mutation == "naive":
        first["start_timestamp"] = "2026-01-01T00:00:00"
    elif mutation == "nan_timestamp":
        first["start_timestamp"] = float("nan")
    elif mutation == "missing_start":
        del first["start_timestamp"]
    elif mutation == "backward":
        bad["events"][1]["start_timestamp"] = "2025-01-01T00:00:00Z"
    elif mutation == "negative_duration":
        first["end_timestamp"] = "2025-01-01T00:00:00Z"
    elif mutation == "infinite_end":
        first["end_timestamp"] = float("inf")
    else:
        first["tool_name"] = mutation
    with pytest.raises(ValueError):
        module.fit_count_features([bad], include_time)
    with pytest.raises(ValueError):
        module.transform_count_features(state, [bad])


@pytest.mark.parametrize("bad", [[], None, 3, "rows", {}, [None]])
def test_invalid_training_collections_rejected(bad):
    with pytest.raises(ValueError):
        api().fit_count_features(bad, False)


@pytest.mark.parametrize("bad", [None, 0, 1, "false", np.bool_(True)])
def test_include_time_requires_actual_boolean(bad):
    with pytest.raises(ValueError):
        api().fit_count_features([example()], bad)


@pytest.mark.parametrize("bad", [None, 3, "rows", {}])
def test_invalid_transform_collections_rejected(bad):
    module = api()
    state = module.fit_count_features([example()], False)
    with pytest.raises(ValueError):
        module.transform_count_features(state, bad)


@pytest.mark.parametrize("include_time", [False, True])
@pytest.mark.parametrize(
    "mutation",
    [
        "not_mapping",
        "missing",
        "extra",
        "version",
        "bool_version",
        "float_version",
        "bad_flag",
        "bad_vocabulary",
        "empty_vocabulary",
        "missing_unknown",
        "bad_unknown",
        "bool_index",
        "float_index",
        "nan_index",
        "inf_index",
        "noncontiguous",
        "unsorted",
        "empty_tool",
        "nonstring_tool",
        "submitOrder",
        "trackOrder",
        "names_missing",
        "names_reordered",
        "names_type",
    ],
)
def test_tampered_state_rejected_even_for_empty_rows(mutation, include_time):
    module = api()
    state = module.fit_count_features([example()], include_time)
    if mutation == "not_mapping":
        state = None
    elif mutation == "missing":
        del state["schema_version"]
    elif mutation == "extra":
        state["scale"] = float("nan")
    elif mutation in {"version", "bool_version", "float_version"}:
        state["schema_version"] = {
            "version": 2,
            "bool_version": True,
            "float_version": 1.0,
        }[mutation]
    elif mutation == "bad_flag":
        state["include_time"] = 1
    elif mutation == "bad_vocabulary":
        state["vocabulary"] = ["__UNK__", "a", "z"]
    elif mutation == "empty_vocabulary":
        state["vocabulary"] = {}
    elif mutation == "missing_unknown":
        del state["vocabulary"]["__UNK__"]
    elif mutation == "bad_unknown":
        state["vocabulary"]["__UNK__"] = 1
    elif mutation in {"bool_index", "float_index", "nan_index", "inf_index"}:
        state["vocabulary"]["a"] = {
            "bool_index": True,
            "float_index": 1.0,
            "nan_index": float("nan"),
            "inf_index": float("inf"),
        }[mutation]
    elif mutation == "noncontiguous":
        state["vocabulary"]["z"] = 3
    elif mutation == "unsorted":
        state["vocabulary"].update(a=2, z=1)
    elif mutation in {"empty_tool", "nonstring_tool", "submitOrder", "trackOrder"}:
        replacement = {"empty_tool": "", "nonstring_tool": 3}.get(mutation, mutation)
        del state["vocabulary"]["z"]
        state["vocabulary"][replacement] = 2
    elif mutation == "names_missing":
        state["feature_names"].pop()
    elif mutation == "names_reordered":
        state["feature_names"].reverse()
    else:
        state["feature_names"] = tuple(state["feature_names"])
    with pytest.raises(ValueError):
        module.transform_count_features(state, [])


@pytest.mark.parametrize("include_time", [False, True])
def test_json_roundtrip_empty_rows_and_immutable_saved_state(include_time):
    module = api()
    state = module.fit_count_features([example()], include_time)
    saved = json.dumps(state, sort_keys=True, allow_nan=False)
    restored = json.loads(saved)
    expected = module.transform_count_features(state, [example()])
    np.testing.assert_array_equal(
        module.transform_count_features(restored, [example()]), expected
    )
    empty = module.transform_count_features(restored, [])
    assert empty.shape == (0, len(state["feature_names"]))
    assert empty.dtype == np.float64
    module.transform_count_features(restored, [example(["unseen"] * 5)])
    assert json.dumps(restored, sort_keys=True, allow_nan=False) == saved


@pytest.mark.parametrize("include_time", [False, True])
def test_labels_future_fields_and_heldout_mutation_cannot_change_train_state(
    include_time,
):
    module = api()
    train = [example()]
    pristine = deepcopy(train)
    state = module.fit_count_features(train, include_time)
    baseline = deepcopy(state)
    heldout = example(["never_trained"] * 5, gaps=[2, 9, 20, 100])
    module.transform_count_features(state, [heldout])
    heldout["events"][0]["tool_name"] = "another_never_trained"
    heldout["label"] = 1
    heldout["checkpoint_timestamp"] = "irrelevant"
    module.transform_count_features(state, [heldout])
    assert state == baseline
    assert train == pristine
    changed = deepcopy(train)
    changed[0].update(label=1, session_id="different", checkpoint_timestamp="future")
    changed[0]["target_timestamp"] = "2099-01-01T00:00:00Z"
    for event in changed[0]["events"]:
        event.update(target=1, future_outcome="submitOrder", arguments={"secret": 1})
    assert module.fit_count_features(changed, include_time) == baseline
    np.testing.assert_array_equal(
        module.transform_count_features(state, changed),
        module.transform_count_features(state, train),
    )
    train[0]["events"][0]["tool_name"] = "mutated_after_fit"
    assert state == baseline


def test_no_time_is_timestamp_invariant_and_counts_are_permutation_invariant():
    module = api()
    original = example(gaps=[1, 3, 7, 15])
    permuted = deepcopy(original)
    payloads = [(e["tool_name"], e["request_outcome"]) for e in original["events"]]
    new_starts = example(gaps=[0, 2, 10, 20])["events"]
    for event, (tool, outcome), new_start in zip(
        permuted["events"], reversed(payloads), new_starts
    ):
        event.update(tool_name=tool, request_outcome=outcome)
        event["start_timestamp"] = new_start["start_timestamp"]
        event["end_timestamp"] = new_start["end_timestamp"]
    without_time = module.fit_count_features([original], False)
    np.testing.assert_array_equal(
        module.transform_count_features(without_time, [original]),
        module.transform_count_features(without_time, [permuted]),
    )
    with_time = module.fit_count_features([original], True)
    actual = module.transform_count_features(with_time, [original, permuted])
    np.testing.assert_array_equal(actual[0, :-4], actual[1, :-4])
    assert not np.allclose(actual[0, -4:], actual[1, -4:])
    # Reordering only tool/outcome payloads leaves declared time summaries unchanged.
    same_starts = deepcopy(permuted)
    for event, source in zip(same_starts["events"], original["events"]):
        event["start_timestamp"] = source["start_timestamp"]
        event["end_timestamp"] = source["end_timestamp"]
    np.testing.assert_array_equal(
        module.transform_count_features(with_time, [original]),
        module.transform_count_features(with_time, [same_starts]),
    )


@pytest.mark.parametrize("include_time", [False, True])
def test_iterables_multiple_train_rows_and_input_order_preserved(include_time):
    module = api()
    first = example(["z"] * 5)
    second = example(["b", "a", "b", "a", "b"])
    state = module.fit_count_features(iter([first, second]), include_time)
    assert state["vocabulary"] == {"__UNK__": 0, "a": 1, "b": 2, "z": 3}
    assert state == module.fit_count_features([second, first], include_time)
    output = module.transform_count_features(state, iter([second, first]))
    np.testing.assert_array_equal(output[:, :4], [[0, 2, 3, 0], [0, 0, 0, 5]])
    np.testing.assert_array_equal(
        output[1], module.transform_count_features(state, [first])[0]
    )


def test_zero_gaps_and_single_event_are_finite_without_artificial_gap():
    module = api()
    simultaneous = example(gaps=[0, 0, 0, 0])
    singleton = deepcopy(simultaneous)
    singleton["events"] = singleton["events"][:1]
    state = module.fit_count_features([simultaneous], True)
    actual = module.transform_count_features(state, [simultaneous, singleton])
    assert actual.dtype == np.float64
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[:, -4:], np.zeros((2, 4)))
    np.testing.assert_array_equal(actual[1, :6], [0, 0, 1, 1, 0, 0])
