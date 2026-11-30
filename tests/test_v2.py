"""Synthetic fixtures only, not observational research evidence."""

import numpy as np
import pytest


def fixture():
    from test_evaluation import event, split_fixture

    rows, manifest = [], split_fixture()
    for day, name in enumerate(("train", "validation", "test"), 1):
        members = []
        for label in (0, 1):
            sid = f"{name}-{label}"
            members.append(sid)
            rows.extend(
                event(i, tool=f"tool-{label}", sid=sid, day=day) for i in range(20)
            )
            if label:
                rows.append(event(21, tool="submitOrder", sid=sid, day=day))
        if name == "validation":
            members.append("validation-short")
            rows.extend(event(i, sid="validation-short", day=day) for i in range(5))
        manifest["splits"][name]["session_ids"] = members
    return rows, manifest


def test_validation_selection_uses_common_cohort_and_no_test_scores():
    from copy import deepcopy

    from mcp_journeys.v2 import run_validation_experiment

    rows, manifest = fixture()
    report = run_validation_experiment(rows, manifest, reference_cap=2)
    assert report["status"] == "selected"
    assert len(report["candidates"]) == 6
    selected = report["selected"]
    assert (selected["checkpoint"], selected["m"], selected["policy"]) == (
        5,
        3,
        "diverse",
    )
    assert selected["encoder_state"]["include_time"] is True
    assert report["protocol"]["common_validation_session_ids"] == [
        "validation-0",
        "validation-1",
    ]
    assert all(c["common_validation_metrics"]["n"] == 2 for c in report["candidates"])
    assert all("test_predictions" not in c for c in report["candidates"])
    assert report["candidates"][0]["native_validation_metrics"]["n"] == 3
    mutated = deepcopy(rows)
    for row in mutated:
        if row["candidate_session_id"].startswith("test"):
            row["tool_name"] = "never-seen-test-tool"
    assert run_validation_experiment(mutated, manifest, reference_cap=2) == report


def test_frozen_test_reconstructs_training_and_never_retunes_validation():
    import json
    from copy import deepcopy

    from mcp_journeys.v2 import evaluate_frozen_selection, run_validation_experiment

    rows, manifest = fixture()
    frozen = json.loads(json.dumps(run_validation_experiment(rows, manifest)))
    final = evaluate_frozen_selection(rows, manifest, frozen)
    assert final["status"] == "completed_observational_evaluation"
    assert final["selected"]["threshold"] == frozen["selected"]["threshold"]
    assert final["native_test"]["metrics"]["precision"] == 1.0
    assert final["common_test"]["metrics"]["n"] == 2
    assert final["majority_baseline"]["constant_prediction"] == 0
    assert final["majority_baseline"]["native_test"]["recall"] == 0.0
    altered_validation = deepcopy(rows)
    for row in altered_validation:
        if row["candidate_session_id"].startswith("validation"):
            row["tool_name"] = "changed-validation"
    assert evaluate_frozen_selection(altered_validation, manifest, frozen) == final
    altered_train = deepcopy(rows)
    altered_train[0]["tool_name"] = "changed-training"
    with pytest.raises(ValueError, match="training"):
        evaluate_frozen_selection(altered_train, manifest, frozen)
    for field, value in [
        ("encoder_state", {}),
        ("reference_session_ids", {"0": ["test-0"], "1": ["train-1"]}),
    ]:
        tampered = deepcopy(frozen)
        tampered["selected"][field] = value
        with pytest.raises(ValueError):
            evaluate_frozen_selection(rows, manifest, tampered)


def test_common_single_class_fails_closed_and_native_does_not_rescue_selection():
    from mcp_journeys.v2 import evaluate_frozen_selection, run_validation_experiment

    rows, manifest = fixture()
    # Positive validation journey converts after five events, so is absent at 10/20.
    rows = [
        e
        for e in rows
        if not (
            e["candidate_session_id"] == "validation-1"
            and e["tool_name"] != "submitOrder"
            and int(e["event_id"].split("-")[-1]) >= 5
        )
    ]
    result = run_validation_experiment(rows, manifest)
    assert result["status"] == "unavailable"
    assert result["selected"] is None
    assert all(
        c["reason"] == "common_validation_requires_both_classes"
        for c in result["candidates"]
    )
    assert result["protocol"]["common_validation"]["class_counts"] == {"0": 1, "1": 0}
    assert evaluate_frozen_selection(rows, manifest, result)["status"] == "unavailable"


def test_diverse_references_round_robin_patterns_chronological_members():
    from mcp_journeys.v2 import select_references

    def ex(sid, tool, t):
        return {
            "session_id": sid,
            "checkpoint_timestamp": f"2026-01-01T00:00:{t:02d}+00:00",
            "events": [{"tool_name": tool, "request_outcome": "success"}] * 5,
        }

    rows = [
        ex("a", "x", 1),
        ex("b", "x", 2),
        ex("c", "x", 3),
        ex("d", "y", 4),
        ex("e", "z", 5),
    ]
    assert [e["session_id"] for e in select_references(rows[::-1], "diverse", 4)] == [
        "a",
        "d",
        "e",
        "b",
    ]
    assert [e["session_id"] for e in select_references(rows[::-1], "earliest", 2)] == [
        "a",
        "b",
    ]
    with pytest.raises(ValueError):
        select_references(rows, "random", 2)


def test_threshold_strict_cut_precision_recall_ties_and_unavailable():
    from mcp_journeys.v2 import select_threshold

    result = select_threshold([0, 1, 1, 0], [0.0, 1.0, 2.0, 3.0])
    assert result["threshold"] == 0.0
    assert result["metrics"]["precision"] == pytest.approx(2 / 3)
    assert result["metrics"]["recall"] == 1.0
    tied = select_threshold([0, 1], [0.0, 0.0])
    assert tied["threshold"] == np.nextafter(0.0, -np.inf)
    assert select_threshold([], [])["status"] == "unavailable"
    assert select_threshold([1], [1.0])["status"] == "unavailable"
    assert select_threshold([0, 1], [0.0, np.nan])["status"] == "unavailable"
    with pytest.raises(ValueError):
        select_threshold([0, 1], [0.0, 1.0], min_recall=1.1)
