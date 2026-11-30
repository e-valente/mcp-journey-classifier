"""Synthetic-only temporal ownership and descriptive aggregation contracts."""

from copy import deepcopy

import pytest

from mcp_journeys.evaluation import LABEL_RULE


def instant(hour):
    return f"2026-10-30T{hour:02d}:00:00+00:00"


def event(eid, sid, start, end=None):
    return {
        "event_id": eid,
        "candidate_session_id": sid,
        "start_timestamp": instant(start),
        "end_timestamp": instant(start if end is None else end),
        "tool_name": "browse",
        "request_outcome": "success",
        "metadata": {"copy": [1]},
    }


def manifest(members=None):
    members = members or [["a"], ["b"], ["c"]]
    return {
        "schema_version": 1,
        "label_rule_version": LABEL_RULE,
        "split_strategy": "chronological_candidate_session_disjoint",
        "splits": {
            role: {"from": instant(i * 4), "to": instant(i * 4 + 4), "session_ids": ids}
            for i, (role, ids) in enumerate(
                zip(("train", "validation", "test"), members)
            )
        },
    }


def source():
    return {
        "events": [event("1", "a", 1), event("2", "b", 5), event("3", "c", 9)],
        "manifest": manifest(),
    }


def test_merge_copies_deduplicates_and_inventories_without_labels():
    from mcp_journeys.temporal_blocks import merge_sources

    first, second = source(), source()
    first["events"].extend([event("4", "boundary", 3, 5), event("5", None, 2)])
    original = deepcopy([first, second])
    rows, universe, inventory = merge_sources([first, second])
    assert [r["event_id"] for r in rows] == ["1", "2", "3", "4", "5"]
    assert universe == ["a", "b", "c"]
    assert inventory == {
        "source_count": 2,
        "source_event_counts": [5, 3],
        "unique_events": 5,
        "duplicate_occurrences": 3,
        "universe_candidates": 3,
        "boundary_only_candidate_count": 1,
        "unlinked_events": 1,
    }
    assert [first, second] == original
    rows[0]["metadata"]["copy"].append(2)
    assert [first, second] == original
    assert all("label" not in row for row in rows)


@pytest.mark.parametrize(
    "kind",
    ["conflict", "within", "invalid_manifest", "missing_events", "bad_id", "empty"],
)
def test_merge_rejects_invalid_sources(kind):
    from mcp_journeys.temporal_blocks import merge_sources

    first, second = source(), source()
    sources = [first, second]
    if kind == "conflict":
        second["events"][0]["request_outcome"] = "error"
    elif kind == "within":
        first["events"].append(deepcopy(first["events"][0]))
    elif kind == "invalid_manifest":
        first["manifest"]["splits"]["train"]["session_ids"] = ["missing"]
    elif kind == "missing_events":
        del first["events"]
    elif kind == "bad_id":
        first["events"][0]["event_id"] = None
    else:
        sources = []
    with pytest.raises(ValueError):
        merge_sources(sources)


def blocks():
    return [
        {"name": name, "from": instant(start), "to": instant(end)}
        for name, start, end in (
            ("warmup", 0, 4),
            ("validation", 6, 10),
            ("test-one", 10, 14),
            ("test-two", 16, 20),
        )
    ]


def temporal_fixture():
    rows = [
        event("a1", "a", 0, 1),
        event("b1", "b", 6, 7),
        event("c1", "c", 10, 11),
        event("d1", "d", 16, 17),
        event("cross1", "cross", 2),
        event("cross2", "cross", 7),
        event("cut", "cut", 2, 4),
        event("gap", "gap", 4, 5),
        event("late", "late", 21),
        event("boundary", "undeclared", 3, 7),
        event("unlinked", None, 22),
    ]
    return rows, ["a", "b", "c", "d", "cross", "cut", "gap", "late"]


def test_plan_owns_full_bounds_purges_cut_and_crossing_and_keeps_gaps_outside():
    from mcp_journeys.temporal_blocks import build_temporal_plan

    rows, universe = temporal_fixture()
    original = deepcopy((rows, universe, blocks()))
    plan = build_temporal_plan(rows, universe, blocks())
    assert plan["schema_version"] == 1
    assert plan["universe_session_ids"] == sorted(universe)
    assert [b["session_ids"] for b in plan["blocks"]] == [["a"], ["b"], ["c"], ["d"]]
    assert plan["purged_session_ids"] == ["cross", "cut"]
    assert plan["outside_session_ids"] == ["gap", "late"]
    assert plan["warmup_session_ids"] == ["a"]
    assert plan["initial_validation_session_ids"] == ["b"]
    assert plan["unique_test_session_ids"] == ["c", "d"]
    assert (rows, universe, blocks()) == original


def test_plan_expands_train_and_revalidates_every_fold_against_full_master(monkeypatch):
    import mcp_journeys.temporal_blocks as module
    from mcp_journeys.evaluation import validate_split_manifest

    rows, universe = temporal_fixture()
    checked = []

    def validate(man, full):
        assert full is rows
        assert len(full) == 11
        checked.append(deepcopy(man))
        return validate_split_manifest(man, full)

    monkeypatch.setattr(module, "validate_split_manifest", validate)
    plan = module.build_temporal_plan(rows, universe, blocks())
    assert len(plan["folds"]) == 2
    for i, fold in enumerate(plan["folds"]):
        assert fold["fold_id"] == f"fold-{i + 1:02d}"
        assert fold["test_block_name"] == blocks()[i + 2]["name"]
        man = fold["manifest"]
        assert set(man) == {
            "schema_version",
            "label_rule_version",
            "split_strategy",
            "splits",
        }
        assert man["label_rule_version"] == LABEL_RULE
        assert man["splits"]["train"] == {
            "from": instant(0),
            "to": instant(4 if i == 0 else 10),
            "session_ids": ["a"] if i == 0 else ["a", "b"],
        }
        assert man["splits"]["validation"]["session_ids"] == [["b"], ["c"]][i]
        assert man["splits"]["test"]["session_ids"] == [["c"], ["d"]][i]
    assert checked == [fold["manifest"] for fold in plan["folds"]]


def test_plan_is_invariant_to_labels_outcomes_and_future_target_mutation():
    from mcp_journeys.temporal_blocks import build_temporal_plan

    rows, universe = temporal_fixture()
    plan = build_temporal_plan(rows, universe, blocks())
    altered = deepcopy(rows)
    for row in altered:
        row.update(label=1, request_outcome="error", tool_name="submitOrder")
    assert build_temporal_plan(altered, universe, blocks()) == plan
    # Full-session bounds, not an early eligible prefix, decide ownership.
    assert "cross" in plan["purged_session_ids"]
    # Payloads, input ordering, and time-zone notation do not select ownership.
    altered.reverse()
    assert build_temporal_plan(altered, list(reversed(universe)), blocks()) == plan


@pytest.mark.parametrize(
    "kind",
    [
        "few_blocks",
        "duplicate_block",
        "overlap",
        "reversed",
        "naive",
        "bad_block",
        "missing_universe",
        "duplicate_universe",
        "bad_universe",
        "universe_type",
        "negative_unlinked",
        "duplicate_event",
        "bad_timestamp",
        "bad_events",
        "bad_blocks",
    ],
)
def test_plan_rejects_malformed_inputs(kind):
    from mcp_journeys.temporal_blocks import build_temporal_plan

    rows, universe = temporal_fixture()
    cuts = blocks()
    if kind == "few_blocks":
        cuts = cuts[:2]
    elif kind == "duplicate_block":
        cuts[1]["name"] = cuts[0]["name"]
    elif kind == "overlap":
        cuts[1]["from"] = instant(3)
    elif kind == "reversed":
        cuts[0]["to"] = cuts[0]["from"]
    elif kind == "naive":
        cuts[0]["from"] = "2026-10-30T00:00:00"
    elif kind == "bad_block":
        cuts[0] = None
    elif kind == "missing_universe":
        universe.append("missing")
    elif kind == "duplicate_universe":
        universe.append("a")
    elif kind == "bad_universe":
        universe.append("")
    elif kind == "universe_type":
        universe = "abc"
    elif kind == "negative_unlinked":
        rows[-1]["end_timestamp"] = instant(21)
    elif kind == "duplicate_event":
        rows.append(deepcopy(rows[0]))
    elif kind == "bad_timestamp":
        rows[0]["start_timestamp"] = None
    elif kind == "bad_events":
        rows = {}
    else:
        cuts = {}
    with pytest.raises(ValueError):
        build_temporal_plan(rows, universe, cuts)


def fold_result(fid, ids, labels, scores, train=None):
    from mcp_journeys.v2 import _metrics

    predictions = [
        {
            "session_id": sid,
            "label": label,
            "prediction": int(score > 0),
            "score": score,
        }
        for sid, label, score in zip(ids, labels, scores)
    ]
    return {
        "fold_id": fid,
        "manifest": manifest([train or ["a"], ["b"], ids]),
        "evaluation": {
            "status": "completed_observational_evaluation",
            "test_evaluated": True,
            "predictions": predictions,
            "metrics": _metrics(predictions),
        },
    }


def test_summary_micro_decisions_unweighted_macro_rank_and_never_pooled_logits():
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    first = fold_result("fold-01", ["c", "d"], [0, 1], [-10.0, 10.0])
    second = fold_result(
        "fold-02", ["e", "f", "g", "h"], [0, 0, 1, 1], [2.0, -1.0, -2.0, 1.0]
    )
    original = deepcopy([first, second])
    result = summarize_fold_evaluations([first, second])
    assert (
        result["n_folds"]
        == result["scored_folds"]
        == result["ranking_available_folds"]
        == 2
    )
    assert result["unavailable_fold_reasons"] == []
    decisions = result["decision_metrics"]
    assert decisions == {
        "status": "available",
        "n": 6,
        "class_counts": {"0": 3, "1": 3},
        "confusion_counts": {"tn": 2, "fp": 1, "fn": 1, "tp": 2},
        "precision": 2 / 3,
        "recall": 2 / 3,
        "f1": 2 / 3,
        "balanced_accuracy": 2 / 3,
    }
    assert result["macro_ranking"]["fold_count"] == 2
    for metric in ("roc_auc", "average_precision"):
        expected = (
            first["evaluation"]["metrics"][metric]
            + second["evaluation"]["metrics"][metric]
        ) / 2
        assert result["macro_ranking"][metric] == pytest.approx(expected)
    assert "unweighted" in result["macro_ranking"]["interpretation"].lower()
    assert "dependent" in result["macro_ranking"]["interpretation"].lower()
    assert result["pooled_ranking_metrics"]["status"] == "not_computed"
    assert "refitted" in result["pooled_ranking_metrics"]["reason"]
    assert original == [first, second]


def test_summary_keeps_single_class_decisions_and_unavailable_fit_without_filling():
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    single = fold_result("fold-01", ["c", "d"], [0, 0], [0.0, 2.0])
    single["evaluation"].update(
        status="unavailable", reason="test_requires_both_classes"
    )
    missing = fold_result("fold-02", ["e"], [], [])
    missing["evaluation"].update(
        status="unavailable",
        reason="training_requires_two_sessions_per_class",
        test_evaluated=False,
        predictions=[],
        metrics=None,
    )
    result = summarize_fold_evaluations([single, missing])
    assert result["n_folds"] == 2
    assert result["scored_folds"] == 1
    assert result["ranking_available_folds"] == 0
    assert result["unavailable_fold_reasons"] == [
        {"fold_id": "fold-01", "reason": "test_requires_both_classes"},
        {"fold_id": "fold-02", "reason": "training_requires_two_sessions_per_class"},
    ]
    assert result["decision_metrics"] == {
        "status": "available",
        "n": 2,
        "class_counts": {"0": 2, "1": 0},
        "confusion_counts": {"tn": 1, "fp": 1, "fn": 0, "tp": 0},
        "precision": 0.0,
        "recall": None,
        "f1": None,
        "balanced_accuracy": None,
    }
    assert result["macro_ranking"]["roc_auc"] is None
    assert result["macro_ranking"]["average_precision"] is None
    assert result["macro_ranking"]["fold_count"] == 0


@pytest.mark.parametrize(
    "labels, scores, recall, f1",
    [([1, 1], [-1.0, 0.0], 0.0, 0.0), ([1], [2.0], 1.0, 1.0)],
)
def test_single_positive_class_decisions(labels, scores, recall, f1):
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    fold = fold_result("one", [f"id-{i}" for i in range(len(labels))], labels, scores)
    fold["evaluation"].update(status="unavailable", reason="test_requires_both_classes")
    decision = summarize_fold_evaluations([fold])["decision_metrics"]
    assert decision["recall"] == recall
    assert decision["f1"] == f1
    assert decision["balanced_accuracy"] is None


def test_summary_empty_has_no_fabricated_predictions_or_rank_metrics():
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    summary = summarize_fold_evaluations([])
    assert (
        summary["n_folds"]
        == summary["scored_folds"]
        == summary["ranking_available_folds"]
        == 0
    )
    assert summary["decision_metrics"]["status"] == "unavailable"
    assert summary["decision_metrics"]["n"] == 0
    assert summary["macro_ranking"]["fold_count"] == 0
    assert summary["macro_ranking"]["roc_auc"] is None


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate_fold",
        "duplicate_test",
        "duplicate_prediction",
        "outside_test",
        "train_test_overlap",
        "train_validation_overlap",
        "bool_label",
        "float_label",
        "nonbinary_label",
        "bool_prediction",
        "float_prediction",
        "wrong_threshold",
        "tie_positive",
        "nan",
        "infinite",
        "bool_score",
        "string_score",
        "false_with_predictions",
        "nonbool_evaluated",
        "bad_predictions",
        "missing_evaluation",
        "bad_fold_id",
        "bad_manifest",
        "bad_manifest_time",
        "forged_auc",
        "forged_count",
        "missing_metric",
        "missing_prediction_key",
        "bad_container",
    ],
)
def test_summary_rejects_malformed_or_inconsistent_evidence(kind):
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    first = fold_result("fold-01", ["c", "d"], [0, 1], [-1.0, 1.0])
    second = fold_result("fold-02", ["e", "f"], [0, 1], [-1.0, 1.0])
    results = [first, second]
    evaluation = first["evaluation"]
    pred = evaluation["predictions"][0]
    if kind == "duplicate_fold":
        second["fold_id"] = first["fold_id"]
    elif kind == "duplicate_test":
        second["manifest"]["splits"]["test"]["session_ids"].append("c")
    elif kind == "duplicate_prediction":
        evaluation["predictions"].append(deepcopy(pred))
    elif kind == "outside_test":
        pred["session_id"] = "outside"
    elif kind == "train_test_overlap":
        first["manifest"]["splits"]["train"]["session_ids"].append("c")
    elif kind == "train_validation_overlap":
        first["manifest"]["splits"]["train"]["session_ids"].append("b")
    elif kind in {"bool_label", "float_label", "nonbinary_label"}:
        pred["label"] = {"bool_label": False, "float_label": 0.0, "nonbinary_label": 2}[
            kind
        ]
    elif kind in {"bool_prediction", "float_prediction", "wrong_threshold"}:
        pred["prediction"] = {
            "bool_prediction": False,
            "float_prediction": 0.0,
            "wrong_threshold": 1,
        }[kind]
    elif kind == "tie_positive":
        pred.update(score=0.0, prediction=1)
    elif kind in {"nan", "infinite", "bool_score", "string_score"}:
        pred["score"] = {
            "nan": float("nan"),
            "infinite": float("inf"),
            "bool_score": False,
            "string_score": "-1",
        }[kind]
    elif kind == "false_with_predictions":
        evaluation["test_evaluated"] = False
    elif kind == "nonbool_evaluated":
        evaluation["test_evaluated"] = 1
    elif kind == "bad_predictions":
        evaluation["predictions"] = {}
    elif kind == "missing_evaluation":
        del first["evaluation"]
    elif kind == "bad_fold_id":
        first["fold_id"] = ""
    elif kind == "bad_manifest":
        first["manifest"]["schema_version"] = 2
    elif kind == "bad_manifest_time":
        first["manifest"]["splits"]["validation"]["from"] = instant(2)
    elif kind == "forged_auc":
        evaluation["metrics"]["roc_auc"] = 0.25
    elif kind == "forged_count":
        evaluation["metrics"]["n"] = 9
    elif kind == "missing_metric":
        evaluation["metrics"] = None
    elif kind == "missing_prediction_key":
        del pred["score"]
    else:
        results = {}
    with pytest.raises(ValueError):
        summarize_fold_evaluations(results)


def test_summary_allows_previous_test_in_future_train_and_disjoint_scored_subset():
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    first = fold_result("fold-01", ["c", "d", "skipped"], [0, 1], [-1.0, 1.0])
    second = fold_result(
        "fold-02", ["e", "f"], [0, 1], [-1.0, 1.0], train=["a", "c", "d"]
    )
    result = summarize_fold_evaluations([first, second])
    assert result["decision_metrics"]["n"] == 4
    assert result["ranking_available_folds"] == 2


def test_merge_union_includes_every_declared_role_and_master_extends_session_bounds():
    from mcp_journeys.temporal_blocks import build_temporal_plan, merge_sources

    first = source()
    second = {
        "events": [
            event("4", "z", 2),
            event("5", "y", 6),
            event("6", "x", 10),
            event("7", "a", 9),
        ],
        "manifest": manifest([["z"], ["y"], ["x"]]),
    }
    rows, universe, inventory = merge_sources([first, second])
    assert universe == ["a", "b", "c", "x", "y", "z"]
    assert inventory["boundary_only_candidate_count"] == 0
    cuts = [
        {"name": role, "from": part["from"], "to": part["to"]}
        for role, part in manifest()["splits"].items()
    ]
    plan = build_temporal_plan(rows, universe, cuts)
    assert plan["purged_session_ids"] == ["a"]
    assert plan["blocks"][0]["session_ids"] == ["z"]


def test_summary_macro_denominator_excludes_unavailable_folds_and_empty_scored_test():
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    available = fold_result("one", ["c", "d"], [0, 1], [-1.0, 1.0])
    single = fold_result("two", ["e"], [0], [1.0])
    empty = fold_result("three", ["f"], [], [])
    for fold in (single, empty):
        fold["evaluation"].update(
            status="unavailable", reason="test_requires_both_classes"
        )
    result = summarize_fold_evaluations([available, single, empty])
    assert result["scored_folds"] == 2
    assert (
        result["ranking_available_folds"] == result["macro_ranking"]["fold_count"] == 1
    )
    assert (
        result["macro_ranking"]["roc_auc"]
        == result["macro_ranking"]["average_precision"]
        == 1.0
    )
    assert result["decision_metrics"]["n"] == 3
    assert len(result["unavailable_fold_reasons"]) == 2


@pytest.mark.parametrize(
    "kind",
    [
        "status_container",
        "huge_saved_metric",
        "missing_manifest_part",
        "missing_time",
        "predictions_entry",
    ],
)
def test_summary_malformed_shapes_always_raise_value_error(kind):
    from mcp_journeys.temporal_blocks import summarize_fold_evaluations

    fold = fold_result("one", ["c", "d"], [0, 1], [-1.0, 1.0])
    if kind == "status_container":
        fold["evaluation"]["status"] = []
    elif kind == "huge_saved_metric":
        fold["evaluation"]["metrics"]["roc_auc"] = 10**1000
    elif kind == "missing_manifest_part":
        del fold["manifest"]["splits"]["train"]
    elif kind == "missing_time":
        del fold["manifest"]["splits"]["train"]["from"]
    else:
        fold["evaluation"]["predictions"][0] = None
    with pytest.raises(ValueError):
        summarize_fold_evaluations([fold])
