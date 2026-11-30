"""Synthetic contract tests; these are not observational research evidence."""

import json
from copy import deepcopy

import pytest


def fixture():
    from test_v2 import fixture as existing_fixture

    return existing_fixture()


def test_empty_training_freezes_explicit_unavailable_with_canonical_hash():
    from mcp_journeys.semantic_experiment import (
        canonical_digest,
        freeze_semantic_experiment,
    )

    events, manifest = fixture()
    train_ids = manifest["splits"]["train"]["session_ids"]
    manifest["splits"]["train"]["session_ids"] = []
    events = [e for e in events if e["candidate_session_id"] not in train_ids]
    frozen = freeze_semantic_experiment(events, manifest)
    assert frozen["status"] == "unavailable"
    assert frozen["reason"] == "training_requires_both_classes"
    assert frozen["test_evaluated"] is False
    assert frozen["models"] == {}
    assert frozen["coverage"]["train"]["class_counts"] == {"0": 0, "1": 0}
    assert frozen["state_sha256"] == canonical_digest(
        {k: v for k, v in frozen.items() if k != "state_sha256"}
    )
    assert json.loads(json.dumps(frozen, allow_nan=False)) == frozen


def test_freeze_serializes_identical_train_refs_and_validation_only_selection():
    from mcp_journeys.semantic_experiment import freeze_semantic_experiment

    events, manifest = fixture()
    frozen = freeze_semantic_experiment(events, manifest, {"reference_cap": 1})
    assert frozen["status"] == "frozen"
    assert frozen["selected_variant"] == "raw"
    assert frozen["test_evaluated"] is False
    assert frozen["schema_version"] == 1
    assert set(frozen["models"]) == {"raw", "semantic", "semantic_behavior"}
    for model in frozen["models"].values():
        assert model["reference_session_ids"] == {"0": ["train-0"], "1": ["train-1"]}
        assert model["fit_session_ids"] == frozen["training_prefix_session_ids"]
        assert [e["session_id"] for e in model["validation_predictions"]] == frozen[
            "validation_session_ids"
        ]
        assert model["threshold"] == 0
        assert model["validation_metrics"]["status"] == "available"
    mutated = deepcopy(events)
    for e in mutated:
        if e["candidate_session_id"].startswith("test"):
            e["tool_name"] = "unseen-heldout-tool"
    assert freeze_semantic_experiment(mutated, manifest, {"reference_cap": 1}) == frozen
    assert json.loads(json.dumps(frozen, allow_nan=False)) == frozen


@pytest.mark.parametrize("unavailable", [False, True])
def test_frozen_selection_criterion_is_explicit_and_fresh(unavailable):
    from mcp_journeys.semantic_experiment import freeze_semantic_experiment

    events, manifest = fixture()
    if unavailable:
        removed = manifest["splits"]["train"]["session_ids"]
        manifest["splits"]["train"]["session_ids"] = []
        events = [e for e in events if e["candidate_session_id"] not in removed]
    frozen = freeze_semantic_experiment(events, manifest)
    expected = {
        "partition": "validation",
        "primary_metric": "average_precision",
        "primary_direction": "maximize",
        "secondary_metric": "balanced_accuracy",
        "secondary_direction": "maximize",
        "tie_break_order": ["raw", "semantic", "semantic_behavior"],
    }
    assert frozen["selection_criterion"] == expected
    assert json.loads(json.dumps(frozen))["selection_criterion"] == expected
    frozen["selection_criterion"]["tie_break_order"].reverse()
    frozen["selection_criterion"]["primary_metric"] = "accuracy"
    assert (
        freeze_semantic_experiment(events, manifest)["selection_criterion"] == expected
    )


@pytest.mark.parametrize("unavailable", [False, True])
@pytest.mark.parametrize(
    "field,value",
    [
        ("partition", "test"),
        ("primary_metric", "balanced_accuracy"),
        ("primary_direction", "minimize"),
        ("secondary_metric", "average_precision"),
        ("secondary_direction", "minimize"),
        ("tie_break_order", ["semantic", "raw", "semantic_behavior"]),
        ("extra", "unsupported"),
        ("missing_field", None),
        ("missing_criterion", None),
        ("invalid_type", []),
    ],
)
def test_resealed_selection_criterion_rejected_before_scoring(
    unavailable, field, value, monkeypatch
):
    import mcp_journeys.semantic_experiment as experiment

    events, manifest = fixture()
    if unavailable:
        removed = manifest["splits"]["train"]["session_ids"]
        manifest["splits"]["train"]["session_ids"] = []
        events = [e for e in events if e["candidate_session_id"] not in removed]
    frozen = experiment.freeze_semantic_experiment(events, manifest)
    if field == "missing_criterion":
        del frozen["selection_criterion"]
    elif field == "missing_field":
        del frozen["selection_criterion"]["secondary_direction"]
    elif field == "invalid_type":
        frozen["selection_criterion"] = value
    else:
        frozen["selection_criterion"][field] = value
    frozen["state_sha256"] = experiment.canonical_digest(
        {k: v for k, v in frozen.items() if k != "state_sha256"}
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("must validate selection criterion before test scoring")

    monkeypatch.setattr(experiment, "_score", forbidden)
    with pytest.raises(ValueError, match="selection criterion"):
        experiment.evaluate_semantic_selection(frozen, events, manifest)


def test_restore_scores_without_fit_and_matches_old_raw(monkeypatch):
    from mcp_journeys.evaluation import run_experiment
    from mcp_journeys.semantic_experiment import (
        evaluate_semantic_selection,
        freeze_semantic_experiment,
    )
    from mcp_journeys.semantic_features import SemanticEventEncoder

    events, manifest = fixture()
    frozen = freeze_semantic_experiment(events, manifest)
    old = run_experiment(events, manifest, m_grid=(3,))["models"]["plus_time"]

    def forbidden(*args, **kwargs):
        raise AssertionError("evaluation must never fit")

    from mcp_journeys.features import EventEncoder

    monkeypatch.setattr(SemanticEventEncoder, "fit", forbidden)
    monkeypatch.setattr(EventEncoder, "fit", forbidden)
    report = evaluate_semantic_selection(frozen, events, manifest)
    assert report["status"] == "completed_observational_evaluation"
    assert report["selected_variant"] == frozen["selected_variant"]
    assert report["models"]["raw"]["predictions"] == old["test_predictions"]
    for key, value in old["test_metrics"].items():
        assert report["models"]["raw"]["metrics"][key] == value
    for model in report["models"].values():
        assert [e["session_id"] for e in model["predictions"]] == report["coverage"][
            "session_ids"
        ]
    changed = deepcopy(events)
    for e in changed:
        if e["candidate_session_id"].startswith(("test", "validation")):
            e["tool_name"] = "heldout-mutation"
    changed_report = evaluate_semantic_selection(frozen, changed, manifest)
    assert changed_report["selected_variant"] == frozen["selected_variant"]
    assert frozen["test_evaluated"] is False


@pytest.mark.parametrize("part", ["train", "validation", "test"])
@pytest.mark.parametrize("keep_label", [None, 0, 1])
def test_empty_or_single_class_partitions_fail_closed(part, keep_label):
    from mcp_journeys.semantic_experiment import (
        evaluate_semantic_selection,
        freeze_semantic_experiment,
    )

    events, manifest = fixture()
    frozen = freeze_semantic_experiment(events, manifest) if part == "test" else None
    keep = [] if keep_label is None else [f"{part}-{keep_label}"]
    removed = set(manifest["splits"][part]["session_ids"]) - set(keep)
    manifest["splits"][part]["session_ids"] = keep
    events = [e for e in events if e["candidate_session_id"] not in removed]
    if part != "test":
        frozen = freeze_semantic_experiment(events, manifest)
        assert frozen["status"] == "unavailable"
        assert (
            frozen["reason"]
            == f"{'training' if part == 'train' else part}_requires_both_classes"
        )
        report = evaluate_semantic_selection(frozen, events, manifest)
        assert report["test_evaluated"] is False
    else:
        report = evaluate_semantic_selection(frozen, events, manifest)
        assert report["status"] == "unavailable"
        assert report["coverage"]["eligible_sessions"] == len(keep)
        for model in report["models"].values():
            assert model["metrics"]["status"] == "unavailable"
            assert sum(model["metrics"]["confusion_counts"].values()) == len(keep)
            assert model["metrics"]["n"] == len(keep)


def test_training_and_frozen_tampering_rejected_even_with_resealed_reference_metadata():
    from mcp_journeys.semantic_experiment import (
        canonical_digest,
        evaluate_semantic_selection,
        freeze_semantic_experiment,
    )

    events, manifest = fixture()
    frozen = freeze_semantic_experiment(events, manifest)
    changed = deepcopy(events)
    changed[0]["tool_name"] = "mutated-training"
    with pytest.raises(ValueError, match="training"):
        evaluate_semantic_selection(frozen, changed, manifest)
    for reseal in (False, True):
        for field in (
            "reference_session_ids",
            "references",
            "fit_session_ids",
            "fit_prefix_digest",
            "threshold",
            "representation",
            "validation_metrics",
        ):
            changed = deepcopy(frozen)
            model = changed["models"]["raw"]
            if field == "reference_session_ids":
                model[field]["0"] = ["test-0"]
            elif field == "references":
                model[field]["0"][0]["array"][0][0] += 7
            elif field == "fit_session_ids":
                model[field] = ["test-0"]
            elif field == "fit_prefix_digest":
                model[field] = "0" * 64
            elif field == "threshold":
                model[field] = 1
            elif field == "representation":
                model[field] = "semantic"
            else:
                model[field]["average_precision"] = 0.25
            if reseal:
                changed["state_sha256"] = canonical_digest(
                    {k: v for k, v in changed.items() if k != "state_sha256"}
                )
            with pytest.raises(ValueError):
                evaluate_semantic_selection(changed, events, manifest)
    changed = deepcopy(frozen)
    changed["models"]["raw"]["encoder_state"]["include_time"] = False
    with pytest.raises(ValueError, match="integrity"):
        evaluate_semantic_selection(changed, events, manifest)
    for target in ("training_session_ids", "raw_gap_scale"):
        changed = deepcopy(frozen)
        if target == "training_session_ids":
            changed[target] = ["test-0"]
        else:
            changed["models"]["raw"]["encoder_state"][target] *= 2
        changed["state_sha256"] = canonical_digest(
            {k: v for k, v in changed.items() if k != "state_sha256"}
        )
        with pytest.raises(ValueError):
            evaluate_semantic_selection(changed, events, manifest)


def test_audits_all_frozen_models_before_any_test_scoring(monkeypatch):
    import mcp_journeys.semantic_experiment as experiment

    events, manifest = fixture()
    frozen = experiment.freeze_semantic_experiment(events, manifest)
    frozen["models"]["semantic"]["fit_session_ids"] = ["test-0"]
    frozen["state_sha256"] = experiment.canonical_digest(
        {k: v for k, v in frozen.items() if k != "state_sha256"}
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("must audit every model before scoring any test")

    monkeypatch.setattr(experiment, "class_profile", forbidden)
    with pytest.raises(ValueError, match="metadata"):
        experiment.evaluate_semantic_selection(frozen, events, manifest)


@pytest.mark.parametrize(
    "metrics,expected",
    [
        ({"raw": (0.5, 1.0), "semantic": (0.6, 0.5)}, "semantic"),
        ({"raw": (0.5, 0.5), "semantic": (0.5, 0.6)}, "semantic"),
        (
            {
                "semantic_behavior": (0.5, 0.5),
                "semantic": (0.5, 0.5),
                "raw": (0.5, 0.5),
            },
            "raw",
        ),
        ({"semantic_behavior": (0.5, 0.5), "semantic": (0.5, 0.5)}, "semantic"),
    ],
)
def test_selection_orders_validation_ap_then_balanced_accuracy_then_simplicity(
    metrics, expected
):
    from mcp_journeys.semantic_experiment import _winner

    models = {
        name: {"validation_metrics": {"average_precision": ap, "balanced_accuracy": ba}}
        for name, (ap, ba) in metrics.items()
    }
    assert _winner(models) == expected


def test_references_are_shared_earliest_chronological_not_input_order():
    from mcp_journeys.semantic_experiment import freeze_semantic_experiment

    events, manifest = fixture()
    additional = []
    for e in events:
        if e["candidate_session_id"].startswith("train"):
            copy = {
                **e,
                "candidate_session_id": e["candidate_session_id"] + "-z",
                "event_id": e["event_id"] + "-z",
            }
            additional.append(copy)
    events = additional[::-1] + events[::-1]
    manifest["splits"]["train"]["session_ids"] += ["train-0-z", "train-1-z"]
    frozen = freeze_semantic_experiment(events, manifest, {"reference_cap": 1})
    for model in frozen["models"].values():
        assert model["reference_session_ids"] == {"0": ["train-0"], "1": ["train-1"]}
        assert model["fit_session_ids"] == [
            "train-0",
            "train-0-z",
            "train-1",
            "train-1-z",
        ]


def test_skipped_test_class_counts_are_preserved():
    from test_evaluation import event

    from mcp_journeys.semantic_experiment import (
        evaluate_semantic_selection,
        freeze_semantic_experiment,
    )

    events, manifest = fixture()
    frozen = freeze_semantic_experiment(events, manifest)
    manifest["splits"]["test"]["session_ids"] += ["test-short-0", "test-short-1"]
    for label in (0, 1):
        sid = f"test-short-{label}"
        events.extend(event(i, sid=sid, day=3) for i in range(2))
        if label:
            events.append(event(3, tool="submitOrder", sid=sid, day=3))
    report = evaluate_semantic_selection(frozen, events, manifest)
    assert report["coverage"]["declared_sessions"] == 4
    assert report["coverage"]["eligible_sessions"] == 2
    assert report["coverage"]["skipped_class_counts"] == {"0": 1, "1": 1}
    assert report["coverage"]["skipped_sessions"] == 2


def test_fit_encoding_digest_is_bound_to_all_training_prefixes():
    from mcp_journeys.semantic_experiment import (
        canonical_digest,
        evaluate_semantic_selection,
        freeze_semantic_experiment,
    )

    events, manifest = fixture()
    frozen = freeze_semantic_experiment(events, manifest)
    changed = deepcopy(frozen)
    changed["models"]["raw"]["fit_encoding_digest"] = "0" * 64
    changed["state_sha256"] = canonical_digest(
        {k: v for k, v in changed.items() if k != "state_sha256"}
    )
    with pytest.raises(ValueError, match="fit encoding"):
        evaluate_semantic_selection(changed, events, manifest)


def test_invalid_fixed_configs_fail_before_encoder_import():
    from mcp_journeys.semantic_experiment import freeze_semantic_experiment

    for config in (
        {"checkpoint": 2},
        {"m": 2},
        {"m": 6},
        {"reference_cap": 0},
        {"reference_cap": 101},
        {"variants": []},
        {"variants": ["other"]},
        {"variants": ["raw", "raw"]},
        {"threshold": 1},
        {"checkpoint": True},
    ):
        with pytest.raises(ValueError):
            freeze_semantic_experiment([], {}, config)
