"""Synthetic-only frozen confirmation and historical sensitivity contracts."""

import json
from copy import deepcopy

import pytest
from test_v2 import fixture as base_fixture


def fixture():
    """Historical train/validation, exposed old test, and genuinely fresh test."""
    from mcp_journeys.evaluation import timestamp

    events, manifest = base_fixture()
    dates = {
        "train": ("2026-10-30T00:00:00Z", "2026-11-01T00:00:00Z"),
        "validation": ("2026-11-27T00:00:00Z", "2026-11-28T00:00:00Z"),
        "test": ("2026-11-29T15:00:00Z", "2026-11-30T00:00:00Z"),
    }
    for name, (start, end) in dates.items():
        old = timestamp(manifest["splits"][name]["from"])
        delta = timestamp(start) - old
        for event in events:
            if event["candidate_session_id"] in manifest["splits"][name]["session_ids"]:
                for field in ("start_timestamp", "end_timestamp"):
                    event[field] = (timestamp(event[field]) + delta).isoformat()
        manifest["splits"][name].update({"from": start, "to": end})
    return events, manifest


def test_missing_common_training_class_is_truthfully_unavailable_without_fitting(
    monkeypatch,
):
    import mcp_journeys.confirmation as confirmation

    events, manifest = fixture()
    events = [
        e
        for e in events
        if not (
            e["candidate_session_id"] == "train-1"
            and e["tool_name"] != "submitOrder"
            and int(e["event_id"].split("-")[-1]) >= 5
        )
    ]

    def forbidden(*args, **kwargs):
        pytest.fail("Unavailable cohorts must not fit")

    monkeypatch.setattr(confirmation.EventEncoder, "fit", forbidden)
    frozen = confirmation.freeze_confirmation(events, manifest)
    assert frozen["status"] == "unavailable"
    assert frozen["reason"] == "common_train_requires_both_classes"
    assert frozen["test_evaluated"] is False
    assert frozen["coverage"]["common"]["train"]["class_counts"] == {"0": 1, "1": 0}
    assert json.loads(json.dumps(frozen, allow_nan=False)) == frozen


def test_freeze_matches_controlled_a_and_excludes_held_out_labels(monkeypatch):
    import mcp_journeys.confirmation as confirmation
    from mcp_journeys.controlled import run_controlled_experiments

    events, manifest = fixture()
    controlled = run_controlled_experiments(events, manifest)
    frozen = confirmation.freeze_confirmation(events, manifest)
    assert frozen["status"] == "frozen"
    candidate = frozen["models"]["m5"]
    expected = controlled["configurations"]["L10_m5_diverse"]
    assert (candidate["L"], candidate["m"], candidate["R"], candidate["threshold"]) == (
        10,
        5,
        20,
        0,
    )
    assert candidate["encoder_state"] == controlled["protocol"]["encoder_state"]
    assert candidate["reference_session_ids"] == expected["reference_session_ids"]
    assert frozen["validation"]["m5"]["predictions"] == expected["predictions"] or [
        r["score"] for r in frozen["validation"]["m5"]["predictions"]
    ] == [r["score"] for r in expected["predictions"]]
    assert frozen["models"]["v1"]["provenance"] == "v1_style_refit"
    assert frozen["models"]["v1"]["L"] == frozen["models"]["v1"]["R"] == 5
    assert frozen["models"]["transitions"]["L"] == 10
    assert frozen["validation"]["transitions"]["calibration"] == "in_sample_validation"
    assert frozen["validation"]["transitions"]["metrics"]["recall"] >= 0.5
    changed = deepcopy(events)
    for e in changed:
        if e["candidate_session_id"].startswith("test"):
            e["tool_name"] = "submitOrder"
    real = confirmation.build_examples

    def guarded(rows, *args):
        assert all(not e["candidate_session_id"].startswith("test") for e in rows)
        return real(rows, *args)

    monkeypatch.setattr(confirmation, "build_examples", guarded)
    assert confirmation.freeze_confirmation(changed, manifest) == frozen
    assert json.loads(json.dumps(frozen, allow_nan=False)) == frozen


def test_original_v1_report_is_verified_and_public_fresh_guard_cannot_be_bypassed():
    from mcp_journeys.confirmation import freeze_confirmation

    events, manifest = fixture()
    fitted = freeze_confirmation(events, manifest)["models"]["v1"]
    report = {
        "checkpoint_events": 5,
        "reference_cap_per_class": 100,
        "models": {
            "plus_time": {
                "selected_m": 3,
                "train_vocabulary": fitted["encoder_state"]["vocabulary"],
                "train_gap_scale": fitted["encoder_state"]["gap_scale"],
                "reference_session_ids": fitted["reference_session_ids"],
            }
        },
    }
    frozen = freeze_confirmation(events, manifest, report)
    assert frozen["models"]["v1"]["provenance"] == "original_frozen_v1_verified"
    assert frozen["v1_report_sha256"]
    for field, bad in (
        ("selected_m", 5),
        ("train_vocabulary", {}),
        ("train_gap_scale", 999),
        ("reference_session_ids", {}),
    ):
        changed = deepcopy(report)
        changed["models"]["plus_time"][field] = bad
        with pytest.raises(ValueError, match="V1"):
            freeze_confirmation(events, manifest, changed)
    early = deepcopy(manifest)
    early["splits"]["test"]["from"] = "2026-11-29T14:59:59Z"
    with pytest.raises(ValueError, match="fresh"):
        freeze_confirmation(events, early, report)


def test_evaluate_applies_json_frozen_state_on_same_l10_ids_without_refitting(
    monkeypatch,
):
    from test_evaluation import event

    import mcp_journeys.confirmation as confirmation
    from mcp_journeys.evaluation import timestamp

    events, manifest = fixture()
    for sid, length in (("test-short", 5), ("test-medium", 10)):
        extra = [event(i, sid=sid) for i in range(length)]
        delta = timestamp(manifest["splits"]["test"]["from"]) - timestamp(
            extra[0]["start_timestamp"]
        )
        for e in extra:
            for field in ("start_timestamp", "end_timestamp"):
                e[field] = (timestamp(e[field]) + delta).isoformat()
        events.extend(extra)
        manifest["splits"]["test"]["session_ids"].append(sid)
    frozen = json.loads(json.dumps(confirmation.freeze_confirmation(events, manifest)))
    snapshot = deepcopy(frozen)

    def forbidden(*args, **kwargs):
        pytest.fail("Frozen evaluation must not fit or calibrate")

    monkeypatch.setattr(confirmation.EventEncoder, "fit", forbidden)
    monkeypatch.setattr(confirmation, "select_threshold", forbidden)
    final = confirmation.evaluate_confirmation(frozen, events, manifest)
    assert final["status"] == "completed_observational_evaluation"
    assert final["common_test_session_ids"] == ["test-0", "test-1", "test-medium"]
    for model in final["models"].values():
        assert [r["session_id"] for r in model["predictions"]] == final[
            "common_test_session_ids"
        ]
        assert model["metrics"]["n"] == 3
        assert set(model["metrics"]) >= {
            "precision",
            "recall",
            "average_precision",
            "roc_auc",
            "confusion_counts",
            "prevalence",
        }
    assert (
        len(final["models"]["m5"]["predictions"][0]["class_profiles"]["0"]["neighbors"])
        == 6
    )
    assert final["test_coverage_by_checkpoint"]["5"]["eligible_sessions"] == 4
    assert final["test_coverage_by_checkpoint"]["10"]["eligible_sessions"] == 3
    assert final["majority_baseline"]["constant_prediction"] == 0
    assert final["small_sample"] is True and final["significance_established"] is False
    assert frozen == snapshot
    assert json.loads(json.dumps(final, allow_nan=False)) == final
    changed = deepcopy(events)
    for e in changed:
        if e["candidate_session_id"].startswith("validation"):
            e["tool_name"] = "altered-validation"
    assert confirmation.evaluate_confirmation(frozen, changed, manifest) == final


@pytest.mark.parametrize(
    "corruption",
    ["training", "reference", "array", "encoder", "threshold", "membership"],
)
def test_evaluate_rejects_corruption_before_test_labels(monkeypatch, corruption):
    import mcp_journeys.confirmation as confirmation

    events, manifest = fixture()
    frozen = confirmation.freeze_confirmation(events, manifest)
    if corruption == "training":
        events[0]["tool_name"] = "changed"
    elif corruption == "reference":
        frozen["models"]["m5"]["reference_session_ids"]["0"] = ["test-0"]
    elif corruption == "array":
        frozen["models"]["m5"]["reference_arrays"]["0"][0]["values"][0][0] = 123
    elif corruption == "encoder":
        frozen["models"]["v1"]["encoder_state"]["gap_scale"] = 999
    elif corruption == "threshold":
        frozen["models"]["m5"]["threshold"] = 99
    elif corruption == "membership":
        manifest["splits"]["train"]["session_ids"].remove("train-0")

    def forbidden(*args, **kwargs):
        pytest.fail("Reject corruption before constructing any test labels")

    monkeypatch.setattr(confirmation, "build_examples", forbidden)
    with pytest.raises(ValueError, match="[Ff]rozen|training|reference"):
        confirmation.evaluate_confirmation(frozen, events, manifest)


def temporal_fixture():
    from test_evaluation import event

    from mcp_journeys.evaluation import timestamp

    events, manifest = fixture()
    for hour in (0, 8, 16):
        for label in (0, 1):
            sid = f"historical-{hour}-{label}"
            rows = [event(i, tool=f"tool-{hour}-{label}", sid=sid) for i in range(20)]
            if label:
                rows.append(event(21, tool="submitOrder", sid=sid))
            delta = timestamp(f"2026-10-31T{hour:02}:00:00Z") - timestamp(
                rows[0]["start_timestamp"]
            )
            for e in rows:
                for field in ("start_timestamp", "end_timestamp"):
                    e[field] = (timestamp(e[field]) + delta).isoformat()
            events.extend(rows)
            manifest["splits"]["train"]["session_ids"].append(sid)
    crossing = event(0, sid="crossing")
    crossing["start_timestamp"] = "2026-10-31T07:59:59Z"
    crossing["end_timestamp"] = "2026-10-31T08:00:00Z"
    events.append(crossing)
    manifest["splits"]["train"]["session_ids"].append("crossing")
    return events, manifest


def test_temporal_fixed_folds_purge_whole_crossers_and_fit_current_train_only():
    from mcp_journeys.confirmation import run_temporal_diagnostics

    events, manifest = temporal_fixture()
    before = deepcopy(events)
    report = run_temporal_diagnostics(events, manifest)
    assert report["status"] == "completed_historical_sensitivity"
    assert report["independent_confirmation"] is False
    assert report["historically_seen_training"] is True
    assert len(report["folds"]) == 2
    for index, fold in enumerate(report["folds"]):
        assert fold["frozen"]["status"] == "frozen"
        assert fold["frozen"]["models"]["v1"]["provenance"] == "v1_style_refit"
        assert fold["evaluation"]["status"] == "completed_observational_evaluation"
        assert fold["manifest"]["splits"]["test"]["from"] == (
            "2026-10-31T08:00:00Z" if index == 0 else "2026-10-31T16:00:00Z"
        )
        assert fold["purged_session_ids"] == ["crossing"]
        train = set(fold["manifest"]["splits"]["train"]["session_ids"])
        validation = set(fold["manifest"]["splits"]["validation"]["session_ids"])
        test = set(fold["manifest"]["splits"]["test"]["session_ids"])
        assert not (train & validation or train & test or validation & test)
        for model in ("m5", "v1"):
            state = fold["frozen"]["models"][model]
            assert set(state["encoder_fit_session_ids"]) <= train
            assert all(
                set(sids) <= train for sids in state["reference_session_ids"].values()
            )
            assert not any(
                f"tool-{h}-1" in state["encoder_state"]["vocabulary"]
                for h in ((0, 8, 16) if index == 0 else (8, 16))
            )
    changed = deepcopy(events)
    for e in changed:
        if e["candidate_session_id"].startswith(
            ("test", "validation", "historical-16")
        ):
            e["tool_name"] = "submitOrder"
    second = run_temporal_diagnostics(changed, manifest)
    assert second["folds"][0] == report["folds"][0]
    assert second["folds"][1]["frozen"] == report["folds"][1]["frozen"]
    assert events == before
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_audit_protocol_and_exposed_tests_are_boundary_evidence_only():
    from test_evaluation import event

    from mcp_journeys.confirmation import freeze_confirmation, run_temporal_diagnostics
    from mcp_journeys.evaluation import LABEL_RULE

    events, manifest = temporal_fixture()
    for sid, start in (
        ("exposed-v1", "2026-11-28T12:00:00Z"),
        ("exposed-v2", "2026-11-29T12:00:00Z"),
    ):
        e = event(0, sid=sid, tool="submitOrder")
        e.update(start_timestamp=start, end_timestamp=start)
        events.append(e)
    frozen = freeze_confirmation(events, manifest)
    assert frozen["protocol"]["label_rule_version"] == LABEL_RULE
    assert frozen["protocol"]["min_recall"] == 0.5
    assert (
        frozen["protocol"]["selection"]
        == "fixed_m5_zero; transitions_validation_threshold_only"
    )
    assert frozen["protocol"]["training_bounds"] == {
        k: manifest["splits"]["train"][k] for k in ("from", "to")
    }
    assert frozen["protocol"]["common_validation_session_ids"] == [
        "validation-0",
        "validation-1",
    ]
    assert frozen["protocol"]["independent_confirmation"] is False
    temporal = run_temporal_diagnostics(events, manifest)
    changed = deepcopy(events)
    for e in changed:
        if e["candidate_session_id"].startswith("exposed"):
            e["tool_name"] = "exposed-only"
    assert freeze_confirmation(changed, manifest) == frozen
    assert run_temporal_diagnostics(changed, manifest) == temporal


def test_full_source_bounds_fail_before_filter_or_label_construction(monkeypatch):
    import mcp_journeys.confirmation as confirmation

    events, manifest = fixture()
    for e in events:
        if e["candidate_session_id"] == "test-0":
            e["end_timestamp"] = manifest["splits"]["test"]["to"]
            break

    def forbidden(*args, **kwargs):
        pytest.fail("Structural validation must precede labels")

    monkeypatch.setattr(confirmation, "build_examples", forbidden)
    for action in (
        lambda: confirmation.freeze_confirmation(events, manifest),
        lambda: confirmation.run_temporal_diagnostics(events, manifest),
    ):
        with pytest.raises(ValueError, match="outside"):
            action()


def test_unavailable_temporal_fold_reports_actual_counts_instead_of_zero_metrics():
    from mcp_journeys.confirmation import run_temporal_diagnostics

    events, manifest = fixture()
    report = run_temporal_diagnostics(events, manifest)
    assert len(report["folds"]) == 2
    assert report["available_folds"] == 0
    for fold in report["folds"]:
        assert fold["status"] == "unavailable"
        assert fold["frozen"]["reason"] == "common_validation_requires_both_classes"
        assert fold["frozen"]["coverage"]["common"]["train"]["class_counts"] == {
            "0": 1,
            "1": 1,
        }
        assert fold["coverage"]["test"]["class_counts"] == {"0": 0, "1": 0}
        assert fold["coverage"]["test"]["eligible_sessions"] == 0
        assert "precision" not in fold["evaluation"]
