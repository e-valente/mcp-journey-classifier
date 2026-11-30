"""Controlled diagnostics use synthetic fixtures, never research data."""

from copy import deepcopy

import pytest
from test_v2 import fixture


def test_shared_cohorts_encoder_and_full_references_for_five_unique_scores(monkeypatch):
    import json

    import mcp_journeys.controlled as controlled

    events, manifest = fixture()
    # Native-only training prefix must not fit the vocabulary.
    from test_evaluation import event

    events.extend(
        event(i, tool="short-only", sid="train-short", day=1) for i in range(5)
    )
    manifest["splits"]["train"]["session_ids"].append("train-short")
    calls, fits = [], []
    real_profile, real_fit = controlled.class_profile, controlled.EventEncoder.fit

    def profile(query, references, m):
        calls.append((query.shape[1], m, [(sid, a.shape[1]) for sid, a in references]))
        return real_profile(query, references, m)

    def fit(self, rows):
        fits.append([(r["session_id"], len(r["events"])) for r in rows])
        return real_fit(self, rows)

    monkeypatch.setattr(controlled, "class_profile", profile)
    monkeypatch.setattr(controlled.EventEncoder, "fit", fit)
    report = controlled.run_controlled_experiments(events, manifest)
    assert report["status"] == "completed_exploratory_validation"
    assert report["cohorts"]["common"]["train"]["session_ids"] == ["train-0", "train-1"]
    assert report["cohorts"]["native"]["5"]["train"]["eligible_sessions"] == 3
    assert len(fits) == 1 and all(n == 20 for _, n in fits[0])
    assert "short-only" not in report["protocol"]["encoder_state"]["vocabulary"]
    assert len(report["configurations"]) == 5
    assert len(calls) == 20  # 5 configurations x 2 validation sessions x 2 classes.
    assert all(n == 20 for _, _, refs in calls for _, n in refs)
    configs = report["configurations"]
    baseline = configs["L10_m3_diverse"]
    for name, config in configs.items():
        assert [p["session_id"] for p in config["predictions"]] == [
            "validation-0",
            "validation-1",
        ]
        assert config["reference_history"] == 20
        assert config["query_windows"] == config["L"] - config["m"] + 1
        assert config["encoder_sha256"] == baseline["encoder_sha256"]
        assert all(
            len(p["class_profiles"]["0"]["neighbors"]) == config["query_windows"]
            for p in config["predictions"]
        )
        if config["policy"] == "diverse":
            assert config["reference_arrays"] == baseline["reference_arrays"]
            assert config["reference_session_ids"] == baseline["reference_session_ids"]
    assert report["experiments"]["A"]["configuration_ids"] == [
        "L10_m3_diverse",
        "L10_m5_diverse",
    ]
    assert report["experiments"]["B"]["configuration_ids"] == [
        "L5_m3_diverse",
        "L10_m3_diverse",
        "L20_m3_diverse",
    ]
    assert report["protocol"]["independent_confirmation"] is False
    assert report["protocol"]["exploratory_validation_only"] is True
    json.dumps(report, allow_nan=False)
    changed = deepcopy(events)
    for row in changed:
        if row["candidate_session_id"].startswith("test"):
            row["tool_name"] = (
                "submitOrder"  # Change test labels as well as vocabulary.
            )
    assert controlled.run_controlled_experiments(changed, manifest) == report


def test_reference_policy_contrast_uses_anchor_patterns_with_cap_twenty():
    from test_evaluation import event

    from mcp_journeys.controlled import run_controlled_experiments

    events, manifest = fixture()
    events = [e for e in events if not e["candidate_session_id"].startswith("train")]
    members = []
    for label in (0, 1):
        for i in range(22):
            sid = f"train-{label}-{i:02d}"
            members.append(sid)
            # First twenty share a pattern; later anchors introduce two others.
            tool = f"tool-{label}-{max(0, i - 19)}"
            events.extend(event(j, tool=tool, sid=sid, day=1) for j in range(20))
            if label:
                events.append(event(21, tool="submitOrder", sid=sid, day=1))
    manifest["splits"]["train"]["session_ids"] = members
    report = run_controlled_experiments(events, manifest)
    contrast = report["experiments"]["C"]
    assert contrast["anchor_pattern_coverage"]["earliest"]["0"] == {
        "retained_patterns": 1,
        "candidate_patterns": 3,
    }
    assert contrast["anchor_pattern_coverage"]["diverse"]["0"] == {
        "retained_patterns": 3,
        "candidate_patterns": 3,
    }
    for label in ("0", "1"):
        assert contrast["overlap"][label]["count"] == 18
        early = report["configurations"]["L10_m3_earliest"]
        diverse = report["configurations"]["L10_m3_diverse"]
        assert (
            early["reference_counts"][label] == diverse["reference_counts"][label] == 20
        )
        assert set(early["reference_session_ids"][label]) != set(
            diverse["reference_session_ids"][label]
        )


@pytest.mark.parametrize("tied", [False, True])
def test_threshold_reuses_saved_scores_without_profile_calls_and_groups_ties(
    monkeypatch, tied
):
    import hashlib
    import json

    import numpy as np

    import mcp_journeys.controlled as controlled

    events, manifest = fixture()
    if tied:
        for row in events:
            if (
                row["candidate_session_id"].startswith("validation")
                and row["tool_name"] != "submitOrder"
            ):
                row["tool_name"] = "unknown-query"
    calls = []
    real = controlled.class_profile

    def profile(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(controlled, "class_profile", profile)
    report = controlled.run_controlled_experiments(events, manifest)
    assert len(calls) == 20
    baseline = report["configurations"]["L10_m3_diverse"]
    experiment = report["experiments"]["D"]
    assert experiment["configuration_id"] == "L10_m3_diverse"
    records = [
        {k: p[k] for k in ("session_id", "label", "score")}
        for p in baseline["predictions"]
    ]
    digest = hashlib.sha256(
        json.dumps(
            records, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    assert experiment["scores_sha256"] == digest
    assert experiment["zero_metrics"] == baseline["metrics"]
    assert experiment["calibration"] == "in_sample_validation"
    assert experiment["tuned_metrics"]["recall"] >= 0.5
    for key in ("roc_auc", "average_precision"):
        assert experiment["zero_metrics"][key] == experiment["tuned_metrics"][key]
    scores = [r["score"] for r in records]
    expected = sorted(set(scores + [float(np.nextafter(min(scores), -np.inf))]))
    assert [r["threshold"] for r in experiment["curve"]] == expected
    for cut in experiment["curve"]:
        assert cut["scores_sha256"] == digest
        assert cut["predicted_positives"] == sum(s > cut["threshold"] for s in scores)
        assert cut["metrics"]["roc_auc"] == experiment["zero_metrics"]["roc_auc"]
        assert (
            cut["metrics"]["average_precision"]
            == experiment["zero_metrics"]["average_precision"]
        )
    feasible = [r for r in experiment["curve"] if r["metrics"]["recall"] >= 0.5]
    winner = max(
        feasible,
        key=lambda r: (
            r["metrics"]["precision"],
            r["metrics"]["recall"],
            r["threshold"],
        ),
    )
    assert experiment["threshold"] == winner["threshold"]
    if tied:
        assert len(experiment["curve"]) == 2
        assert {r["predicted_positives"] for r in experiment["curve"]} == {0, 2}


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("empty", [False, True])
def test_unavailable_common_cohorts_never_fit_or_score(monkeypatch, split, empty):
    import mcp_journeys.controlled as controlled

    events, manifest = fixture()
    shortened = set(
        manifest["splits"][split]["session_ids"] if empty else [f"{split}-1"]
    )
    events = [
        e
        for e in events
        if not (
            e["candidate_session_id"] in shortened
            and e["tool_name"] != "submitOrder"
            and int(e["event_id"].split("-")[-1]) >= 5
        )
    ]

    def forbidden(*args, **kwargs):
        pytest.fail("Unavailable cohorts must not fit or score")

    monkeypatch.setattr(controlled.EventEncoder, "fit", forbidden)
    monkeypatch.setattr(controlled, "class_profile", forbidden)
    report = controlled.run_controlled_experiments(events, manifest)
    assert report["status"] == "unavailable"
    assert report["protocol"]["reason"] == f"common_{split}_requires_both_classes"
    assert report["configurations"] == {}
    assert set(report["experiments"]) == set("ABCD")
    assert report["test_evaluated"] is False


def test_full_source_bounds_checked_before_modeling_and_unknown_sessions_filtered(
    monkeypatch,
):
    from test_evaluation import event

    import mcp_journeys.controlled as controlled

    events, manifest = fixture()
    events.extend(
        event(i, tool="unknown-only", sid="unlisted", day=3) for i in range(20)
    )
    real = controlled.build_examples
    seen = []

    def examples(rows, checkpoint):
        seen.extend(e["candidate_session_id"] for e in rows)
        assert all(not sid.startswith("test") and sid != "unlisted" for sid in seen)
        return real(rows, checkpoint)

    monkeypatch.setattr(controlled, "build_examples", examples)
    report = controlled.run_controlled_experiments(events, manifest)
    assert report["test_evaluated"] is False
    assert report["independent_confirmation"] is False
    assert report["exploratory_validation_only"] is True
    assert "unknown-only" not in report["protocol"]["encoder_state"]["vocabulary"]
    bad = deepcopy(events)
    for row in bad:
        if row["candidate_session_id"] == "test-0":
            row["end_timestamp"] = manifest["splits"]["test"]["to"]
            break
    seen.clear()
    with pytest.raises(ValueError, match="outside"):
        controlled.run_controlled_experiments(bad, manifest)
    assert not seen


def test_empty_common_training_is_unavailable_and_manifest_fails_closed():
    from mcp_journeys.controlled import run_controlled_experiments

    events, manifest = fixture()
    events = [
        e
        for e in events
        if not (
            e["candidate_session_id"].startswith("train")
            and e["tool_name"] != "submitOrder"
            and int(e["event_id"].split("-")[-1]) >= 5
        )
    ]
    report = run_controlled_experiments(events, manifest)
    assert report["status"] == "unavailable"
    assert report["protocol"]["reason"] == "common_train_requires_both_classes"
    assert report["protocol"]["test_evaluated"] is False
    assert report["test_evaluated"] is False
    assert report["independent_confirmation"] is False
    assert report["exploratory_validation_only"] is True
    assert set(report["experiments"]) == {"A", "B", "C", "D"}
    broken = deepcopy(manifest)
    broken["splits"]["validation"]["session_ids"].append("train-0")
    with pytest.raises(ValueError):
        run_controlled_experiments(events, broken)
