"""Synthetic fixtures for causal checkpoints and evaluation guards."""

from datetime import datetime, timedelta, timezone

import pytest


def event(i, tool="browse", outcome="success", sid="s", day=1, end=None):
    start = datetime(2026, 10, day, tzinfo=timezone.utc) + timedelta(seconds=i * 2)
    return {
        "event_id": f"{sid}-{i}",
        "candidate_session_id": sid,
        "start_timestamp": start.isoformat(),
        "end_timestamp": (
            start + timedelta(seconds=1 if end is None else end)
        ).isoformat(),
        "tool_name": tool,
        "request_outcome": outcome,
    }


def test_fixed_checkpoint_excludes_terminal_overlap_and_postterminal():
    from mcp_journeys.evaluation import build_examples

    rows = [event(i) for i in range(6)] + [
        event(6, "submitOrder"),
        event(7, "trackOrder"),
    ]
    examples, skipped = build_examples(rows)
    assert not skipped
    assert [e["event_id"] for e in examples[0]["events"]] == [
        f"s-{i}" for i in range(5)
    ]
    assert examples[0]["label"] == 1
    assert examples[0]["checkpoint_timestamp"] == rows[4]["end_timestamp"]
    # Only four complete eligible events before purchase: no target-relative fallback.
    short = [event(i) for i in range(4)] + [
        event(4, end=10),
        event(5, "submitOrder"),
        event(6),
    ]
    assert build_examples(short)[0] == []
    assert build_examples(short)[1][0]["reason"] == "insufficient_preterminal_context"
    assert build_examples([event(0, "submitOrder", "error")])[1][0]["label"] == 0


def test_preprocessing_train_only_vocab_unknown_and_fixed_gap_scaling():
    import numpy as np

    from mcp_journeys.features import EventEncoder

    train = [{"events": [event(i, tool="train") for i in range(5)]}]
    encoder = EventEncoder(include_time=True).fit(train)
    before = (dict(encoder.vocabulary), encoder.gap_scale)
    unseen = [event(i, tool="unseen", outcome="other") for i in range(5)]
    unseen[-1]["start_timestamp"] = event(999)["start_timestamp"]
    array = encoder.transform(unseen)
    assert (encoder.vocabulary, encoder.gap_scale) == before
    assert "unseen" not in encoder.vocabulary
    np.testing.assert_array_equal(array[0], np.ones(5))
    np.testing.assert_array_equal(array[len(encoder.vocabulary) + 2], np.ones(5))
    assert array[-1, -1] > 1
    assert (
        EventEncoder(include_time=False).fit(train).transform(unseen).shape[0]
        == array.shape[0] - 1
    )


def split_fixture():
    from mcp_journeys.evaluation import LABEL_RULE

    return {
        "schema_version": 1,
        "split_strategy": "chronological_candidate_session_disjoint",
        "label_rule_version": LABEL_RULE,
        "complete_production_data": False,
        "splits": {
            name: {
                "session_ids": [name],
                "from": f"2026-10-0{day}T00:00:00Z",
                "to": f"2026-10-0{day + 1}T00:00:00Z",
                "events_path": "events.jsonl",
            }
            for day, name in enumerate(["train", "validation", "test"], 1)
        },
    }


def test_split_validation_disjoint_chronological_and_all_event_bounds():
    from copy import deepcopy

    from mcp_journeys.evaluation import validate_split_manifest

    manifest = split_fixture()
    rows = [
        event(0, sid=name, day=day)
        for day, name in enumerate(["train", "validation", "test"], 1)
    ]
    result = validate_split_manifest(manifest, rows)
    assert result["train"] == {"train"}
    bad = deepcopy(manifest)
    bad["splits"]["test"]["session_ids"].append("train")
    with pytest.raises(ValueError, match="disjoint"):
        validate_split_manifest(bad, rows)
    bad = deepcopy(manifest)
    bad["splits"]["train"]["to"] = "2026-10-04T00:00:00Z"
    with pytest.raises(ValueError, match="chronolog"):
        validate_split_manifest(bad, rows)
    with pytest.raises(ValueError, match="outside"):
        validate_split_manifest(manifest, rows + [event(1, sid="train", day=4)])
    with pytest.raises(ValueError, match="missing"):
        validate_split_manifest(manifest, rows[:-1])


def test_metrics_unavailable_for_empty_or_single_class():
    from mcp_journeys.evaluation import classification_metrics

    assert classification_metrics([], [], []) == {
        "status": "unavailable",
        "reason": "empty_partition",
        "n": 0,
    }
    single = classification_metrics([0, 0], [0, 0], [-1.0, -1.0])
    assert single["status"] == "unavailable"
    assert single["reason"] == "both_classes_required"
    assert "roc_auc" not in single
    metrics = classification_metrics([0, 1], [0, 1], [-1.0, 1.0])
    assert metrics["balanced_accuracy"] == 1
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1
    assert metrics["average_precision"] == metrics["roc_auc"] == 1


def experiment_fixture():
    rows = []
    manifest = split_fixture()
    for day, name in enumerate(["train", "validation", "test"], 1):
        manifest["splits"][name]["session_ids"] = [
            f"{name}-{label}" for label in (0, 1)
        ]
        for label in (0, 1):
            sid = f"{name}-{label}"
            rows.extend(
                event(i, tool=f"tool-{label}", sid=sid, day=day) for i in range(5)
            )
            if label:
                rows.append(event(6, tool="submitOrder", sid=sid, day=day))
    return rows, manifest


def test_experiment_real_stumpy_ablation_validation_selection_and_baseline():
    from mcp_journeys.evaluation import run_experiment

    rows, manifest = experiment_fixture()
    result = run_experiment(rows, manifest, reference_cap=1)
    assert result["status"] == "completed_observational_evaluation"
    assert result["partitions"]["train"]["eligible_class_counts"] == {"0": 1, "1": 1}
    assert result["majority_baseline"]["test"]["balanced_accuracy"] == 0.5
    for name in ("no_time", "plus_time"):
        model = result["models"][name]
        assert model["selected_m"] == 3  # deterministic smaller-m tie break
        assert model["test_metrics"]["balanced_accuracy"] == 1
        assert len(model["validation_grid"]) == 2
        assert model["test_predictions"][1]["score"] > 0
        assert (
            model["test_predictions"][1]["class_profiles"]["1"]["neighbors"][0][
                "session_id"
            ]
            == "train-1"
        )
        assert model["reference_counts"] == {"0": 1, "1": 1}
        assert "probability" not in model["test_predictions"][1]


def test_experiment_never_invents_split_or_missing_training_class():
    from mcp_journeys.evaluation import run_experiment

    rows, manifest = experiment_fixture()
    readiness = run_experiment(rows)
    assert readiness["status"] == "unavailable"
    assert readiness["reason"] == "split_manifest_required"
    assert readiness["models"] == {}
    manifest["splits"]["train"]["session_ids"] = ["train-0"]
    result = run_experiment(rows, manifest)
    assert result["models"]["no_time"]["reason"] == "training_requires_both_classes"


def test_cli_writes_private_readiness_report_without_fabricating_split(tmp_path):
    import json
    import os
    import subprocess
    import sys

    rows, _ = experiment_fixture()
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "report"
    args = [
        sys.executable,
        "-m",
        "scripts.train_evaluate",
        "--events",
        str(events_path),
        "--output-dir",
        str(output),
    ]
    process = subprocess.run(
        args,
        capture_output=True,
        text=True,
        env={**os.environ, "NUMBA_NUM_THREADS": "2"},
    )
    assert process.returncode == 0, process.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["reason"] == "split_manifest_required"
    assert report["provenance"]["events_sha256"]
    assert (output / "report.json").stat().st_mode & 0o777 == 0o600
    assert output.stat().st_mode & 0o777 == 0o700
    assert subprocess.run(args, capture_output=True).returncode != 0


def test_test_mutation_cannot_fit_vocab_scaling_or_select_m():
    from mcp_journeys.evaluation import run_experiment

    rows, manifest = experiment_fixture()
    original = run_experiment(rows, manifest)
    for row in rows:
        if (
            row["candidate_session_id"].startswith("test-")
            and row["tool_name"] != "submitOrder"
        ):
            row["tool_name"] = "test-only-unseen"
    changed = run_experiment(rows, manifest)
    for name in ("no_time", "plus_time"):
        for field in (
            "train_vocabulary",
            "train_gap_scale",
            "selected_m",
            "validation_grid",
            "reference_session_ids",
        ):
            assert original["models"][name][field] == changed["models"][name][field]


def test_encoder_reserved_unknown_token_cannot_create_index_holes():
    from mcp_journeys.features import EventEncoder

    rows = [event(0, tool="__UNK__"), event(1, tool="z")]
    encoder = EventEncoder().fit([{"events": rows}])
    assert sorted(encoder.vocabulary.values()) == list(range(len(encoder.vocabulary)))
    array = encoder.transform(rows)
    assert array[encoder.vocabulary["z"], 1] == 1
