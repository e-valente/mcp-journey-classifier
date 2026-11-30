"""Synthetic-only installed CLI checks for temporal block validation."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(*args):
    env = os.environ.copy()
    env["NUMBA_NUM_THREADS"] = "2"
    return subprocess.run(
        [sys.executable, "-m", "scripts.temporal_blocks", *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_public_output_refused_before_input_read(tmp_path):
    output = tmp_path / "public"
    result = invoke("--protocol", tmp_path / "absent", "--output-dir", output)
    assert result.returncode != 0
    assert "data/private" in result.stderr
    assert not output.exists()


@pytest.fixture
def private_case():
    with tempfile.TemporaryDirectory(
        prefix="test-temporal-cli-", dir=ROOT / "data/private"
    ) as name:
        yield Path(name)


def write_protocol(path, protocol):
    path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    path.with_suffix(".sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name + "\n"
    )


def synthetic_protocol(path, unavailable=False):
    from test_shapelet_tools_cli import synthetic_inputs

    events, manifest_path = synthetic_inputs(path)
    manifest = json.loads(manifest_path.read_text())
    if unavailable:
        removed = {
            s
            for s in manifest["splits"]["train"]["session_ids"]
            if s.startswith("synthetic-train-1")
        }
        assert removed, "Synthetic unavailable case must remove positive TRAIN owners"
        manifest["splits"]["train"]["session_ids"] = [
            s for s in manifest["splits"]["train"]["session_ids"] if s not in removed
        ]
        rows = [json.loads(s) for s in events.read_text().splitlines()]
        events.write_text(
            "".join(
                json.dumps(e) + "\n"
                for e in rows
                if e["candidate_session_id"] not in removed
            )
        )
        manifest["events_sha256"] = hashlib.sha256(events.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
    protocol = {
        "schema_version": 1,
        "experiment_id": "synthetic-temporal-evaluation",
        "primary_scope": "Explicitly synthetic software qualification only",
        "future_acquisition_allowed": False,
        "scheduling_allowed": False,
        "paper_updates_allowed": False,
        "automatic_promotion_allowed": False,
        "old_results_modified": False,
        "model_config": {
            "checkpoint": 5,
            "m": 3,
            "candidate_cap": 32,
            "per_class": 4,
            "C_grid": [0.1, 1.0, 10.0],
        },
        "selection_criterion": {
            "partition": "validation",
            "primary_metric": "average_precision",
            "primary_direction": "maximize",
            "secondary_metric": "balanced_accuracy",
            "secondary_direction": "maximize",
            "tie_break": "smaller C",
        },
    }
    protocol["inputs"] = [
        {
            "name": "synthetic",
            "events_file": str(events),
            "events_sha256": hashlib.sha256(events.read_bytes()).hexdigest(),
            "manifest_file": str(manifest_path),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        }
    ]
    protocol["blocks"] = [
        {
            "name": name,
            "from": manifest["splits"][name]["from"],
            "to": manifest["splits"][name]["to"],
        }
        for name in ["train", "validation", "test"]
    ]
    protocol_path = path / "protocol.json"
    write_protocol(protocol_path, protocol)
    return protocol_path, protocol


def test_synthetic_runner_freezes_reads_back_and_aggregates_without_pooled_rank(
    private_case,
):
    protocol_path, _ = synthetic_protocol(private_case)
    output = private_case / "result"
    result = invoke("--protocol", protocol_path, "--output-dir", output)
    assert result.returncode == 0, result.stderr
    frozen_path = output / "fold-01/freeze/selection.json"
    frozen = json.loads(frozen_path.read_text())
    freeze_meta = json.loads(frozen_path.with_name("provenance.json").read_text())
    report = json.loads((output / "fold-01/evaluate/report.json").read_text())
    evaluate_meta = json.loads(
        (output / "fold-01/evaluate/provenance.json").read_text()
    )
    assert frozen["test_evaluated"] is False
    assert report["selected_C"] == frozen["selected_C"]
    assert report["state_sha256"] == frozen["state_sha256"]
    assert (
        freeze_meta["selection_sha256"]
        == hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    )
    assert evaluate_meta["selection_sha256"] == freeze_meta["selection_sha256"]
    assert freeze_meta["freeze_finished_at"] <= evaluate_meta["evaluate_started_at"]
    summary = json.loads((output / "summary/report.json").read_text())
    assert summary["n_folds"] == 1
    assert summary["decision_metrics"]["n"] == 2
    assert summary["macro_ranking"]["fold_count"] == 1
    assert summary["pooled_ranking_metrics"]["status"] == "not_computed"
    assert (output / "merged-events.json").exists()
    assert all(
        p.stat().st_mode & 0o777 == (0o700 if p.is_dir() else 0o600)
        for p in [output, *output.rglob("*")]
    )


def test_fold_baseline_scores_respect_strict_zero_decision_rule(private_case):
    from scripts.temporal_blocks import run_fold

    _, protocol = synthetic_protocol(private_case)
    source = protocol["inputs"][0]
    events = [
        json.loads(line)
        for line in Path(source["events_file"]).read_text().splitlines()
    ]
    manifest = json.loads(Path(source["manifest_file"]).read_text())
    fold = {"fold_id": "fold-01", "test_block_name": "synthetic", "manifest": manifest}
    output = private_case / "baseline-case"
    run_fold(output, fold, events, protocol, {"synthetic_only": True}, lambda: None)
    baseline = json.loads((output / "fold-01/evaluate/baseline.json").read_text())
    assert baseline["predictions"]
    assert all(
        row["prediction"] == int(row["score"] > 0) for row in baseline["predictions"]
    )


def test_protocol_criterion_rejected_before_any_model_work(private_case):
    from scripts.temporal_blocks import load_protocol

    path, protocol = synthetic_protocol(private_case)
    protocol["selection_criterion"]["primary_metric"] = "roc_auc"
    write_protocol(path, protocol)
    with pytest.raises(ValueError, match="criterion"):
        load_protocol(path)


@pytest.mark.parametrize(
    "kind", ["protocol_bytes", "input_bytes", "scope_flags", "existing", "symlink"]
)
def test_protocol_inputs_and_output_guards(private_case, kind):
    path, protocol = synthetic_protocol(private_case)
    output = private_case / "refused"
    if kind == "protocol_bytes":
        path.write_text(path.read_text() + " ")
    elif kind == "input_bytes":
        events = Path(protocol["inputs"][0]["events_file"])
        events.write_text(events.read_text() + "\n")
    elif kind == "scope_flags":
        protocol["scheduling_allowed"] = True
        write_protocol(path, protocol)
    elif kind == "existing":
        output.mkdir(mode=0o700)
    else:
        target = private_case / "target"
        target.mkdir(mode=0o700)
        output.symlink_to(target, target_is_directory=True)
    result = invoke("--protocol", path, "--output-dir", output)
    assert result.returncode != 0
    expected = {
        "protocol_bytes": "Protocol digest",
        "input_bytes": "input digest",
        "scope_flags": "scope flags",
        "existing": "already exists",
        "symlink": "symlink",
    }[kind]
    assert expected.lower() in result.stderr.lower()
    assert not (output / "merged-events.json").exists()


def test_unavailable_fold_keeps_real_coverage_without_fabricating_predictions(
    private_case,
):
    path, _ = synthetic_protocol(private_case, unavailable=True)
    output = private_case / "result"
    result = invoke("--protocol", path, "--output-dir", output)
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary/report.json").read_text())
    report = json.loads((output / "fold-01/evaluate/report.json").read_text())
    coverage = json.loads((output / "fold-01/evaluate/coverage.json").read_text())
    baseline = json.loads((output / "fold-01/evaluate/baseline.json").read_text())
    assert report["test_evaluated"] is False and report["predictions"] == []
    assert coverage["eligible_sessions"] == 2
    assert summary["decision_metrics"]["n"] == 0
    assert summary["coverage"]["eligible_but_unscored_candidates"] == 2
    assert baseline["metrics"]["n"] == 2


def test_multiple_fold_refits_and_future_test_mutation_leave_frozen_models_unchanged(
    private_case,
):
    from datetime import timedelta

    from mcp_journeys.evaluation import timestamp

    path, protocol = synthetic_protocol(private_case)
    entry = protocol["inputs"][0]
    ep, mp = Path(entry["events_file"]), Path(entry["manifest_file"])
    rows = [json.loads(line) for line in ep.read_text().splitlines()]
    manifest = json.loads(mp.read_text())
    test_ids = set(manifest["splits"]["test"]["session_ids"])
    templates = [e for e in rows if e["candidate_session_id"] in test_ids]
    for day in [4, 5]:
        for event in templates:
            copy = dict(event)
            copy["event_id"] += f"-day{day}"
            copy["candidate_session_id"] += f"-day{day}"
            for key in ["start_timestamp", "end_timestamp"]:
                copy[key] = (timestamp(copy[key]) + timedelta(days=day - 3)).isoformat()
            rows.append(copy)
        manifest["splits"]["test"]["session_ids"].extend(
            sid + f"-day{day}" for sid in sorted(test_ids)
        )
        protocol["blocks"].append(
            {
                "name": f"day{day}",
                "from": f"2026-10-{day:02d}T00:00:00Z",
                "to": f"2026-10-{day + 1:02d}T00:00:00Z",
            }
        )
    manifest["splits"]["test"]["to"] = "2026-10-06T00:00:00Z"

    def persist():
        ep.write_text("".join(json.dumps(e) + "\n" for e in rows))
        manifest["events_sha256"] = hashlib.sha256(ep.read_bytes()).hexdigest()
        mp.write_text(json.dumps(manifest))
        entry["events_sha256"] = manifest["events_sha256"]
        entry["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
        write_protocol(path, protocol)

    persist()
    first, second = private_case / "first", private_case / "second"
    result = invoke("--protocol", path, "--output-dir", first)
    assert result.returncode == 0, result.stderr
    for event in rows:
        if event["candidate_session_id"].endswith("-day5"):
            if event["tool_name"] == "submitOrder":
                event["request_outcome"] = "error"
            else:
                event["tool_name"] = "future-only-unseen-tool"
    persist()
    result = invoke("--protocol", path, "--output-dir", second)
    assert result.returncode == 0, result.stderr
    sizes = []
    for fold in ["fold-01", "fold-02", "fold-03"]:
        original = first / fold / "freeze/selection.json"
        mutated = second / fold / "freeze/selection.json"
        assert original.read_bytes() == mutated.read_bytes()
        sizes.append(
            len(json.loads(original.read_text())["training_prefix_session_ids"])
        )
    assert sizes[0] < sizes[1] < sizes[2]
    summary = json.loads((first / "summary/report.json").read_text())
    assert summary["n_folds"] == 3
    assert summary["decision_metrics"]["n"] == 6
    changed_summary = json.loads((second / "summary/report.json").read_text())
    assert changed_summary["decision_metrics"]["n"] == 6
    assert changed_summary["macro_ranking"]["fold_count"] == 2
