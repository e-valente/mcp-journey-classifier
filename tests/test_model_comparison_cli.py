"""Installed CLI qualification on explicitly synthetic historical prefixes."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "scripts.model_comparison", *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_public_output_refused_before_input_read(tmp_path):
    result = invoke(
        "--protocol", tmp_path / "missing", "--output-dir", tmp_path / "public"
    )
    assert result.returncode != 0
    assert "data/private" in result.stderr
    assert not (tmp_path / "public").exists()


@pytest.fixture
def private_case():
    with tempfile.TemporaryDirectory(
        prefix="comparison-cli-", dir=ROOT / "data/private"
    ) as name:
        yield Path(name)


def save_protocol(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    path.with_suffix(".sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest()
    )


def portable_protocol():
    """Independent synthetic contract, not a private historical protocol file."""
    return {
        "schema_version": 1,
        "experiment_id": "synthetic-model-comparison",
        "primary_scope": "Explicitly synthetic software qualification only",
        "future_acquisition_allowed": False,
        "scheduling_allowed": False,
        "paper_updates_allowed": False,
        "automatic_promotion_allowed": False,
        "old_results_modified": False,
        "design": {
            "variants": [
                ["shapelet_logistic", True],
                ["shapelet_logistic", False],
                ["count_logistic", True],
                ["count_logistic", False],
                ["v1_margin", True],
                ["v1_margin", False],
                ["transitions", False],
            ],
            "checkpoint": 5,
            "m": 3,
            "C_grid": [0.1, 1.0, 10.0],
            "candidate_cap": 32,
            "shapelets_per_class": 4,
            "v1_reference_cap": 100,
            "min_validation_recall": 0.5,
            "threshold_rule": "score > threshold",
            "C_selection": "validation AP, zero-threshold balanced accuracy, smaller C",
            "threshold_selection": "validation precision subject to recall>=0.5; then higher recall; then higher finite threshold",
            "promotion_allowed": False,
        },
    }


def test_protocol_digest_rejected_before_sources(private_case):
    path = private_case / "protocol.json"
    save_protocol(path, {"schema_version": 1})
    path.write_text("{}")
    result = invoke("--protocol", path, "--output-dir", private_case / "output")
    assert result.returncode != 0
    assert "Protocol digest mismatch" in result.stderr
    assert not (private_case / "output").exists()


@pytest.mark.parametrize(
    "field,value",
    [("future_acquisition_allowed", True), ("schema_version", 2), ("design", {})],
)
def test_protocol_scope_and_design_rejected(private_case, field, value):
    protocol = portable_protocol()
    protocol[field] = value
    path = private_case / "protocol.json"
    save_protocol(path, protocol)
    result = invoke("--protocol", path, "--output-dir", private_case / "output")
    assert result.returncode != 0
    assert "Unsupported protocol" in result.stderr
    assert not (private_case / "output").exists()


def synthetic_protocol(path):
    from test_temporal_blocks_cli import synthetic_protocol as original

    from mcp_journeys.temporal_blocks import build_temporal_plan, merge_sources
    from scripts.temporal_blocks import load_sources, serialized

    base_path, base = original(path)
    events, universe, _ = merge_sources(load_sources(base)[0])
    plan = build_temporal_plan(events, universe, base["blocks"])
    master_sha = hashlib.sha256(serialized(events).encode()).hexdigest()
    for fold in plan["folds"]:
        fold["manifest"]["events_sha256"] = master_sha
    plan_path = path / "pinned-plan.json"
    plan_path.write_text(serialized(plan))
    protocol = portable_protocol()
    protocol.update(
        inputs=base["inputs"],
        blocks=base["blocks"],
        base_protocol_file=str(base_path),
        base_protocol_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
        existing_plan_file=str(plan_path),
        existing_plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        existing_master_sha256=master_sha,
    )
    target = path / "comparison-protocol.json"
    save_protocol(target, protocol)
    return target, protocol


def test_synthetic_all_variants_same_cohort_two_policies_and_saved_states(private_case):
    path, _ = synthetic_protocol(private_case)
    output = private_case / "result"
    result = invoke("--protocol", path, "--output-dir", output)
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary/report.json").read_text())
    assert len(summary["variants"]) == 7
    assert summary["n_folds"] == 1
    ids = None
    for variant in summary["variants"]:
        folder = output / "fold-01" / variant
        state = json.loads((folder / "freeze/selection.json").read_text())
        report = json.loads((folder / "evaluate/report.json").read_text())
        meta = json.loads((folder / "evaluate/provenance.json").read_text())
        assert state["test_evaluated"] is False
        assert (
            meta["selection_sha256"]
            == hashlib.sha256(
                (folder / "freeze/selection.json").read_bytes()
            ).hexdigest()
        )
        assert meta["freeze_finished_at"] <= meta["evaluate_started_at"]
        zero, tuned = report["predictions_zero"], report["predictions_tuned"]
        assert len(zero) == len(tuned) == 2
        assert [(r["session_id"], r["score"]) for r in zero] == [
            (r["session_id"], r["score"]) for r in tuned
        ]
        current = {r["session_id"] for r in zero}
        assert ids is None or ids == current
        ids = current
        assert report["metrics_zero"]["roc_auc"] == report["metrics_tuned"]["roc_auc"]
        assert (
            report["metrics_zero"]["average_precision"]
            == report["metrics_tuned"]["average_precision"]
        )
    assert all(
        p.stat().st_mode & 0o777 == (0o700 if p.is_dir() else 0o600)
        for p in [output, *output.rglob("*")]
    )


def test_changed_input_is_rejected_before_any_output(private_case):
    path, protocol = synthetic_protocol(private_case)
    ep = Path(protocol["inputs"][0]["events_file"])
    ep.write_text(ep.read_text() + "\n")
    result = invoke("--protocol", path, "--output-dir", private_case / "result")
    assert result.returncode != 0
    assert "Declared input digest mismatch" in result.stderr
    assert not (private_case / "result").exists()


def test_existing_and_symlink_outputs_refused(private_case):
    existing = private_case / "existing"
    existing.mkdir()
    alias = private_case / "alias"
    alias.symlink_to(existing, target_is_directory=True)
    for output in [existing, alias]:
        result = invoke("--protocol", private_case / "absent", "--output-dir", output)
        assert result.returncode != 0
        assert "already exists" in result.stderr or "symlinks" in result.stderr
    assert not list(existing.iterdir())


def test_optimized_python_refused(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-O",
            "-m",
            "scripts.model_comparison",
            "--protocol",
            str(tmp_path / "missing"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "Optimized Python" in result.stderr


def test_micro_decisions_reject_duplicate_test_ownership():
    from scripts.model_comparison import micro_decisions

    row = {"session_id": "synthetic", "label": 1, "prediction": 1}
    with pytest.raises(ValueError, match="Duplicate TEST"):
        micro_decisions([row, row])
    result = micro_decisions(
        [row, {"session_id": "synthetic2", "label": 0, "prediction": 1}]
    )
    assert result["confusion_counts"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 0}
    assert result["precision"] == 0.5
    assert result["recall"] == 1


def test_future_test_mutation_does_not_change_any_frozen_model(private_case):
    path, protocol = synthetic_protocol(private_case)
    first = invoke("--protocol", path, "--output-dir", private_case / "first")
    assert first.returncode == 0, first.stderr
    ep = Path(protocol["inputs"][0]["events_file"])
    mp = Path(protocol["inputs"][0]["manifest_file"])
    manifest = json.loads(mp.read_text())
    members = set(manifest["splits"]["test"]["session_ids"])
    events = [json.loads(line) for line in ep.read_text().splitlines()]
    for event in events:
        if event["candidate_session_id"] in members:
            if event["tool_name"] == "submitOrder":
                event["request_outcome"] = "error"
            else:
                event["tool_name"] = "future-only-unseen-tool"
    ep.write_text("".join(json.dumps(e) + "\n" for e in events))
    manifest["events_sha256"] = hashlib.sha256(ep.read_bytes()).hexdigest()
    mp.write_text(json.dumps(manifest))
    base_path = Path(protocol["base_protocol_file"])
    base = json.loads(base_path.read_text())
    entry = base["inputs"][0]
    entry["events_sha256"] = manifest["events_sha256"]
    entry["manifest_sha256"] = hashlib.sha256(mp.read_bytes()).hexdigest()
    save_protocol(base_path, base)
    protocol["inputs"] = base["inputs"]
    protocol["base_protocol_sha256"] = hashlib.sha256(
        base_path.read_bytes()
    ).hexdigest()
    from mcp_journeys.temporal_blocks import build_temporal_plan, merge_sources
    from scripts.temporal_blocks import load_sources, serialized

    merged, universe, _ = merge_sources(load_sources(base)[0])
    plan = build_temporal_plan(merged, universe, base["blocks"])
    sha = hashlib.sha256(serialized(merged).encode()).hexdigest()
    for fold in plan["folds"]:
        fold["manifest"]["events_sha256"] = sha
    plan_path = Path(protocol["existing_plan_file"])
    plan_path.write_text(serialized(plan))
    protocol["existing_master_sha256"] = sha
    protocol["existing_plan_sha256"] = hashlib.sha256(
        plan_path.read_bytes()
    ).hexdigest()
    save_protocol(path, protocol)
    second = invoke("--protocol", path, "--output-dir", private_case / "second")
    assert second.returncode == 0, second.stderr
    summary = json.loads((private_case / "first/summary/report.json").read_text())
    for variant in summary["variants"]:
        relative = Path("fold-01") / variant / "freeze/selection.json"
        assert (private_case / "first" / relative).read_bytes() == (
            private_case / "second" / relative
        ).read_bytes()
