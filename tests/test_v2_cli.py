"""CLI protocol tests; all event records here are synthetic fixtures."""

import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def private_case():
    private = ROOT / "data/private"
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="test-v2-cli-", dir=private) as name:
        path = Path(name)
        path.chmod(0o700)
        yield path


def invoke(*args):
    env = os.environ.copy()
    return subprocess.run(
        [sys.executable, "-m", "scripts.train_evaluate_v2", *map(str, args)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )


def test_cli_exposes_v2_controls():
    result = invoke("--help")
    assert result.returncode == 0, result.stderr
    for flag in ("--checkpoints", "--m-grid", "--min-recall", "--reference-cap"):
        assert flag in result.stdout


def test_cli_refuses_outputs_outside_ignored_private_directory(tmp_path):
    result = invoke(
        "--events",
        tmp_path / "unused-events.jsonl",
        "--split-manifest",
        tmp_path / "unused-manifest.json",
        "--output-dir",
        tmp_path / "unsafe-output",
    )
    assert result.returncode != 0
    assert "data/private" in result.stderr
    assert not (tmp_path / "unsafe-output").exists()


def test_cli_refuses_existing_output_without_reading_inputs(private_case):
    output = private_case / "existing"
    output.mkdir(mode=0o700)
    result = invoke(
        "--events",
        private_case / "unused-events.jsonl",
        "--split-manifest",
        private_case / "unused-manifest.json",
        "--output-dir",
        output,
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert not list(output.iterdir())


def test_cli_rejects_manifest_event_digest_mismatch(private_case):
    events = private_case / "synthetic-events.jsonl"
    manifest = private_case / "synthetic-manifest.json"
    events.write_text("{}\n")
    manifest.write_text(json.dumps({"events_sha256": "0" * 64}))
    output = private_case / "new-output"
    result = invoke(
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        output,
    )
    assert result.returncode != 0
    assert "digest" in result.stderr.lower()
    assert not output.exists()


def synthetic_inputs(directory):
    from datetime import datetime, timedelta, timezone

    from mcp_journeys.evaluation import LABEL_RULE

    events = []
    manifest = {
        "schema_version": 1,
        "split_strategy": "chronological_candidate_session_disjoint",
        "label_rule_version": LABEL_RULE,
        "complete_production_data": False,
        "splits": {},
    }
    for day, split in enumerate(("train", "validation", "test"), 1):
        sids = []
        for label in (0, 1):
            sid = f"synthetic-{split}-{label}"
            sids.append(sid)
            for i in range(6 if label else 5):
                start = datetime(2026, 10, day, tzinfo=timezone.utc) + timedelta(
                    seconds=i * 2
                )
                events.append(
                    {
                        "event_id": f"{sid}-{i}",
                        "candidate_session_id": sid,
                        "start_timestamp": start.isoformat(),
                        "end_timestamp": (start + timedelta(seconds=1)).isoformat(),
                        "tool_name": "submitOrder" if i == 5 else f"tool-{label}",
                        "request_outcome": "success",
                    }
                )
        manifest["splits"][split] = {
            "session_ids": sids,
            "from": f"2026-10-{day:02d}T00:00:00Z",
            "to": f"2026-10-{day + 1:02d}T00:00:00Z",
        }
    events_path = directory / "synthetic-events.jsonl"
    events_path.write_text("".join(json.dumps(row) + "\n" for row in events))
    manifest["events_sha256"] = hashlib.sha256(events_path.read_bytes()).hexdigest()
    manifest_path = directory / "synthetic-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    return events_path, manifest_path


def test_cli_runs_real_stumpy_and_freezes_private_selection(private_case):
    events, manifest = synthetic_inputs(private_case)
    output = private_case / "model-output"
    result = invoke(
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        output,
        "--checkpoints",
        5,
        "--m-grid",
        3,
        "--reference-cap",
        1,
    )
    assert result.returncode == 0, result.stderr
    selection_path = output / "selection.json"
    assert selection_path.exists()
    report = json.loads((output / "report.json").read_text())
    selection = json.loads(selection_path.read_text())
    assert selection["selected"] is not None
    assert report["validation"] == selection
    assert (
        report["validation_selection_sha256"]
        == hashlib.sha256(selection_path.read_bytes()).hexdigest()
    )
    assert (
        report["provenance"]["events_sha256"]
        == hashlib.sha256(events.read_bytes()).hexdigest()
    )
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in output.glob("*.json"))
    assert "selection frozen" in result.stderr
    assert json.loads(result.stdout)["report_path"] == str(output / "report.json")


def test_cli_rejects_nonobject_manifest_without_traceback(private_case):
    events = private_case / "synthetic-events.jsonl"
    manifest = private_case / "synthetic-manifest.json"
    events.write_text("{}\n")
    manifest.write_text("[]")
    result = invoke(
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        private_case / "output",
    )
    assert result.returncode != 0
    assert "Manifest must be a JSON object" in result.stderr
    assert "Traceback" not in result.stderr
