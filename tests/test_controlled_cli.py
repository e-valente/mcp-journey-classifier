"""Synthetic-only protocol tests for controlled V2 CLI execution."""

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
    parent = ROOT / "data/private"
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="test-controlled-cli-", dir=parent) as name:
        yield Path(name)


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "scripts.controlled_v2", *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "NUMBA_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=45,
    )


def test_controlled_cli_describes_validation_only_protocol():
    result = invoke("--help")
    assert result.returncode == 0, result.stderr
    assert "validation-only" in result.stdout
    assert "--events" in result.stdout
    assert "--split-manifest" in result.stdout
    assert "--output-dir" in result.stdout


def test_controlled_cli_refuses_nonprivate_output(tmp_path):
    result = invoke(
        "--events",
        tmp_path / "unused.jsonl",
        "--split-manifest",
        tmp_path / "unused.json",
        "--output-dir",
        tmp_path / "public",
    )
    assert result.returncode != 0
    assert "data/private" in result.stderr
    assert not (tmp_path / "public").exists()


def test_controlled_cli_refuses_overwrite(private_case):
    output = private_case / "existing"
    output.mkdir(mode=0o700)
    result = invoke(
        "--events",
        private_case / "unused.jsonl",
        "--split-manifest",
        private_case / "unused.json",
        "--output-dir",
        output,
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert not list(output.iterdir())


def test_controlled_cli_checks_manifest_digest_before_execution(private_case):
    events = private_case / "synthetic.jsonl"
    manifest = private_case / "synthetic.json"
    events.write_text("{}\n")
    manifest.write_text(json.dumps({"events_sha256": "0" * 64}))
    output = private_case / "output"
    result = invoke(
        "--events", events, "--split-manifest", manifest, "--output-dir", output
    )
    assert result.returncode != 0
    assert "digest" in result.stderr
    assert not output.exists()


def synthetic_inputs(directory):
    from datetime import datetime, timedelta, timezone

    from mcp_journeys.evaluation import LABEL_RULE

    rows = []
    manifest = {
        "schema_version": 1,
        "split_strategy": "chronological_candidate_session_disjoint",
        "label_rule_version": LABEL_RULE,
        "complete_production_data": False,
        "splits": {},
    }
    for day, split in enumerate(("train", "validation", "test"), 1):
        members = []
        for label in (0, 1):
            sid = f"synthetic-{split}-{label}"
            members.append(sid)
            for i in range(21 if label else 20):
                start = datetime(2026, 10, day, tzinfo=timezone.utc) + timedelta(
                    seconds=i * 2
                )
                rows.append(
                    {
                        "event_id": f"{sid}-{i}",
                        "candidate_session_id": sid,
                        "tool_name": "submitOrder" if i == 20 else f"tool-{label}",
                        "request_outcome": "success",
                        "start_timestamp": start.isoformat(),
                        "end_timestamp": (start + timedelta(seconds=1)).isoformat(),
                    }
                )
        manifest["splits"][split] = {
            "session_ids": members,
            "from": f"2026-10-{day:02d}T00:00:00Z",
            "to": f"2026-10-{day + 1:02d}T00:00:00Z",
        }
    events = directory / "synthetic-events.jsonl"
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest["events_sha256"] = hashlib.sha256(events.read_bytes()).hexdigest()
    manifest_path = directory / "synthetic-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    return events, manifest_path


def test_controlled_cli_executes_real_stumpy_and_private_readback(private_case):
    events, manifest = synthetic_inputs(private_case)
    output = private_case / "controlled-output"
    result = invoke(
        "--events", events, "--split-manifest", manifest, "--output-dir", output
    )
    assert result.returncode == 0, result.stderr
    path = output / "report.json"
    assert path.exists()
    report = json.loads(path.read_text())
    assert set(report["experiments"]) == {"A", "B", "C", "D"}
    assert report["test_evaluated"] is False
    assert report["independent_confirmation"] is False
    assert (
        report["provenance"]["events_sha256"]
        == hashlib.sha256(events.read_bytes()).hexdigest()
    )
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "validation-only" in result.stderr
    assert json.loads(result.stdout)["report_path"] == str(path)
