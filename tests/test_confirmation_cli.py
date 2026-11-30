"""Synthetic protocol-only CLI checks, not observational model evidence."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "scripts.confirm_v2", *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "NUMBA_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_confirmation_cli_exposes_separate_freeze_and_evaluate():
    result = invoke("--help")
    assert result.returncode == 0, result.stderr
    assert "freeze" in result.stdout and "evaluate" in result.stdout


def test_confirmation_cli_refuses_public_or_existing_output(tmp_path):
    result = invoke(
        "freeze",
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


@pytest.fixture
def private_case():
    with tempfile.TemporaryDirectory(
        prefix="test-confirmation-cli-", dir=ROOT / "data/private"
    ) as name:
        yield Path(name)


def test_confirmation_cli_refuses_existing_output(private_case):
    output = private_case / "existing"
    output.mkdir(mode=0o700)
    result = invoke(
        "freeze",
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


def test_confirmation_cli_refuses_mismatched_input_digest(private_case):
    events = private_case / "events.jsonl"
    manifest = private_case / "manifest.json"
    events.write_text("{}\n")
    manifest.write_text(json.dumps({"events_sha256": "0" * 64}))
    output = private_case / "unused-output"
    result = invoke(
        "freeze",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        output,
    )
    assert result.returncode != 0
    assert "digest" in result.stderr
    assert not output.exists()


def synthetic_inputs(directory):
    import hashlib
    from datetime import datetime, timedelta

    from mcp_journeys.evaluation import LABEL_RULE

    rows, parts = [], {}
    for split, start, end in (
        ("train", "2026-10-30T01:00:00+00:00", "2026-10-31T00:00:00Z"),
        ("validation", "2026-11-27T01:00:00+00:00", "2026-11-28T00:00:00Z"),
        ("test", "2026-11-29T15:10:00+00:00", "2026-11-29T16:30:00Z"),
    ):
        ids = []
        for label in (0, 1):
            sid = f"synthetic-{split}-{label}"
            ids.append(sid)
            for i in range(20 + label):
                t = datetime.fromisoformat(start) + timedelta(seconds=2 * i)
                rows.append(
                    {
                        "event_id": f"{sid}-{i}",
                        "candidate_session_id": sid,
                        "tool_name": "submitOrder" if i == 20 else f"tool-{label}",
                        "request_outcome": "success",
                        "start_timestamp": t.isoformat(),
                        "end_timestamp": (t + timedelta(seconds=1)).isoformat(),
                    }
                )
        parts[split] = {"from": start, "to": end, "session_ids": ids}
    events = directory / "events.jsonl"
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {
        "schema_version": 1,
        "label_rule_version": LABEL_RULE,
        "split_strategy": "chronological_candidate_session_disjoint",
        "splits": parts,
        "events_sha256": hashlib.sha256(events.read_bytes()).hexdigest(),
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    return events, path


def test_confirmation_cli_freezes_before_evaluation_with_private_readback(private_case):
    import stat

    events, manifest = synthetic_inputs(private_case)
    output = private_case / "frozen"
    result = invoke(
        "freeze",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        output,
    )
    assert result.returncode == 0, result.stderr
    assert (output / "selection.json").exists()
    state = json.loads((output / "selection.json").read_text())
    assert state
    audit = json.loads((output / "freeze.json").read_text())
    assert audit["test_evaluated"] is False
    assert audit["selection_sha256"]
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert stat.S_IMODE((output / "selection.json").stat().st_mode) == 0o600
    assert json.loads(result.stdout)["selection_path"] == str(output / "selection.json")


def test_confirmation_cli_evaluates_reloaded_frozen_models(private_case):
    events, manifest = synthetic_inputs(private_case)
    frozen = private_case / "frozen"
    first = invoke(
        "freeze",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        frozen,
    )
    assert first.returncode == 0, first.stderr
    output = private_case / "evaluation"
    result = invoke(
        "evaluate",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--selection",
        frozen / "selection.json",
        "--output-dir",
        output,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["evaluation"]
    assert (
        report["selection_sha256"]
        == json.loads((frozen / "freeze.json").read_text())["selection_sha256"]
    )
    assert report["provenance"]["events_sha256"]
