"""Synthetic-only subprocess checks for the private shapelet experiment CLI."""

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
        [sys.executable, "-m", "scripts.shapelet_tools", *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_refuses_public_output_before_reading_inputs(tmp_path):
    output = tmp_path / "public"
    result = invoke(
        "freeze",
        "--events",
        tmp_path / "absent",
        "--split-manifest",
        tmp_path / "absent-manifest",
        "--output-dir",
        output,
    )
    assert result.returncode != 0
    assert "data/private" in result.stderr
    assert not output.exists()


@pytest.fixture
def private_case():
    with tempfile.TemporaryDirectory(
        prefix="test-shapelet-cli-", dir=ROOT / "data/private"
    ) as name:
        path = Path(name)
        path.chmod(0o700)
        yield path


def test_manifest_digest_rejected_before_model_import(private_case):
    events = private_case / "synthetic.jsonl"
    manifest = private_case / "manifest.json"
    events.write_text("{}\n")
    manifest.write_text(json.dumps({"events_sha256": "0" * 64}))
    output = private_case / "new"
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
    assert "digest mismatch" in result.stderr
    assert not output.exists()


def synthetic_inputs(path):
    from test_v2_cli import synthetic_inputs as original_inputs

    events, manifest = original_inputs(path)
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    declaration = json.loads(manifest.read_text())
    train_ids = declaration["splits"]["train"]["session_ids"]
    originals = set(train_ids)
    copies = []
    for row in rows:
        if row["candidate_session_id"] in originals:
            copied = dict(row)
            copied["candidate_session_id"] += "-copy"
            copied["event_id"] += "-copy"
            copies.append(copied)
    train_ids.extend(sid + "-copy" for sid in sorted(originals))
    events.write_text("".join(json.dumps(row) + "\n" for row in rows + copies))
    declaration["events_sha256"] = hashlib.sha256(events.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(declaration))
    return events, manifest


@pytest.mark.parametrize("kind", ["existing", "symlink"])
def test_existing_and_symlink_outputs_are_refused(private_case, kind):
    target = private_case / "target"
    target.mkdir(mode=0o700)
    marker = target / "preserved.txt"
    marker.write_text("unchanged")
    output = target
    if kind == "symlink":
        link = private_case / "link"
        link.symlink_to(target, target_is_directory=True)
        output = link / "new"
    result = invoke(
        "freeze",
        "--events",
        private_case / "absent",
        "--split-manifest",
        private_case / "absent-manifest",
        "--output-dir",
        output,
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr or "symlink" in result.stderr.lower()
    assert marker.read_text() == "unchanged"
    if kind == "symlink":
        assert not output.exists()


@pytest.mark.parametrize("kind", ["selection", "runtime"])
def test_frozen_byte_and_runtime_tampering_refused(private_case, kind):
    events, manifest = synthetic_inputs(private_case)
    frozen_dir = private_case / "freeze"
    result = invoke(
        "freeze",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        frozen_dir,
    )
    assert result.returncode == 0, result.stderr
    selection = frozen_dir / "selection.json"
    if kind == "selection":
        selection.write_text(selection.read_text() + " ")
    else:
        provenance_path = frozen_dir / "provenance.json"
        provenance = json.loads(provenance_path.read_text())
        provenance["source_sha256"]["scripts/shapelet_tools.py"] = "0" * 64
        provenance_path.write_text(json.dumps(provenance))
    output = private_case / "refused"
    result = invoke(
        "evaluate",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--selection",
        selection,
        "--output-dir",
        output,
    )
    assert result.returncode != 0
    assert (
        "selection digest mismatch" if kind == "selection" else "source hashes changed"
    ) in result.stderr
    assert not output.exists()


def test_installed_freeze_evaluate_and_private_roundtrip(private_case):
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
    selection = output / "selection.json"
    frozen = json.loads(selection.read_text())
    provenance = json.loads((output / "provenance.json").read_text())
    assert frozen["status"] == "frozen"
    assert frozen["test_evaluated"] is False
    assert frozen["selected_C"] in [0.1, 1.0, 10.0]
    assert (
        hashlib.sha256(selection.read_bytes()).hexdigest()
        == provenance["selection_sha256"]
    )
    assert output.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in output.iterdir())
    assert "scripts/shapelet_tools.py" in provenance["source_sha256"]
    assert "scripts/semantic_tools.py" in provenance["source_sha256"]
    evaluated = private_case / "evaluated"
    result = invoke(
        "evaluate",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--selection",
        selection,
        "--output-dir",
        evaluated,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((evaluated / "report.json").read_text())
    assert report["selected_C"] == frozen["selected_C"]
    assert report["metrics"]["n"] == 2
    assert report["metrics"]["confusion_counts"]["tp"] == 1
    assert report["automatic_promotion"] is False
    assert report["state_sha256"] == frozen["state_sha256"]
    assert all(
        len(row["distances"]) == len(frozen["discovery"]["selected"])
        for row in report["predictions"]
    )
