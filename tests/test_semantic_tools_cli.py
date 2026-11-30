"""Synthetic-only CLI guards and integration for semantic representations."""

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
        [sys.executable, "-m", "scripts.semantic_tools", *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_refuses_public_output_before_reading_input(tmp_path):
    result = invoke(
        "freeze",
        "--events",
        tmp_path / "absent-events.jsonl",
        "--split-manifest",
        tmp_path / "absent-manifest.json",
        "--output-dir",
        tmp_path / "public-output",
    )
    assert result.returncode != 0
    assert "data/private" in result.stderr
    assert not (tmp_path / "public-output").exists()


@pytest.fixture
def private_case():
    private = ROOT / "data/private"
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="test-semantic-cli-", dir=private) as name:
        path = Path(name)
        path.chmod(0o700)
        yield path


def test_existing_output_is_not_read_or_overwritten(private_case):
    output = private_case / "existing"
    output.mkdir(mode=0o700)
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
    assert "already exists" in result.stderr
    assert not list(output.iterdir())


def test_manifest_digest_must_match_before_model_import(private_case):
    events = private_case / "synthetic.jsonl"
    manifest = private_case / "manifest.json"
    events.write_text("{}\n")
    manifest.write_text(json.dumps({"events_sha256": "0" * 64}))
    result = invoke(
        "freeze",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        private_case / "new",
    )
    assert result.returncode != 0
    assert "digest mismatch" in result.stderr
    assert not (private_case / "new").exists()


def test_symlink_output_is_rejected(private_case, tmp_path):
    linked = private_case / "linked"
    linked.symlink_to(tmp_path, target_is_directory=True)
    result = invoke(
        "freeze",
        "--events",
        private_case / "absent",
        "--split-manifest",
        private_case / "absent-manifest",
        "--output-dir",
        linked / "output",
    )
    assert result.returncode != 0
    assert "data/private" in result.stderr or "symlink" in result.stderr.lower()
    assert not (tmp_path / "output").exists()


def test_real_synthetic_freeze_evaluate_modes_and_selection_tampering(private_case):
    from test_v2_cli import synthetic_inputs

    events, manifest = synthetic_inputs(private_case)
    freeze = private_case / "freeze"
    result = invoke(
        "freeze",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--output-dir",
        freeze,
    )
    assert result.returncode == 0, result.stderr
    selection = freeze / "selection.json"
    frozen = json.loads(selection.read_text())
    provenance = json.loads((freeze / "provenance.json").read_text())
    assert frozen["status"] == "frozen"
    assert frozen["test_evaluated"] is False
    assert (
        hashlib.sha256(selection.read_bytes()).hexdigest()
        == provenance["selection_sha256"]
    )
    assert freeze.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in freeze.iterdir())
    output = private_case / "evaluate"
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
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["selected_variant"] == frozen["selected_variant"]
    assert set(report["models"]) == {"raw", "semantic", "semantic_behavior"}
    assert {m["metrics"]["n"] for m in report["models"].values()} == {2}
    assert {
        m["metrics"]["confusion_counts"]["tp"] for m in report["models"].values()
    } == {1}
    frozen["unexpected"] = True
    selection.write_text(json.dumps(frozen))
    result = invoke(
        "evaluate",
        "--events",
        events,
        "--split-manifest",
        manifest,
        "--selection",
        selection,
        "--output-dir",
        private_case / "tampered-output",
    )
    assert result.returncode != 0
    assert "selection digest mismatch" in result.stderr
    assert not (private_case / "tampered-output").exists()
