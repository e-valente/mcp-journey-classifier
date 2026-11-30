"""Freeze validation-only V2 selection before scoring a new private test cohort."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def _write_json(path, payload):
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    if json.loads(path.read_text()) != payload:
        raise RuntimeError("Private artifact read-back verification failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--m-grid", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--reference-cap", type=int, default=100)
    parser.add_argument("--min-recall", type=float, default=0.5)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    private = (root / "data/private").resolve()
    if not output.is_relative_to(private) or output == private:
        parser.error("Output must be a new directory under ignored data/private/")
    if subprocess.run(
        ["git", "check-ignore", "-q", str(output / "report.json")], cwd=root
    ).returncode:
        parser.error("Output under data/private/ is not Git-ignored")
    if output.exists():
        parser.error("Output directory already exists; choose a new private directory")
    try:
        events_bytes = args.events.read_bytes()
        manifest_bytes = args.split_manifest.read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    events_digest = hashlib.sha256(events_bytes).hexdigest()
    if not isinstance(manifest, dict):
        parser.error("Manifest must be a JSON object")
    if manifest.get("events_sha256") != events_digest:
        parser.error("Manifest events digest does not match the supplied JSONL")
    from mcp_journeys.v2 import (
        evaluate_frozen_selection,
        run_validation_experiment,
    )

    try:
        events = [
            json.loads(line)
            for line in events_bytes.decode().splitlines()
            if line.strip()
        ]
        started = time.monotonic()
        print("[v2] validation-only tuning started", file=sys.stderr, flush=True)
        validation = run_validation_experiment(
            events,
            manifest,
            tuple(args.checkpoints),
            tuple(args.m_grid),
            args.reference_cap,
            args.min_recall,
        )
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        selection_path = output / "selection.json"
        _write_json(selection_path, validation)
        selection_bytes = selection_path.read_bytes()
        frozen = json.loads(selection_bytes)
        print(
            "[v2] selection frozen; scoring the new test cohort",
            file=sys.stderr,
            flush=True,
        )
        evaluation = evaluate_frozen_selection(events, manifest, frozen)
        sources = sorted((root / "src/mcp_journeys").glob("*.py")) + [
            Path(__file__).resolve()
        ]
        report = {
            "schema_version": 2,
            "status": "completed_v2_run" if frozen.get("selected") else "unavailable",
            "validation_selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
            "validation": frozen,
            "test_evaluation": evaluation,
            "elapsed_seconds": time.monotonic() - started,
            "provenance": {
                "events_path": str(args.events),
                "events_sha256": events_digest,
                "split_manifest_path": str(args.split_manifest),
                "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "python": platform.python_version(),
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in ("stumpy", "numpy", "scikit-learn")
                },
                "source_sha256": {
                    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sources
                },
            },
        }
        _write_json(output / "report.json", report)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "status": report["status"],
                "report_path": str(output / "report.json"),
                "selection_path": str(selection_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    main()
