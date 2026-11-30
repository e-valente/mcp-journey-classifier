"""Freeze historical-only models before acquiring/scoring an untouched period."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts.train_evaluate_v2 import _write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--events", type=Path, required=True)
        command.add_argument("--split-manifest", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        if name == "freeze":
            command.add_argument("--v1-report", type=Path)
            command.add_argument("--temporal", action="store_true")
        else:
            command.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    private = (root / "data/private").resolve()
    output = args.output_dir.resolve()
    if not output.is_relative_to(private) or output == private:
        parser.error("Output must be a new directory under ignored data/private/")
    if subprocess.run(
        ["git", "check-ignore", "-q", str(output / "report.json")], cwd=root
    ).returncode:
        parser.error("Output under data/private/ must be Git-ignored")
    if output.exists():
        parser.error("Output directory already exists; choose a new private directory")
    try:
        events_bytes = args.events.read_bytes()
        manifest_bytes = args.split_manifest.read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if (
        not isinstance(manifest, dict)
        or manifest.get("events_sha256") != hashlib.sha256(events_bytes).hexdigest()
    ):
        parser.error("Manifest object and events digest must match supplied JSONL")
    from mcp_journeys.confirmation import freeze_confirmation

    try:
        events = [
            json.loads(line)
            for line in events_bytes.decode().splitlines()
            if line.strip()
        ]
        started = time.monotonic()
        sources = sorted((root / "src/mcp_journeys").glob("*.py")) + [
            Path(__file__).resolve(),
            root / "scripts/train_evaluate_v2.py",
        ]
        provenance = {
            "events_path": str(args.events),
            "events_sha256": hashlib.sha256(events_bytes).hexdigest(),
            "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "python": platform.python_version(),
            "created_at": datetime.now(UTC).isoformat(),
            "source_sha256": {
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            },
        }
        if args.command == "freeze":
            print(
                "[confirmation] historical-only model freeze started",
                file=sys.stderr,
                flush=True,
            )
            v1 = json.loads(args.v1_report.read_bytes()) if args.v1_report else None
            frozen = freeze_confirmation(events, manifest, v1_report=v1)
            output.mkdir(parents=True, mode=0o700)
            output.chmod(0o700)
            selection = output / "selection.json"
            _write_json(selection, frozen)
            reloaded = json.loads(selection.read_bytes())
            if reloaded != frozen:
                raise ValueError("Frozen selection readback mismatch")
            record = {
                "status": frozen.get("status"),
                "test_evaluated": False,
                "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
                "provenance": provenance,
                "elapsed_seconds": time.monotonic() - started,
            }
            if args.temporal:
                from mcp_journeys.confirmation import run_temporal_diagnostics

                _write_json(
                    output / "temporal.json", run_temporal_diagnostics(events, manifest)
                )
            _write_json(output / "freeze.json", record)
            summary = {
                "status": record["status"],
                "selection_path": str(selection),
                "test_evaluated": False,
            }
        else:
            from mcp_journeys.confirmation import evaluate_confirmation

            selection_bytes = args.selection.read_bytes()
            metadata = json.loads((args.selection.parent / "freeze.json").read_bytes())
            selection_digest = hashlib.sha256(selection_bytes).hexdigest()
            if metadata.get("selection_sha256") != selection_digest:
                raise ValueError("Frozen selection digest mismatch")
            for name, expected in metadata["provenance"]["source_sha256"].items():
                path = (root / name).resolve()
                if (
                    not path.is_relative_to(root)
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected
                ):
                    raise ValueError("Frozen implementation source digest mismatch")
            frozen = json.loads(selection_bytes)
            print(
                "[confirmation] frozen-only new-period scoring started",
                file=sys.stderr,
                flush=True,
            )
            evaluation = evaluate_confirmation(frozen, events, manifest)
            report = {
                "status": evaluation.get("status"),
                "evaluation": evaluation,
                "selection_sha256": selection_digest,
                "provenance": provenance,
                "elapsed_seconds": time.monotonic() - started,
            }
            output.mkdir(parents=True, mode=0o700)
            output.chmod(0o700)
            _write_json(output / "report.json", report)
            summary = {
                "status": report["status"],
                "report_path": str(output / "report.json"),
            }

    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
