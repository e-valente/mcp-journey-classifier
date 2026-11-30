"""Execute controlled A/B/C/D validation-only diagnostics, never test confirmation."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from scripts.train_evaluate_v2 import _write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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
    events_digest = hashlib.sha256(events_bytes).hexdigest()
    if not isinstance(manifest, dict) or manifest.get("events_sha256") != events_digest:
        parser.error("Manifest object and events digest must match the supplied JSONL")
    from mcp_journeys.controlled import run_controlled_experiments

    try:
        events = [
            json.loads(line)
            for line in events_bytes.decode().splitlines()
            if line.strip()
        ]
        started = time.monotonic()
        print(
            "[controlled-v2] validation-only A/B/C/D diagnostics started",
            file=sys.stderr,
            flush=True,
        )
        report = run_controlled_experiments(events, manifest)
        if (
            report.get("test_evaluated") is not False
            or report.get("independent_confirmation") is not False
        ):
            raise ValueError(
                "Controlled diagnostics must be marked validation-only, not independent confirmation"
            )
        sources = sorted((root / "src/mcp_journeys").glob("*.py")) + [
            Path(__file__).resolve(),
            root / "scripts/train_evaluate_v2.py",
        ]
        report["elapsed_seconds"] = time.monotonic() - started
        report["provenance"] = {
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
        }
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        path = output / "report.json"
        _write_json(path, report)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "status": report["status"],
                "report_path": str(path),
                "test_evaluated": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    main()
