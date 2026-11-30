"""Run a private observational evaluation; never fabricate missing historical splits."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

from mcp_journeys.evaluation import run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        required=True,
        type=Path,
        help="Normalized combined JSONL (all manifest partitions)",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        help="Chronological, candidate-session-disjoint manifest; omit for readiness only",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="New private output directory (refuses overwrite)",
    )
    parser.add_argument("--checkpoint", type=int, default=5)
    parser.add_argument("--m-grid", type=int, nargs="+", default=[3, 5])
    parser.add_argument(
        "--reference-cap",
        type=int,
        default=100,
        help="Earliest training prefixes per class, reproducible cap",
    )
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(
            "Output directory already exists; choose a fresh private directory"
        )
    events_bytes = args.events.read_bytes()
    events = [
        json.loads(line) for line in events_bytes.decode().splitlines() if line.strip()
    ]
    manifest_bytes = args.split_manifest.read_bytes() if args.split_manifest else None
    manifest = json.loads(manifest_bytes) if manifest_bytes else None
    try:
        report = run_experiment(
            events, manifest, args.checkpoint, tuple(args.m_grid), args.reference_cap
        )
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    report["provenance"] = {
        "events_path": str(args.events),
        "events_sha256": hashlib.sha256(events_bytes).hexdigest(),
        "split_manifest_path": str(args.split_manifest)
        if args.split_manifest
        else None,
        "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()
        if manifest_bytes
        else None,
        "python": platform.python_version(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "stumpy", "scikit-learn")
        },
    }
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output_dir.mkdir(parents=True, mode=0o700)
    args.output_dir.chmod(0o700)
    report_path = args.output_dir / "report.json"
    fd = os.open(report_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(serialized)
    # Read-back is intentional: verify the exact delivered artifact, not only the write call.
    written = json.loads(report_path.read_text())
    if written != report:
        raise RuntimeError("Report read-back verification failed")
    print(
        json.dumps(
            {
                "status": written["status"],
                "reason": written.get("reason"),
                "readiness": written["readiness"],
                "report_path": str(report_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
