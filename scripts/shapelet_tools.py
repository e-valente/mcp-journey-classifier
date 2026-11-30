"""Offline MP shapelet/logistic experiment; no collection or paper writes."""

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

from scripts.semantic_tools import ROOT, digest, private_output, write_artifacts


def runtime_hashes():
    files = sorted((ROOT / "src/mcp_journeys").glob("*.py"))
    files += [
        Path(__file__).resolve(),
        ROOT / "scripts/semantic_tools.py",
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
        ROOT / ".python-version",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "evaluate"):
        child = commands.add_parser(command)
        child.add_argument("--events", required=True)
        child.add_argument("--split-manifest", required=True)
        child.add_argument("--output-dir", required=True)
        if command == "evaluate":
            child.add_argument("--selection", required=True)
    args = parser.parse_args(argv)
    try:
        output = private_output(args.output_dir)
        event_bytes = Path(args.events).read_bytes()
        manifest_bytes = Path(args.split_manifest).read_bytes()
        manifest = json.loads(manifest_bytes)
        if not isinstance(manifest, dict):
            raise ValueError("Split manifest must be an object")
        event_hash = hashlib.sha256(event_bytes).hexdigest()
        if manifest.get("events_sha256") != event_hash:
            raise ValueError("Event/manifest digest mismatch")
        sources = runtime_hashes()
        provenance = {
            "created_at": datetime.now(UTC).isoformat(),
            "events_path": str(args.events),
            "events_sha256": event_hash,
            "manifest_path": str(args.split_manifest),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "source_sha256": sources,
            "python": platform.python_version(),
            "exposure": "Previously collected and exposed data; retrospective exploratory analysis, not independent confirmation",
            "future_acquisition": False,
            "paper_modified": False,
            "promotion_allowed": False,
        }
        events = [json.loads(line) for line in event_bytes.splitlines() if line.strip()]
        from mcp_journeys.shapelet_experiment import (
            evaluate_shapelet_selection,
            freeze_shapelet_experiment,
        )

        if args.command == "freeze":
            result = freeze_shapelet_experiment(events, manifest)
            serialized = (
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            provenance["selection_sha256"] = hashlib.sha256(
                serialized.encode()
            ).hexdigest()
            artifacts = {"selection.json": result, "provenance.json": provenance}
        else:
            selection = Path(args.selection)
            frozen_provenance = json.loads(
                selection.with_name("provenance.json").read_text()
            )
            if digest(selection) != frozen_provenance.get("selection_sha256"):
                raise ValueError("Frozen selection digest mismatch")
            if sources != frozen_provenance.get("source_sha256"):
                raise ValueError("Frozen runtime source hashes changed")
            result = evaluate_shapelet_selection(
                json.loads(selection.read_text()), events, manifest
            )
            provenance["selection_sha256"] = digest(selection)
            artifacts = {"report.json": result, "provenance.json": provenance}
        if runtime_hashes() != sources:
            raise ValueError("Runtime source changed during execution")
        write_artifacts(output, artifacts)
        if (
            args.command == "freeze"
            and digest(output / "selection.json") != provenance["selection_sha256"]
        ):
            raise RuntimeError("Frozen selection byte digest mismatch")
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "status": result.get("status"),
                "selected_C": result.get("selected_C"),
                "output_dir": str(output),
                "future_acquisition": False,
                "promotion_allowed": False,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
