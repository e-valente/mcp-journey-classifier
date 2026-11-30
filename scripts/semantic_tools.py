"""Offline semantic representation experiment; no acquisition or paper writes."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def private_output(path):
    path = Path(path).absolute()
    private = (ROOT / "data/private").resolve()
    if not path.resolve().is_relative_to(private) or path.resolve() == private:
        raise ValueError("Output must remain under data/private")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Output symlinks are forbidden")
    if path.exists():
        raise ValueError("Output directory already exists")
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path / "guard.json")], cwd=ROOT
    )
    if ignored.returncode != 0:
        raise ValueError("Output must be Git-ignored under data/private")
    return path


def runtime_hashes():
    files = sorted((ROOT / "src/mcp_journeys").glob("*.py"))
    files += [Path(__file__).resolve(), ROOT / "pyproject.toml", ROOT / "uv.lock"]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def write_artifacts(output, artifacts):
    private = ROOT / "data/private"
    parent = private
    for component in output.parent.relative_to(private).parts:
        parent = parent / component
        parent.mkdir(mode=0o700, exist_ok=True)
        parent.chmod(0o700)
    output.mkdir(mode=0o700)
    output.chmod(0o700)
    for name, value in artifacts.items():
        path = output / name
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        if json.loads(path.read_text()) != value:
            raise RuntimeError("Written artifact read-back mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "evaluate"):
        child = commands.add_parser(command)
        child.add_argument("--events", type=Path, required=True)
        child.add_argument("--split-manifest", type=Path, required=True)
        child.add_argument("--output-dir", type=Path, required=True)
        if command == "evaluate":
            child.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        output = private_output(args.output_dir)
        event_bytes = args.events.read_bytes()
        manifest_bytes = args.split_manifest.read_bytes()
        manifest = json.loads(manifest_bytes)
        if not isinstance(manifest, dict):
            raise ValueError("Split manifest must be an object")
        event_hash = hashlib.sha256(event_bytes).hexdigest()
        if manifest.get("events_sha256") != event_hash:
            raise ValueError("Event/manifest digest mismatch")
        events = [json.loads(line) for line in event_bytes.splitlines() if line.strip()]
        sources = runtime_hashes()
        provenance = {
            "created_at": datetime.now(UTC).isoformat(),
            "events_path": str(args.events),
            "events_sha256": event_hash,
            "manifest_path": str(args.split_manifest),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "source_sha256": sources,
            "python": platform.python_version(),
            "exposure": "Previously collected study data; retrospective exploratory analysis, not independent confirmation",
            "future_acquisition": False,
            "paper_modified": False,
            "promotion_allowed": False,
        }
        from mcp_journeys.semantic_experiment import (
            evaluate_semantic_selection,
            freeze_semantic_experiment,
        )

        if args.command == "freeze":
            result = freeze_semantic_experiment(events, manifest)
            serialized = (
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            provenance["selection_sha256"] = hashlib.sha256(
                serialized.encode()
            ).hexdigest()
            artifacts = {"selection.json": result, "provenance.json": provenance}
        else:
            frozen_provenance = json.loads(
                args.selection.with_name("provenance.json").read_text()
            )
            if digest(args.selection) != frozen_provenance.get("selection_sha256"):
                raise ValueError("Frozen selection digest mismatch")
            if sources != frozen_provenance.get("source_sha256"):
                raise ValueError("Frozen runtime source hashes changed")
            selection = json.loads(args.selection.read_text())
            result = evaluate_semantic_selection(selection, events, manifest)
            provenance["selection_sha256"] = digest(args.selection)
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
                "selected_variant": result.get("selected_variant"),
                "output_dir": str(output),
                "future_acquisition": False,
                "promotion_allowed": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
