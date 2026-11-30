"""Offline expanding-block evaluation; no acquisition or paper changes."""

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.semantic_tools import ROOT, digest, private_output, write_artifacts


def serialized(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def runtime_hashes():
    files = sorted((ROOT / "src/mcp_journeys").glob("*.py"))
    files += [Path(__file__).resolve(), ROOT / "scripts/semantic_tools.py"]
    files += [
        ROOT / p
        for p in ["pyproject.toml", "uv.lock", "requirements.txt", ".python-version"]
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def load_protocol(path):
    path = Path(path)
    raw = path.read_bytes()
    sidecar = path.with_suffix(".sha256").read_text().split()
    checksum = hashlib.sha256(raw).hexdigest()
    if not sidecar or sidecar[0] != checksum:
        raise ValueError("Protocol digest mismatch")
    protocol = json.loads(raw)
    if (
        not isinstance(protocol, dict)
        or type(protocol.get("schema_version")) is not int
        or protocol["schema_version"] != 1
    ):
        raise ValueError("Unsupported protocol schema")
    for flag in [
        "future_acquisition_allowed",
        "scheduling_allowed",
        "paper_updates_allowed",
        "automatic_promotion_allowed",
        "old_results_modified",
    ]:
        if protocol.get(flag) is not False:
            raise ValueError("Unsupported protocol scope flags")
    if not isinstance(protocol.get("inputs"), list) or not protocol["inputs"]:
        raise ValueError("Protocol requires existing input sources")
    from mcp_journeys.shapelet_experiment import _config, _criterion

    if protocol.get("selection_criterion") != _criterion():
        raise ValueError("Unsupported protocol selection criterion")
    if _config(protocol.get("model_config")) != protocol.get("model_config"):
        raise ValueError("Protocol model configuration must be complete")
    return protocol, checksum


def load_sources(protocol):
    sources, hashes = [], {}
    for entry in protocol["inputs"]:
        ep, mp = ROOT / entry["events_file"], ROOT / entry["manifest_file"]
        event_bytes, manifest_bytes = ep.read_bytes(), mp.read_bytes()
        eh, mh = (
            hashlib.sha256(event_bytes).hexdigest(),
            hashlib.sha256(manifest_bytes).hexdigest(),
        )
        if eh != entry["events_sha256"] or mh != entry["manifest_sha256"]:
            raise ValueError("Declared input digest mismatch")
        manifest = json.loads(manifest_bytes)
        if not isinstance(manifest, dict) or manifest.get("events_sha256") != eh:
            raise ValueError("Event/manifest digest mismatch")
        events = [json.loads(line) for line in event_bytes.splitlines() if line.strip()]
        sources.append({"events": events, "manifest": manifest})
        hashes[str(ep)] = eh
        hashes[str(mp)] = mh
    return sources, hashes


def identity_guard(protocol_path, protocol_sha, source_hashes, input_hashes):
    if digest(protocol_path) != protocol_sha or runtime_hashes() != source_hashes:
        raise ValueError("Protocol/runtime identity changed during execution")
    if any(digest(path) != expected for path, expected in input_hashes.items()):
        raise ValueError("Input identity changed during execution")


def safe_coverage(coverage):
    return {
        k: v for k, v in coverage.items() if k not in {"session_ids", "skipped"}
    } | {"skipped_candidates": len(coverage["skipped"])}


def run_fold(root, fold, events, protocol, common, guard):
    from mcp_journeys.evaluation import build_examples
    from mcp_journeys.semantic_experiment import _coverage
    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )
    from mcp_journeys.v2 import _metrics

    guard()
    manifest = fold["manifest"]
    started = datetime.now(UTC).isoformat()
    timer = time.perf_counter()
    frozen: dict[str, Any] = freeze_shapelet_experiment(
        events, manifest, protocol["model_config"]
    )
    freeze_seconds = time.perf_counter() - timer
    if (
        frozen["test_evaluated"] is not False
        or frozen["config"] != protocol["model_config"]
        or frozen["selection_criterion"] != protocol["selection_criterion"]
    ):
        raise ValueError("Frozen model differs from the declared protocol")
    selection_sha = hashlib.sha256(serialized(frozen).encode()).hexdigest()
    freeze_meta = common | {
        "fold_id": fold["fold_id"],
        "selection_sha256": selection_sha,
        "freeze_started_at": started,
        "freeze_finished_at": datetime.now(UTC).isoformat(),
        "freeze_seconds": freeze_seconds,
    }
    freeze_dir = root / fold["fold_id"] / "freeze"
    guard()
    write_artifacts(
        freeze_dir,
        {
            "selection.json": frozen,
            "manifest.json": manifest,
            "provenance.json": freeze_meta,
        },
    )
    if digest(freeze_dir / "selection.json") != selection_sha:
        raise ValueError("Frozen selection byte identity mismatch")
    restored = json.loads((freeze_dir / "selection.json").read_text())
    saved_manifest = json.loads((freeze_dir / "manifest.json").read_text())
    evaluate_started = datetime.now(UTC).isoformat()
    timer = time.perf_counter()
    evaluation: dict[str, Any] = evaluate_shapelet_selection(
        restored, events, saved_manifest
    )
    evaluate_seconds = time.perf_counter() - timer
    # TEST labels/eligibility are constructed only after the frozen bytes exist.
    members = set(saved_manifest["splits"]["test"]["session_ids"])
    test, skipped = build_examples(
        [e for e in events if e.get("candidate_session_id") in members],
        protocol["model_config"]["checkpoint"],
    )
    coverage = _coverage(test, members, skipped)
    if evaluation["test_evaluated"] and evaluation["coverage"] != coverage:
        raise ValueError("Restored TEST coverage mismatch")
    train_counts = frozen["coverage"]["train"]["class_counts"]
    n_train = sum(train_counts.values())
    constant = int(train_counts.get("1", 0) > train_counts.get("0", 0))
    prior = train_counts.get("1", 0) / n_train if n_train else 0.0
    baseline_predictions = (
        [
            {
                "session_id": row["session_id"],
                "label": row["label"],
                "checkpoint_timestamp": row["checkpoint_timestamp"],
                "score": prior - 0.5,
                "prediction": constant,
            }
            for row in test
        ]
        if n_train
        else []
    )
    baseline = {
        "kind": "training_majority_constant",
        "constant_prediction": constant if n_train else None,
        "training_positive_fraction": prior if n_train else None,
        "predictions": baseline_predictions,
        "metrics": _metrics(baseline_predictions),
        "not_model_prediction_substitute": True,
    }
    evaluate_meta = common | {
        "fold_id": fold["fold_id"],
        "selection_sha256": selection_sha,
        "evaluate_started_at": evaluate_started,
        "evaluate_finished_at": datetime.now(UTC).isoformat(),
        "evaluate_seconds": evaluate_seconds,
    }
    evaluate_dir = root / fold["fold_id"] / "evaluate"
    guard()
    write_artifacts(
        evaluate_dir,
        {
            "report.json": evaluation,
            "coverage.json": coverage,
            "baseline.json": baseline,
            "provenance.json": evaluate_meta,
        },
    )
    result = {
        "fold_id": fold["fold_id"],
        "manifest": saved_manifest,
        "evaluation": json.loads((evaluate_dir / "report.json").read_text()),
    }
    description = {
        "fold_id": fold["fold_id"],
        "test_block_name": fold["test_block_name"],
        "windows": {
            s: {k: p[k] for k in ["from", "to"]}
            for s, p in saved_manifest["splits"].items()
        },
        "status": evaluation["status"],
        "reason": evaluation.get("reason"),
        "test_evaluated": evaluation["test_evaluated"],
        "selected_C": frozen["selected_C"],
        "train_coverage": safe_coverage(frozen["coverage"]["train"]),
        "validation_coverage": safe_coverage(frozen["coverage"]["validation"]),
        "test_coverage": safe_coverage(coverage),
        "metrics": evaluation["metrics"],
        "baseline_metrics": baseline["metrics"],
        "selection_sha256": selection_sha,
        "freeze_seconds": freeze_seconds,
        "evaluate_seconds": evaluate_seconds,
    }
    print(
        json.dumps(
            {
                "fold_id": fold["fold_id"],
                "status": evaluation["status"],
                "test_evaluated": evaluation["test_evaluated"],
                "selected_C": frozen["selected_C"],
                "scored_candidates": len(evaluation["predictions"]),
            }
        ),
        flush=True,
    )
    return result, description


def run(protocol_path, output):
    protocol, protocol_sha = load_protocol(protocol_path)
    raw_sources, input_hashes = load_sources(protocol)
    sources = runtime_hashes()
    from mcp_journeys.temporal_blocks import (
        build_temporal_plan,
        merge_sources,
        summarize_fold_evaluations,
    )

    events, universe, inventory = merge_sources(raw_sources)
    plan = build_temporal_plan(events, universe, protocol["blocks"])
    master_sha = hashlib.sha256(serialized(events).encode()).hexdigest()
    for fold in plan["folds"]:
        fold["manifest"]["events_sha256"] = master_sha
    common = {
        "protocol_sha256": protocol_sha,
        "master_events_sha256": master_sha,
        "source_sha256": sources,
        "input_sha256": dict(input_hashes),
        "python": platform.python_version(),
        "exposure": protocol["primary_scope"],
        "future_acquisition": False,
        "paper_modified": False,
        "automatic_promotion": False,
    }

    def guard():
        identity_guard(protocol_path, protocol_sha, sources, input_hashes)

    guard()
    write_artifacts(
        output,
        {
            "merged-events.json": events,
            "plan.json": plan,
            "protocol.json": protocol,
            "provenance.json": common | {"inventory": inventory},
        },
    )
    input_hashes.update(
        {
            str(output / "merged-events.json"): master_sha,
            str(output / "plan.json"): hashlib.sha256(
                serialized(plan).encode()
            ).hexdigest(),
            str(output / "protocol.json"): hashlib.sha256(
                serialized(protocol).encode()
            ).hexdigest(),
        }
    )
    guard()
    if digest(output / "merged-events.json") != master_sha:
        raise ValueError("Merged master byte identity mismatch")
    events = json.loads((output / "merged-events.json").read_text())
    plan = json.loads((output / "plan.json").read_text())
    results, descriptions = [], []
    for fold in plan["folds"]:
        result, description = run_fold(output, fold, events, protocol, common, guard)
        results.append(result)
        descriptions.append(description)
    summary = summarize_fold_evaluations(results)
    eligible = sum(f["test_coverage"]["eligible_sessions"] for f in descriptions)
    scored = summary["decision_metrics"]["n"]
    if scored > eligible:
        raise ValueError("Scored candidates exceed eligible TEST population")
    summary.update(
        {
            "schema_version": 1,
            "experiment_id": protocol["experiment_id"],
            "protocol_sha256": protocol_sha,
            "model_config": protocol["model_config"],
            "folds": descriptions,
            "source_exposure": protocol["primary_scope"],
            "automatic_promotion": False,
            "coverage": {
                "universe_candidates": len(universe),
                "retained_block_candidates": sum(
                    len(b["session_ids"]) for b in plan["blocks"]
                ),
                "purged_candidates": len(plan["purged_session_ids"]),
                "outside_candidates": len(plan["outside_session_ids"]),
                "warmup_candidates": len(plan["warmup_session_ids"]),
                "initial_validation_candidates": len(
                    plan["initial_validation_session_ids"]
                ),
                "planned_test_candidates": len(plan["unique_test_session_ids"]),
                "eligible_test_candidates": eligible,
                "scored_test_candidates": scored,
                "ineligible_test_candidates": sum(
                    f["test_coverage"]["skipped_candidates"] for f in descriptions
                ),
                "eligible_but_unscored_candidates": eligible - scored,
            },
        }
    )
    guard()
    write_artifacts(
        output / "summary",
        {
            "report.json": summary,
            "fold-index.json": [
                {
                    "fold_id": f["fold_id"],
                    "freeze": f["fold_id"] + "/freeze/selection.json",
                    "evaluation": f["fold_id"] + "/evaluate/report.json",
                }
                for f in plan["folds"]
            ],
        },
    )
    return json.loads((output / "summary/report.json").read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        output = private_output(args.output_dir)
        summary = run(Path(args.protocol), output)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "status": "completed_retrospective_temporal_blocks",
                "folds": summary["n_folds"],
                "scored_candidates": summary["decision_metrics"]["n"],
                "output_dir": str(output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
