"""Offline controlled model comparisons; no acquisition or paper writes."""

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.semantic_tools import ROOT, digest, private_output, write_artifacts
from scripts.temporal_blocks import load_sources, safe_coverage, serialized

DESIGN = {
    "variants": [
        ["shapelet_logistic", True],
        ["shapelet_logistic", False],
        ["count_logistic", True],
        ["count_logistic", False],
        ["v1_margin", True],
        ["v1_margin", False],
        ["transitions", False],
    ],
    "checkpoint": 5,
    "m": 3,
    "C_grid": [0.1, 1.0, 10.0],
    "candidate_cap": 32,
    "shapelets_per_class": 4,
    "v1_reference_cap": 100,
    "min_validation_recall": 0.5,
    "threshold_rule": "score > threshold",
    "C_selection": "validation AP, zero-threshold balanced accuracy, smaller C",
    "threshold_selection": "validation precision subject to recall>=0.5; then higher recall; then higher finite threshold",
    "promotion_allowed": False,
}


def load_protocol(path):
    path = Path(path)
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    sidecar = path.with_suffix(".sha256").read_text().split()
    if not sidecar or sidecar[0] != checksum:
        raise ValueError("Protocol digest mismatch")
    protocol = json.loads(raw)
    if (
        not isinstance(protocol, dict)
        or type(protocol.get("schema_version")) is not int
        or protocol["schema_version"] != 1
        or protocol.get("design") != DESIGN
    ):
        raise ValueError("Unsupported protocol schema/design")
    for flag in [
        "future_acquisition_allowed",
        "scheduling_allowed",
        "paper_updates_allowed",
        "automatic_promotion_allowed",
        "old_results_modified",
    ]:
        if protocol.get(flag) is not False:
            raise ValueError("Unsupported protocol scope")
    return protocol, checksum


def runtime_hashes():
    paths = list((ROOT / "src/mcp_journeys").glob("*.py"))
    paths += [
        Path(__file__),
        ROOT / "scripts/semantic_tools.py",
        ROOT / "scripts/temporal_blocks.py",
    ]
    paths += [
        ROOT / p
        for p in ["pyproject.toml", "uv.lock", "requirements.txt", ".python-version"]
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def micro_decisions(rows):
    ids = [r["session_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate TEST prediction ownership")
    c = {
        name: sum(r["label"] == y and r["prediction"] == p for r in rows)
        for name, y, p in [("tp", 1, 1), ("fp", 0, 1), ("fn", 1, 0), ("tn", 0, 0)]
    }
    tp, fp, fn, tn = (c[k] for k in ["tp", "fp", "fn", "tn"])
    return {
        "n": len(rows),
        "positives": tp + fn,
        "confusion_counts": c,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "balanced_accuracy": ((tp / (tp + fn)) + (tn / (tn + fp))) / 2
        if tp + fn and tn + fp
        else None,
    }


def run(protocol_path, output):
    from mcp_journeys.comparison_models import (
        VARIANTS,
        evaluate_comparison,
        freeze_comparison,
    )
    from mcp_journeys.evaluation import build_examples
    from mcp_journeys.temporal_blocks import build_temporal_plan, merge_sources

    protocol, protocol_sha = load_protocol(protocol_path)
    if [list(v) for v in VARIANTS] != DESIGN["variants"]:
        raise ValueError("Model variants differ from declared design")
    base_path, plan_path = (
        ROOT / protocol[k] for k in ["base_protocol_file", "existing_plan_file"]
    )
    if (
        digest(base_path) != protocol["base_protocol_sha256"]
        or digest(plan_path) != protocol["existing_plan_sha256"]
    ):
        raise ValueError("Existing study identity mismatch")
    base = json.loads(base_path.read_text())
    if protocol["inputs"] != base["inputs"] or protocol["blocks"] != base["blocks"]:
        raise ValueError("Existing source/block design mismatch")
    sources, input_hashes = load_sources(protocol)
    events, universe, inventory = merge_sources(sources)
    plan = build_temporal_plan(events, universe, protocol["blocks"])
    master_sha = hashlib.sha256(serialized(events).encode()).hexdigest()
    for fold in plan["folds"]:
        fold["manifest"]["events_sha256"] = master_sha
    if master_sha != protocol["existing_master_sha256"] or plan != json.loads(
        plan_path.read_text()
    ):
        raise ValueError(
            "Rebuilt master/temporal ownership differs from existing study"
        )
    source_hashes = runtime_hashes()
    input_hashes.update(
        {
            str(base_path): protocol["base_protocol_sha256"],
            str(plan_path): protocol["existing_plan_sha256"],
        }
    )

    def guard():
        if digest(protocol_path) != protocol_sha or runtime_hashes() != source_hashes:
            raise ValueError("Protocol/runtime identity changed")
        if any(digest(p) != h for p, h in input_hashes.items()):
            raise ValueError("Input identity changed")

    common = {
        "protocol_sha256": protocol_sha,
        "source_sha256": source_hashes,
        "input_sha256": input_hashes.copy(),
        "source_exposure": protocol["primary_scope"],
        "automatic_promotion": False,
        "future_acquisition": False,
    }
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
    input_hashes[str(output / "merged-events.json")] = master_sha
    input_hashes[str(output / "plan.json")] = hashlib.sha256(
        serialized(plan).encode()
    ).hexdigest()
    summaries = {}
    collected = {}
    for family, timing in VARIANTS:
        key = family + ("__time" if timing else "__no_time")
        summaries[key] = {"family": family, "include_time": timing, "folds": []}
        collected[key] = {"zero": [], "tuned": []}
    for fold in plan["folds"]:
        frozen_paths = {}
        for family, timing in VARIANTS:
            guard()
            key = family + ("__time" if timing else "__no_time")
            timer = time.perf_counter()
            frozen = freeze_comparison(events, fold["manifest"], family, timing)
            if (
                frozen["test_evaluated"] is not False
                or frozen["family"] != family
                or frozen["include_time"] is not timing
            ):
                raise ValueError("Frozen scope differs from design")
            freeze_seconds = time.perf_counter() - timer
            folder = output / fold["fold_id"] / key
            selection_sha = hashlib.sha256(serialized(frozen).encode()).hexdigest()
            meta = common | {
                "fold_id": fold["fold_id"],
                "selection_sha256": selection_sha,
                "freeze_finished_at": datetime.now(UTC).isoformat(),
                "freeze_seconds": freeze_seconds,
            }
            guard()
            write_artifacts(
                folder / "freeze",
                {
                    "selection.json": frozen,
                    "manifest.json": fold["manifest"],
                    "provenance.json": meta,
                },
            )
            frozen_paths[key] = (folder, meta)
        members = set(fold["manifest"]["splits"]["test"]["session_ids"])
        expected, skipped = build_examples(
            [e for e in events if e.get("candidate_session_id") in members], 5
        )
        expected_ids = {r["session_id"] for r in expected}
        for key, (folder, meta) in frozen_paths.items():
            guard()
            if digest(folder / "freeze/selection.json") != meta["selection_sha256"]:
                raise ValueError("Selection byte identity mismatch")
            frozen = json.loads((folder / "freeze/selection.json").read_text())
            manifest = json.loads((folder / "freeze/manifest.json").read_text())
            if manifest != fold["manifest"]:
                raise ValueError("Serialized manifest mismatch")
            evaluate_started = datetime.now(UTC).isoformat()
            timer = time.perf_counter()
            report: dict[str, Any] = evaluate_comparison(frozen, events, manifest)
            evaluate_seconds = time.perf_counter() - timer
            for policy in ["zero", "tuned"]:
                rows = report["predictions_" + policy]
                ids = [r["session_id"] for r in rows]
                if len(ids) != len(set(ids)) or (rows and set(ids) != expected_ids):
                    raise ValueError("Variant/policy TEST cohort mismatch")
                collected[key][policy].extend(rows)
            if report["predictions_tuned"] and [
                (p["session_id"], p["label"], p["score"])
                for p in report["predictions_zero"]
            ] != [
                (p["session_id"], p["label"], p["score"])
                for p in report["predictions_tuned"]
            ]:
                raise ValueError("Threshold changed TEST scores/cohort")
            guard()
            write_artifacts(
                folder / "evaluate",
                {
                    "report.json": report,
                    "provenance.json": meta
                    | {
                        "evaluate_started_at": evaluate_started,
                        "evaluate_seconds": evaluate_seconds,
                    },
                },
            )
            description = {
                "fold_id": fold["fold_id"],
                "test_block_name": fold["test_block_name"],
                "status": report["status"],
                "selected_C": frozen.get("selected_C"),
                "threshold_selection": frozen.get("threshold_selection"),
                "metrics_zero": report["metrics_zero"],
                "metrics_tuned": report["metrics_tuned"],
                "train_coverage": safe_coverage(frozen["coverage"]["train"]),
                "validation_coverage": safe_coverage(frozen["coverage"]["validation"]),
                "test_declared": len(members),
                "test_eligible": len(expected),
                "test_skipped": len(skipped),
                "freeze_seconds": meta["freeze_seconds"],
                "evaluate_seconds": evaluate_seconds,
                "selection_sha256": meta["selection_sha256"],
                "reason": report.get("reason"),
            }
            summaries[key]["folds"].append(description)
            print(
                json.dumps(
                    {
                        "fold": fold["fold_id"],
                        "variant": key,
                        "status": report["status"],
                        "n": len(report["predictions_zero"]),
                    }
                ),
                flush=True,
            )
    for key, summary in summaries.items():
        for policy in ["zero", "tuned"]:
            summary["micro_" + policy] = micro_decisions(collected[key][policy])
        available = [
            f["metrics_zero"]
            for f in summary["folds"]
            if f["metrics_zero"]
            and f["metrics_zero"].get("roc_auc") is not None
            and f["metrics_zero"].get("average_precision") is not None
        ]
        summary["macro_ranking"] = {
            "fold_count": len(available),
            **{
                metric: sum(m[metric] for m in available) / len(available)
                if available
                else None
                for metric in ["roc_auc", "average_precision"]
            },
        }
    summary = {
        "experiment_id": protocol["experiment_id"],
        "n_folds": len(plan["folds"]),
        "variants": summaries,
        "protocol_sha256": protocol_sha,
        "pooled_ranking_metrics": {"status": "not_computed"},
        "coverage": {
            "universe": len(universe),
            "assigned_test": len(plan["unique_test_session_ids"]),
            "purged": len(plan["purged_session_ids"]),
        },
        "automatic_promotion": False,
        "independent_confirmation": False,
    }
    guard()
    write_artifacts(output / "summary", {"report.json": summary})
    return json.loads((output / "summary/report.json").read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if sys.flags.optimize:
            raise ValueError("Optimized Python is unsupported")
        output = private_output(args.output_dir)
        load_protocol(args.protocol)
        summary = run(Path(args.protocol), output)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "status": "completed_retrospective_comparison",
                "folds": summary["n_folds"],
                "variants": len(summary["variants"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
