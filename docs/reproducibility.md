# Reproduce temporal evaluation and the matched comparison

These are executable **configuration steps**, not distributed datasets or research-plan files. Run from the Git repository root after `uv sync --locked`. You must already have authorized existing events and a compatible split manifest, as defined in [the input contract](input-format.md).

```sh
umask 077
export RUN=data/private/my-study
mkdir -p "$RUN"
```

Supply `$RUN/events.jsonl` and `$RUN/split-manifest.json` yourself. Do not substitute an empty, invented or leaked input to claim reproduction of the original study. All output paths below must be absent before their command runs.

## 1. Create a private temporal configuration

This example derives three blocks from your TRAIN/VALIDATION/TEST manifest, so it runs **one fold**. To execute seven folds, replace `blocks` with **nine predeclared observed blocks**, each with `name`, `from`, `to`, before sealing or scoring. Do not select boundaries based on held-out results. Different blocks or membership do not reproduce the original evaluation population.

```python
import hashlib
import json
import os
from pathlib import Path

run = Path(os.environ["RUN"]).resolve()
events = run / "events.jsonl"
manifest_path = run / "split-manifest.json"
manifest = json.loads(manifest_path.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert manifest["events_sha256"] == digest(events)

protocol = {
    "schema_version": 1,
    "experiment_id": "existing-data-temporal-evaluation",
    "primary_scope": "Existing user-supplied data; independent confirmation is not established",
    "future_acquisition_allowed": False,
    "scheduling_allowed": False,
    "paper_updates_allowed": False,
    "automatic_promotion_allowed": False,
    "old_results_modified": False,
    "inputs": [{
        "name": "authorized-existing-source",
        "events_file": str(events),
        "events_sha256": digest(events),
        "manifest_file": str(manifest_path),
        "manifest_sha256": digest(manifest_path),
    }],
    "blocks": [
        {"name": name, "from": manifest["splits"][name]["from"],
         "to": manifest["splits"][name]["to"]}
        for name in ["train", "validation", "test"]
    ],
    "model_config": {
        "checkpoint": 5, "m": 3, "candidate_cap": 32,
        "per_class": 4, "C_grid": [0.1, 1.0, 10.0],
    },
    "selection_criterion": {
        "partition": "validation",
        "primary_metric": "average_precision", "primary_direction": "maximize",
        "secondary_metric": "balanced_accuracy", "secondary_direction": "maximize",
        "tie_break": "smaller C",
    },
}
path = run / "temporal-protocol.json"
with path.open("x") as handle:
    handle.write(json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + "\n")
with path.with_suffix(".sha256").open("x") as handle:
    handle.write(digest(path) + "  " + path.name + "\n")
```

Execute the Python block using `uv run --locked python` in the same shell where `RUN` is exported, then run:

```sh
uv run --locked python -m scripts.temporal_blocks \
  --protocol "$RUN/temporal-protocol.json" --output-dir "$RUN/temporal"
```

This refits supervised shapelet/logistic models per expanding fold, freezes their selection before evaluating TEST, and records a majority control. Outputs include private `merged-events.json`, `plan.json`, per-fold `freeze/selection.json`, `evaluate/report.json` and `summary/report.json`.

`plan.json` is a **generated ownership manifest**, not a repository planning document. Its identity and the merged-event identity bind the next comparison to exactly the same source universe and folds. Keep all of these runtime artifacts private. No original protocol or original ownership file is included in the repository.

## 2. Bind the seven-variant comparison to that run

Run this Python block only after the temporal command completes successfully. It uses the retained runner's declared design; it does not change the design to improve a TEST outcome.

```python
import hashlib
import json
import os
from pathlib import Path

from scripts.model_comparison import DESIGN

run = Path(os.environ["RUN"]).resolve()
base_path = run / "temporal-protocol.json"
base = json.loads(base_path.read_text())
plan_path = run / "temporal/plan.json"
master_path = run / "temporal/merged-events.json"
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

protocol = {
    "schema_version": 1,
    "experiment_id": "existing-data-model-comparison",
    "primary_scope": "Retrospective comparison on the same already evaluated temporal blocks",
    "future_acquisition_allowed": False,
    "scheduling_allowed": False,
    "paper_updates_allowed": False,
    "automatic_promotion_allowed": False,
    "old_results_modified": False,
    "inputs": base["inputs"], "blocks": base["blocks"],
    "base_protocol_file": str(base_path),
    "base_protocol_sha256": digest(base_path),
    "existing_plan_file": str(plan_path),
    "existing_plan_sha256": digest(plan_path),
    "existing_master_sha256": digest(master_path),
    "design": DESIGN,
}
path = run / "comparison-protocol.json"
with path.open("x") as handle:
    handle.write(json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + "\n")
with path.with_suffix(".sha256").open("x") as handle:
    handle.write(digest(path) + "  " + path.name + "\n")
```

```sh
uv run --locked python -m scripts.model_comparison \
  --protocol "$RUN/comparison-protocol.json" --output-dir "$RUN/comparison"
```

On each fold, all seven variant states are frozen before any variant's TEST evaluation. Branches are:

- MP shapelet-distance logistic regression, with and without timing.
- Marginal tool/outcome-count logistic regression, with and without timing.
- V1-style nearest-reference class margin, with and without timing.
- First-order categorical Markov transitions, without timing.

The final design fixes `L=5`, `m=3`, shapelet candidate sources at 32/class, up to four shapes/class, V1 references at 100/class and logistic `C` grid `{0.1,1,10}`. VALIDATION selects `C` by AP, then zero-threshold balanced accuracy, then smaller `C`. The second decision policy maximizes VALIDATION precision at recall at least 0.50, breaking ties by recall and then higher finite threshold; decisions use strict `score > threshold`.

Per-variant folders contain `freeze/selection.json`, evaluation records and provenance. `summary/report.json` reports matched coverage, per-fold and macro ranking, and both micro decision policies. One example fold yields seven evaluations; nine blocks yield seven folds and 49 evaluations. No pooled AP/AUC across refitted score scales is calculated.

## Interpretation and reruns

- Different timing branches are refitted pipelines, not deletion of a feature from one already chosen model.
- AP/AUC are computed within folds; macro means are descriptive. Binary confusion counts may be added only across unique TEST candidates within one variant/policy, not across repeated variants or overlapping studies.
- A VALIDATION recall floor is not a TEST recall guarantee. Do not reinterpret balanced logistic scores or class margins as calibrated purchase probabilities.
- Original private frozen states cannot simply be reused in this filtered repository: source/file digests reflect the current delivery. Freeze new states from authorized inputs and preserve their provenance; do not bypass mismatches.
- Use a new `RUN` folder or new output names for a rerun. Do not delete input history, overwrite frozen outputs or reseal modified data to masquerade as an unchanged run.
- Running these steps on already inspected periods remains retrospective. Independent temporal confirmation requires separately justified untouched data, not another rerun.

Without operational inputs, use the synthetic end-to-end test documented in the README. It exercises real numerical and serialization code, not mocked model metrics, and removes its temporary input/output files afterward.
