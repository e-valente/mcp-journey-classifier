# MCP Journey Classifier

Experimental classification of AI-agent-mediated shopping journeys from event-indexed MCP tool-call sequences, using STUMPY Matrix Profile primitives and simple supervised baselines.

Course project: *Aprendizado de Máquina para Séries Temporais*, ICMC/USP, Prof. Diego Furtado Silva. Authors: Emanuel Valente and Lucas de Souza Marques.

## Purpose and delivery scope

Can the first eligible tool calls identify a potentially converting journey? The study starts with local nearest-reference matching, progresses to semantic representations and supervised shapelet-distance features, and compares them with count-feature logistic regression and a categorical Markov model.

This delivery contains scientific Python modules, offline experiment entry points, synthetic tests, locked environment files and reproducibility documentation. It contains **no dataset**, customer records, trained models, predictions, original data-bound protocols, research plans/history, collection clients, paper/presentation assets or editorial/operational helper scripts. `scripts/` contains experiment runners, not acquisition tools.

## What can be reproduced

The original operational dataset and candidate-membership manifests cannot be redistributed. **The original numerical results cannot be reproduced from this repository alone.**

You can reproduce algorithm behavior and complete CLI execution on generated synthetic test fixtures, without credentials, or run the same procedures on your own authorized, compatible events and temporal manifests. Synthetic checks do not measure real predictive performance. Different inputs or temporal boundaries define a new evaluation and need not reproduce the study's metrics. Nothing here acquires data or schedules collection.

## Target and sequence representation

- Label 1: an exactly named successful `submitOrder` occurs in available candidate history.
- Label 0: no such event was observed. It can include browsing, testing, attacking, incomplete observation or purchase through another channel such as the mobile app, not verified lack of intent/purchase.
- Input: first `L` eligible calls, normally `L=5`; `submitOrder` and `trackOrder` are excluded. For positives, predictors must end before the first observed successful submission. Insufficient context is skipped, not padded.
- Calls are event-indexed, not regularly resampled. Tools/outcomes use categorical channels; optional timing uses TRAIN-fitted log gaps.
- A candidate key is not proven to identify one user, cart or intent. No fixed future prediction horizon or calibrated purchase probability is established.

Multichannel matching combines squared per-channel non-normalized MASS distances **at the same reference offset**, takes their square root, then minimizes over valid windows. Reference sessions remain separate arrays. This is AB-join-style reference matching, not a direct invocation of MSTUMP or an anomaly detector.

## Install and validate

Requirements: Git checkout, uv, Python 3.12 and a CPU supported by the locked NumPy/Numba/STUMPY dependencies. `.python-version` and `uv.lock` record the environment.

From the repository root:

```sh
uv sync --locked
mkdir -p data/private
uv run --locked pytest -q
uv run --locked ruff check src scripts tests
uv run --locked ruff format --check src scripts tests
```

Use `pyproject.toml` and `uv.lock` for installation. The legacy minimal `requirements.txt` remains because runtime provenance hashes that file; it is not the complete modeling environment. First STUMPY calls may compile Numba kernels.

`data/private/` is empty initially and Git-ignored. CLI tests need this directory, generate synthetic records inside temporary subdirectories and remove those subdirectories afterward. No dataset file is distributed.

### Execute all seven variants without operational data

```sh
uv run --locked pytest -q tests/test_model_comparison_cli.py::test_synthetic_all_variants_same_cohort_two_policies_and_saved_states
```

This runs seven variants on one tiny synthetic temporal fold and checks matched TEST membership, two threshold policies, frozen-state read-back and private output permissions. It is not the original seven-fold benchmark. The full suite also checks aligned distances, leakage constraints, train-only fitting, serialization and failure modes.

## Run experiments on your own inputs

Follow [the input contract](docs/input-format.md), then provide your own normalized events and manifest:

```sh
export RUN=data/private/my-study
mkdir -p "$RUN"
# Supply your own events.jsonl and split-manifest.json inside "$RUN".
```

### Nearest-reference Matrix Profile

```sh
uv run --locked python -m scripts.train_evaluate \
  --events "$RUN/events.jsonl" \
  --split-manifest "$RUN/split-manifest.json" \
  --output-dir "$RUN/v1" \
  --checkpoint 5 --m-grid 3 5 --reference-cap 100
```

This compares categorical/time-inclusive branches, selects local length on validation and reports held-out metrics. Omitting the manifest yields a readiness-only unavailable result, not a fabricated or random split.

### Supervised MP shapelets with logistic regression

```sh
uv run --locked python -m scripts.shapelet_tools freeze \
  --events "$RUN/events.jsonl" \
  --split-manifest "$RUN/split-manifest.json" \
  --output-dir "$RUN/shapelets-freeze"

uv run --locked python -m scripts.shapelet_tools evaluate \
  --events "$RUN/events.jsonl" \
  --split-manifest "$RUN/split-manifest.json" \
  --selection "$RUN/shapelets-freeze/selection.json" \
  --output-dir "$RUN/shapelets-test"
```

TRAIN supplies the encoder, shapelet bank, scaling and classifier fits. VALIDATION selects `C` from `{0.1, 1, 10}`; TEST is evaluated after frozen-state read-back, without retuning.

### Temporal validation and matched seven-variant comparison

[Reproducibility instructions](docs/reproducibility.md) contain executable configuration steps, followed by:

```sh
uv run --locked python -m scripts.temporal_blocks \
  --protocol "$RUN/temporal-protocol.json" --output-dir "$RUN/temporal"

# Create the comparison protocol as documented, after the temporal run.
uv run --locked python -m scripts.model_comparison \
  --protocol "$RUN/comparison-protocol.json" --output-dir "$RUN/comparison"
```

No original research-plan file is needed or distributed. A runtime ownership manifest named `plan.json` is generated privately to bind fold membership; it is not a published planning history.

The seven branches are MP-shapelet/logistic, count/logistic and V1-style margin with/without time, plus categorical Markov without time. Ranking is reported per fold and as descriptive macro means; decisions can be micro-aggregated over unique TEST candidates. A separate VALIDATION-selected threshold maximizes precision subject to recall at least 0.50, not a TEST guarantee or business policy.

## Experiment entry points

| Runner | Purpose |
| --- | --- |
| `scripts.train_evaluate` | Original categorical/time MP matching and majority control |
| `scripts.train_evaluate_v2` | Validation-only joint selection, then frozen TEST evaluation |
| `scripts.controlled_v2` | Validation-only local-window/history/reference/threshold diagnostics |
| `scripts.confirm_v2` | Offline frozen-state and temporal diagnostics; no collection |
| `scripts.semantic_tools` | Freeze/evaluate semantic representations on causal prefixes |
| `scripts.shapelet_tools` | Freeze/evaluate MP shapelet-distance logistic regression |
| `scripts.temporal_blocks` | Expanding-history temporal refits and aggregation |
| `scripts.model_comparison` | Matched model, timing and decision-threshold comparisons |

Use `uv run --locked python -m scripts.<runner> --help` for exact arguments. [Additional commands and semantics](docs/experiments.md) cover the remaining experiments.

## Outputs and interpretation

Choose a **new** output directory for each run. Advanced runners require Git-ignored `data/private/` outputs and refuse overwrite; some also reject symlinks. Keep input/source digests, frozen selections, predictions and reports private. Do not use `python -O` or `PYTHONOPTIMIZE` for the comparison: optimized execution is refused.

Missing classes or insufficient context may make metrics unavailable. Validation selection is not independent evaluation; retrospective periods do not become independent confirmation because chronological splits are enforced. Strong simple baselines and negative MP results are valid findings. Further target/coverage validation and independent temporal evidence are required before operational use.

## Layout

```text
src/mcp_journeys/   Scientific algorithms and evaluation
scripts/           Offline experiment entry points only
tests/             Synthetic unit and installed-CLI tests
docs/              Input contract and reproducibility
pyproject.toml     Package and development dependencies
uv.lock            Locked environment
```

Private inputs and generated artifacts are excluded by `.gitignore`. This is a safety boundary, not permission to publish pseudonymized records.
