# Experiment entry points and semantics

Run all commands from the Git repository root after installing the locked environment. `RUN` denotes a private folder containing your authorized `events.jsonl` and `split-manifest.json`. Every output directory must be new. These commands do not collect records, contact observability services or schedule future jobs.

The procedures reproduce algorithms on compatible inputs, not the original private evaluation population. Selection metrics on VALIDATION must never be presented as unseen performance.

## V1: nearest-class Matrix Profile matching

Use the command in the README. It compares categorical-only and timing-inclusive channels, selects local `m` on validation and includes a TRAIN-majority control. `L` counts predictor calls and `m` counts local-window calls, not elapsed minutes. References are separate TRAIN candidates, with an earliest-per-class cap.

Class margin is `mean(P0) - mean(P1)`; positive scores predict observed conversion, zero ties predict zero. The score is not a calibrated probability.

## V2: joint selection and frozen evaluation

```sh
uv run --locked python -m scripts.train_evaluate_v2 \
  --events "$RUN/events.jsonl" --split-manifest "$RUN/split-manifest.json" \
  --output-dir "$RUN/v2" \
  --checkpoints 5 10 20 --m-grid 3 5 --reference-cap 100 --min-recall 0.5
```

The runner selects history/local-window/reference/threshold settings on validation, serializes the selected state, reads it back and evaluates TEST. It requires matching input/manifest digests. Joint changes compare whole pipelines, not isolated effects. Common-cohort selection may become unavailable when longer prefixes or class support are missing; do not silently change the common population to rescue a result.

## Controlled validation diagnostics

```sh
uv run --locked python -m scripts.controlled_v2 \
  --events "$RUN/events.jsonl" --split-manifest "$RUN/split-manifest.json" \
  --output-dir "$RUN/controlled"
```

A changes local length; B changes query history with fixed reference arrays; C changes reference selection at fixed budget; D changes the decision threshold over saved scores. These are validation-only diagnostics, not an additional held-out evaluation. The fixed study grids require sufficiently long prefixes, including 20-call context; small inputs may yield unavailable branches.

## Semantic representation comparison

```sh
uv run --locked python -m scripts.semantic_tools freeze \
  --events "$RUN/events.jsonl" --split-manifest "$RUN/split-manifest.json" \
  --output-dir "$RUN/semantic-freeze"

uv run --locked python -m scripts.semantic_tools evaluate \
  --events "$RUN/events.jsonl" --split-manifest "$RUN/split-manifest.json" \
  --selection "$RUN/semantic-freeze/selection.json" \
  --output-dir "$RUN/semantic-test"
```

Exact tool identity is retained while taxonomy/role and causal behavior features alter distance geometry over the same observed prefix. They do not add external customer information or prove current cart state. The validation-selected representation remains frozen even if a different branch later looks better on TEST.

## Supervised MP shapelets

Use the two-phase commands in the README. Candidate subsequences come from TRAIN; the entire source candidate is excluded from same-class discovery neighbors. Candidate sources are capped at 32/class; the reference pool is separate; up to four exact-content-deduplicated shapes/class become minimum-distance features. TRAIN scaling and balanced L2 logistic regression precede validation-only `C` selection.

Ordinary classifier-fitting features may match the TRAIN-derived bank: that is supervised fitting, not independent performance. Failure to find adequate class support is not permission to replace the bank using TEST.

## Temporal refits and seven-variant comparison

[The reproduction guide](reproducibility.md) creates private configurations directly from your input files and binds the comparison to identical source/block ownership. No original plan/config files are distributed.

Each fold uses preceding history for TRAIN, the preceding block for validation and the next block for TEST. Keep unique TEST ownership within each variant. Earlier TEST may enter later fitting history; folds are dependent. Compare matched populations and report skipped/eligible counts.

Ranking metrics are per-fold AP/AUC and descriptive unweighted macro means. Operating decisions are micro-aggregated over unique candidates per variant/policy. Do not pool refitted logits for global AP/AUC or count multiple variants as independent observations. Threshold tuning changes decisions, not saved scores or ranking metrics.

## Optional fixed frozen-state comparison

The retained `scripts.confirm_v2`/`mcp_journeys.confirmation` path preserves a specialized frozen-comparison experiment rather than a generic data collector. Its public API retains the historical lower-bound guard `FRESH_START = 2026-11-29T15:00:00Z`, fixed-model choices and common eligibility across 5/10/20-call histories. It is not required for the main temporal/model-comparison procedure. Do not remove the guard to imply original-protocol confirmation on an incompatible cohort.

With separately prepared compatible events and manifest:

```sh
uv run --locked python -m scripts.confirm_v2 freeze \
  --events "$RUN/confirmation-events.jsonl" \
  --split-manifest "$RUN/confirmation-manifest.json" \
  --output-dir "$RUN/confirmation-freeze"

uv run --locked python -m scripts.confirm_v2 evaluate \
  --events "$RUN/confirmation-events.jsonl" \
  --split-manifest "$RUN/confirmation-manifest.json" \
  --selection "$RUN/confirmation-freeze/selection.json" \
  --output-dir "$RUN/confirmation-test"
```

The `freeze` subcommand optionally accepts `--v1-report` and `--temporal`; consult `--help` for the exact interface. Runtime train membership/content and frozen-state identities must match. A timestamp guard alone does not establish genuinely untouched data, independent confirmation or promotion. Synthetic tests qualify this code path without accessing real records.

## Artifacts and unavailable results

Reports can contain candidate IDs, selected reference membership and individual predictions. Keep them private even when pseudonymized. Preserve the complete input/source hashes and the adjacent freeze provenance required for read-back evaluation. Editing source/config/input bytes between phases is expected to fail provenance checks.

Some routines return a structured unavailable status for empty/single-class partitions or insufficient history. Inspect status, eligibility and class counts before interpreting metrics. Do not relabel observational zeros, widen a held-out window or use test outcomes to choose a more favorable configuration.
