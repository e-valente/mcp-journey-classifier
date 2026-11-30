# Private input contract

No input data, original membership manifest or trained state is included in this repository. Supply authorized existing data yourself; the repository has no acquisition client.

## Events

Provide a UTF-8 JSONL file: one normalized event object per line, not a JSON array. The modeling path consumes:

| Field | Contract |
| --- | --- |
| `event_id` | Stable unique string for one canonical tool call; duplicate IDs are rejected by manifest validation |
| `candidate_session_id` | Stable pseudonymous grouping key; missing/unlinked keys are excluded from candidate modeling |
| `start_timestamp` | ISO-8601 timestamp with timezone, such as UTC `Z`; used for chronological ordering |
| `end_timestamp` | Timezone-aware ISO-8601 timestamp, not earlier than start |
| `tool_name` | Exact categorical operation name; order target is exactly `submitOrder` |
| `request_outcome` | Normalized `success`, `error` or `unknown`; observed target requires exactly `success` |

Do not include arguments, responses, customer attributes, credentials or raw identity tokens. Canonical tool calls and downstream correlation spans are different units: correlation evidence must not be added as extra behavioral events. If pseudonymization is used across files, preserve the namespace consistently without disclosing its key.

For multiple sources, the temporal path deduplicates identical events and rejects conflicting duplicate identities. Overlapping cumulative exports are not independent populations. Source digest checks operate on exact file bytes, not a semantically equivalent JSON serialization.

## Labels and eligibility

`build_examples` derives labels from observed successful `submitOrder` events; no separately distributed label dataset is required. Keep target events in the source as outcomes/boundary evidence, but never use `submitOrder` or `trackOrder` as predictor calls.

The first `checkpoint` eligible calls form the prefix. For an observed positive, predictor end times must be strictly before its first successful target start time. Candidates without enough context are skipped. Label zero is observational absence within the extracted fragment, not verified nonconversion or absence of intent. There is no fixed future horizon and incomplete follow-up is not solved by this schema.

## Chronological split manifest

Supply a JSON object containing these fields, derived from your own events:

- `schema_version`: integer `1`.
- `label_rule_version`: `submitOrder_success_observed_window_v2`.
- `split_strategy`: `chronological_candidate_session_disjoint`.
- `events_sha256`: SHA-256 of the exact input JSONL bytes. V2 and later CLI paths enforce this binding.
- `complete_production_data`: a truthful boolean, normally `false` for incomplete indexed telemetry.
- `splits`: objects named `train`, `validation`, `test`. Each has `from`, `to` and `session_ids`.

Every `session_ids` list must contain existing, unique pseudonymous candidate keys. Lists must be pairwise disjoint. Split intervals must be chronological and nonoverlapping; timestamps must be timezone-aware.

For each declared candidate, **all source events**, including prediction-ineligible calls, must belong to its split: starts satisfy `from <= start < to` and ends satisfy `end < to`. An event ending exactly at the upper bound is not accepted in that split. Purge a candidate crossing a boundary as a whole; do not trim its inconvenient calls or assign it by the first timestamp alone.

Unassigned source candidates are not silently invented into a split. Insufficient data or missing classes can yield unavailable metrics. Do not fabricate a random split to force a result.

## Expanding blocks

The temporal runner additionally accepts ordered, nonoverlapping block objects with `name`, `from` and `to`. At least three blocks are needed: initial TRAIN, VALIDATION and TEST. Each later fold expands TRAIN through earlier blocks, uses the preceding block for validation, and evaluates the next block. Nine blocks produce seven folds; three blocks produce one.

Block intervals need not have equal durations. Retention gaps remain unobserved, not synthetic negative records. Use observed periods supported by your input provenance. Every candidate must have global chronological ownership, with boundary-crossing candidates purged before evaluation. An earlier TEST block can become later TRAIN history, so folds are dependent.

The source manifests define the admitted candidate universe; merely finding a new key in an overlapping event export does not automatically admit it. See `mcp_journeys.temporal_blocks.merge_sources` and `build_temporal_plan` for executable validation.

## Local privacy boundary

Use a Git checkout, not only an unpacked source directory: advanced CLIs run `git check-ignore` to enforce ignored outputs. Keep inputs, configs, frozen states, predictions and reports in `data/private/`. Use fresh output subdirectories, never existing ones. Do not bypass overwrite, digest, disjointness or output-location guards to make incompatible inputs run.

Recommended local permissions are directories `0700` and files `0600`. Experiment runners write restricted artifacts, but you remain responsible for the input files and metadata you supply. Generated JSON may contain pseudonymous candidate membership and per-candidate predictions; it must not be added to the delivery repository.
