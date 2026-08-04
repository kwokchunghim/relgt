# AGENTS.md

## Scope

These instructions apply to the entire `relgt` repository. Follow any more specific instructions
added below a subdirectory in the future.

## Repository role

RelGT is research code for supervised representation learning over RelBench relational graphs. It
is an encoder and prediction model, not a causal estimator, policy learner, or relational
foundation model.

The companion `../relbench` fork owns relational datasets, task contracts, graph materialization,
and shared evaluation. Keep generally reusable data/evaluation changes there. Keep RelGT-specific
tokenization, sampling, attention, and heads here.

## Current execution constraints

The checked-in entry point, `main_node_ddp.py`, assumes:

- Linux with NVIDIA CUDA;
- `torchrun`, NCCL, `LOCAL_RANK`, and distributed process-group initialization;
- NVML through `pynvml`;
- Weights & Biases;
- distributed samplers, SyncBatchNorm, and DDP.

There is currently no dependency manifest, lockfile, automated test suite, or supported CPU/MPS
entry point. Do not claim local Apple Silicon support merely because model construction succeeds.
An end-to-end train/evaluate smoke test is required.

The experiment shell scripts orchestrate multiple NVIDIA GPUs and are not local-development
commands. Do not run them on a workstation without reviewing their GPU polling, background jobs,
ports, lockfiles, and long waits.

## Architecture map

Trace changes through this flow:

1. `main_node_ddp.py` loads a RelBench dataset/task and calls
   `relbench.modeling.graph.make_pkey_fkey_graph`.
2. `utils.py::RelGTTokens` samples and precomputes a fixed `K`-token context per task row in HDF5.
3. `encoders.py` encodes node type, hop, relative time, typed table features, and local structure.
4. `model.py::RelGT` mixes the five components.
5. `local_module.py` performs local transformer attention and seed-neighbor readout.
6. `codebook.py` and `RelGTLayer.global_forward` implement centroid-based global attention.
7. The per-layer feed-forward block produces a `channels`-wide state embedding; `RelGT.head`
   converts it to the supervised task output.

There is one outer `RelGTLayer`: `_overall_num_layers` is hard-coded to `1`. The CLI flag
`--num_layers` controls transformer layers inside the local module, not stacked RelGT layers.
Keep this distinction explicit in code, configs, and experiment reports.

## Sampling and temporal invariants

- Token position 0 is always the seed entity for the task row.
- `K` includes the seed, so at most `K - 1` neighbor tokens are selected.
- Sampled temporal rows must have an observability timestamp no later than the seed timestamp.
- Static entity rows may be included without a relative event time.
- Preserve the association among task-row ID, seed entity, seed timestamp, sampled context, label,
  and final prediction order.
- Fallback/random tokens must not introduce future information.
- Validation/test predictions must be restored to exact task-table order before RelBench
  evaluation.

### Locally identified temporal correctness issue

`utils.py::local_nodes_hetero` currently stores expansions under
`S[seed_node_type][seed_node_idx]`. RelBench task tables commonly contain the same entity at
multiple timestamps, so later occurrences overwrite earlier time-specific samples. This can pair
a task row with a neighborhood sampled at another timestamp.

Do not treat temporal metrics as valid until the relevant path keys samples by task-row index or
`(entity_id, timestamp)` and a regression test covers one entity at two different times. Any work
that touches sampling or claims leakage safety must fix or explicitly isolate this issue first.

## Precomputation and cache rules

- HDF5 expansions are derived artifacts; never commit them.
- A valid cache identity must cover dataset/task/split, `K`, graph/data version, sampling code
  version, undirected setting, seed, semantic-type configuration, and every option that changes
  sampled content.
- Prefer explicit cache metadata validation over trusting path names.
- Write caches atomically so interruption cannot leave a plausible but partial file.
- Test HDF5 round trips and offset boundaries, including empty local edge sets.
- Do not silently reuse existing caches while debugging sampling changes.

## Local single-device work

When adding local support, preserve the CUDA/DDP path while separating it from optional concerns:

1. Implement a serial single-process path with runtime selection of CUDA, MPS, or CPU.
2. Make distributed initialization, NVML, W&B, SyncBatchNorm, and distributed samplers optional.
3. Run CPU first, then MPS; compare shapes, finite losses, row order, and checkpoint reloads.
4. Provide a serial precomputation path for macOS before enabling multiprocessing.
5. Keep text embeddings on a supported device or disable them for the first smoke test.
6. Record peak memory and identify any CPU fallbacks required by PyG, PyTorch Frame, or centroid
   operations.

Recommended first smoke test:

- dataset/task: `rel-f1` / `driver-top3`;
- 128 channels, one local transformer layer, four heads;
- 32 total tokens, batch size 8;
- `conv_type=local` before trying `full` with 128 centroids;
- one epoch on CPU before MPS.

Do not increase context size, model width, centroid count, and batch size simultaneously.

## Model and shape invariants

- Maintain explicit shapes in comments/tests: token components `[B, K, D]`, seed/global state
  `[B, D]`, task output `[B, out_channels]`.
- Never use an unconstrained `squeeze()` where batch size 1 would remove the batch dimension.
- Preserve the seed-first contract through shuffling, collation, local readout, and global index
  mapping.
- Ensure node-type/local-index to global-index mappings use the same stable node-type order as
  `HeteroData` and the centroid assignment buffer.
- Centroid/codebook updates are mutable model state. Define and test synchronisation semantics
  before trusting multi-rank results.
- Keep ablation names and component indices aligned when adding or removing token encoders.
- Check all raw and encoded features for NaN/Inf without hiding upstream data errors through broad
  sanitization.

## Decision-learning extensions

Expose representation and task logic separately:

- Refactor toward `encode_state(...) -> z` and replaceable supervised or action-conditioned heads.
- Preserve current supervised outputs for fixed inputs/checkpoints when extracting the encoder.
- Keep the current candidate action out of the relational state encoder; encode it separately and
  model `Q(z, action)`.
- Attach action, reward, propensity, policy version, and task-row ID through an explicit dataloader
  contract. Extra RelBench task-table columns are not automatically batched.
- Never expose evaluator-only potential outcomes to model input or training.
- A predictive improvement is not evidence of causal effect or policy value. Use randomized or
  adequately exploratory action logs and propensity-aware evaluation for such claims.
- Hold the reward/policy learner fixed when comparing flat, GraphSAGE, and RelGT representations.

Start with full-information action ranking, then logged contextual-bandit feedback. Do not begin
with full sequential RL unless actions demonstrably alter future decision states.

## Verification expectations

This repository lacks tests, so add focused tests with behavioral changes. Priorities are:

- duplicate entity IDs at different seed timestamps;
- no-future-neighbor sampling;
- deterministic sampling for a fixed seed;
- HDF5 precompute/load round trips and cache invalidation;
- batch size 1 and partial final batches;
- CPU forward/backward, then MPS smoke coverage where available;
- prediction/label row-order restoration;
- local, global, and full mode shapes;
- checkpoint save/load prediction equivalence;
- multi-rank centroid state consistency if DDP behavior changes.

For training changes, report the exact command/config and distinguish a mechanical smoke test from
a statistically meaningful experiment.

## Repository hygiene and change discipline

- State assumptions and a verifiable success criterion before non-trivial changes.
- Make surgical changes; avoid unrelated cleanup in this compact research codebase.
- Add a dependency only when required and record it in the environment manifest once one exists.
- Do not commit datasets, RelBench caches, HDF5 expansions, checkpoints, results, W&B files, or
  generated plots.
- Do not edit experiment result claims without a reproducible run artifact and configuration.
- Preserve the server path when adding workstation support unless the task explicitly replaces it.
- Document tests that cannot run and the exact missing hardware, dependency, or data resource.

## Definition of done

A change is complete when the narrow tests and smoke path pass, temporal sample identity and output
row order are verified, CPU/CUDA/DDP behavior affected by the change is accounted for, generated
artifacts remain untracked, and `git diff` contains only task-related changes.
