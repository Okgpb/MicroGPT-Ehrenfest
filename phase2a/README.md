> Phase 2A: original 120-run protocol, now using the shared core. Historical artifacts are still under `phase2/results/`; new runs use a separate output root.

# MicroGPT–Ehrenfest · Phase 2

Phase 2 implements Objective 2 of *Learning Random Walks with MicroGPT — Harmonic Analysis and the Ehrenfest Model*. It measures transition-law learning and cross-start transfer using the Phase 1 categorical MicroGPT.

## Repository audit

| Existing component | Phase 2 usage |
| --- | --- |
| `ehrenfest.py` | Reuses exact transition, fixed-time, mean and stationary laws, and batched reference simulation. The training simulator extends the same occupancy update to vector-valued starts. |
| `research.py` | Subclasses its one-block `MicroGPT`, keeping the same parameters, normalization, activation and output. Uses PyTorch causal scaled dot-product attention and a verified lookup for generation. |
| `compare_outputs.py` | Preserves the four-panel analysis in the Phase 2 figure generator, adding arbitrary train/test starts and ensemble time occupation. |
| `run_experiment.py`, `run_sweep.py`, `plot_sweep.py` | Phase 1 entry points and archived results remain in their original locations. The regression test exercises `run_experiment.py` end to end. |
| `results_N6/`, `results_sweep/` | Existing checkpoints and metrics describe the earlier study. The N=6 comparison records an illegal-transition rate of 0.00233. The old sweep contains N=30, 100, 200, 500 and 1000, with Float64 training and Float32 CUDA rollout. |

Phase 2 uses the Phase 1 source files at the repository root. The formal publication and the full local archive are documented separately. [Archive and publication notes](ARCHIVE.md)

## Protocol

- Experiment 1 uses N=50, L in {10, 100, 1000}, and starts 50, 40, 30, uniform, and 20. Experiment 2 uses N=100, L=200, and starts 100, 80, 60, uniform, and 40. The manifest expands both strategies and seeds 11, 17, 29 into 120 runs.
- Each formal run uses 1,000 shuffled training trajectories in one pass, 128 validation trajectories, and 256 test trajectories. Each trajectory contains L+1 state tokens and contributes L targets to one Adam update. Uniform starts are independently sampled once per trajectory. N=50 split arrays at shorter lengths are prefixes of the corresponding 1,000-transition samples.
- Variable context uses C=L. Fixed context uses C=16 and disjoint target windows with one shared boundary state token. Windows are batched by length where possible and their summed token losses are divided by L. Train, validation, test, initialization, shuffle and sampling seeds are explicit. Both paired strategies copy the same initial shared parameters and positional prefix from a canonical draw for that L. Across lengths the canonical position-table size can change the initialization draw of other weights. Checkpoints are saved at 0, 100, 200, 500 and 1,000, with recovery snapshots every 50 updates.
- All reported formal calculations use Float64 with TF32 disabled. PyTorch's fused causal API dispatches to a backend supported by the device and dtype. The optimized last-query path precomputes the first block's normalized embedding projections by absolute position and categorical token. Each shifted window gathers freshly numbered positions, preserving the Phase 1 rolling-window semantics. On CUDA, compatible full windows replay blocks of 25 categorical steps with a CUDA graph. The whole-start benchmark compares the resulting sample arrays bit for bit against the eager sampler. To use a different device type or precision, set a separate output root and run its benchmark first.
- The independent common probe generates 32 paths of 100 transitions from every state. Evaluation separately saves one-position predictions, rolling teacher-forced predictions for the common probe, validation and test, and the empirical full count matrix. Rows without data remain undefined. TV of the mean law and mean TV across individual histories are both available.
- Each formal rollout uses 1,000 paths per tested state and 1,000 transitions, reporting both the 100-step prefix and the full 1,000 steps. Sampling uses the full-vocabulary distribution at temperature one. Both analytical fixed-time theory and a finite exact-simulator ensemble are stored. Time occupation pools the latter half of the rollout across trajectories. First-illegal time 0 encodes no event by T, a right-censored observation. Separate rollout batches have independent random streams by run seed and testing start. Paired strategies share the sampling seed. A bounded background writer computes diagnostics and compresses the current completed start while the GPU samples the next one.
- Final training-window NLL follows the optimizer's training-window semantics. Final validation and test NLL use rolling contexts. Milestone validation curves use training windows. All headline diagnostics use the final checkpoint. Seed SD is a sample SD and a single-seed SD is omitted from the aggregate CSV.

## Run and resume

Run these commands from the workspace root in PowerShell. The root requirements file lists the packages. The measured environment is recorded in the benchmark output.

```powershell
python -m unittest discover -s phase2a/tests -v
python -m phase2a.run_phase2 --mode smoke --device cpu --stage all
python -m phase2a.run_phase2 --mode pilot --device cuda --stage all --testing-start 0
python -m phase2a.run_phase2 --device cuda --stage benchmark
python -m phase2a.run_phase2 --device cuda --stage benchmark-rollout
python -m phase2a.run_phase2 --device cuda --stage training --experiment 1
python -m phase2a.run_phase2 --device cuda --stage training --experiment 2
python -m phase2a.run_phase2 --device cuda --stage conditional
python -m phase2a.run_phase2 --device cuda --stage rollout --n 50 --start 50 --testing-start 0
python -m phase2a.run_phase2 --device cuda --stage rollout --n 100 --start 100 --testing-start 0
python -m phase2a.run_phase2 --device cuda --stage evaluation
python -m phase2a.run_phase2 --stage plotting
python -m phase2a.verify
```

For a fresh formal reproduction from the published repository, use `python -m phase2a.run_phase2 --device cuda --stage all --out phase2a/results/reproduction`. The staged commands above use the full local archive when run with its original output root. Add `--out phase2a/results/reproduction` to run any stage in the separate reproduction root. The evaluation order is all conditional probes, boundary tests at zero, key starts, then all remaining starts. Use `--experiment`, `--n`, `--length`, `--start`, `--strategy`, `--seed`, or `--run-id` to select models. `--testing-start` operates on rollout tasks. `--time-budget SECONDS` stops between durable tasks. Rerun the same command to resume from the last progress checkpoint or from the next missing test start. Checkpoint hashes and dataset metadata are checked when loading for evaluation. Each output root has an OS writer lock, so run one writing command per root at a time.

## Saved results

- Default roots are `results/formal`, `results/pilot`, and `results/smoke` under Phase 2. Each has a manifest, completion status, summary CSVs, and an offline `index.html` after plotting. The small modes have deliberately different budgets recorded in their manifests.
- Per-run directories contain checkpoint and optimizer state, training history, environment, individual probe rows, full-vocabulary matrices, and lossless NPZ trajectory archives per test start. Exact references are shared across models with the same N and test start.
- `conditional_probability.csv` contains per-state probability diagnostics. `conditional_summary.csv` gives state-balanced and sample-weighted summaries. `state_coverage.csv` distinguishes input, target, and any-token counts. `generalization_metrics.csv` preserves individual seed results at each horizon. `aggregated_metrics.csv` gives available-seed means, SDs, and seed counts.
- `critical_generalization/train50_test0` and `critical_generalization/train100_test0` contain focused seed-level tables. Corresponding plots are under `figures/critical_generalization`. Gray heatmap cells indicate incomplete evaluations and em dashes represent undefined group statistics in the reports.
- Each run's `_error.json` records the error for a failed stage. Earlier completed artifacts are available for independent verification even if a later task failed. Plotting regenerates only derived summaries and figures.

[Formal dashboard](results/formal/index.html) · [Validation report](results/test_report.md) · [Float64 CUDA benchmark](results/formal/benchmark_report.md) · [Archive and publication notes](ARCHIVE.md)
