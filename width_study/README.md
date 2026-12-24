# MicroGPT width ablation

The `model-width-study` branch contains the width ablation based on [shared-phase2ab at 5e62c09](https://github.com/Okgpb/MicroGPT-Ehrenfest/tree/5e62c09a66e5bf1741947619dbe21fcc525f3454). All outputs are under width_study/results. The original experiment roots remain unchanged.

## Reproduction

Clone the study branch and run the tests and experiments from the repository root. The measured environment was Python 3.11.9, PyTorch 2.10.0+cu128, NumPy 2.2.6, Matplotlib 3.9.3 and an RTX 5070 Ti Laptop GPU. Use a CUDA-compatible PyTorch build for GPU runs. The shared requirements file lists package minimums.

```powershell
git clone -b model-width-study https://github.com/Okgpb/MicroGPT-Ehrenfest.git MicroGPT-Ehrenfest-Width
Set-Location MicroGPT-Ehrenfest-Width
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force width_study/results | Out-Null
python -m unittest tests.test_shared_integration phase2a.tests.test_phase2 phase2b.tests.test_study phase3.tests.test_phase3 width_study.tests.test_width -v 2>&1 | Tee-Object -FilePath width_study/results/regression.log
python -m width_study.run --mode smoke --device cuda
python -m width_study.run --mode pilot --device cuda
python -m width_study.run --mode formal --device cuda
```

The three width commands suffice in the prepared checkout. Use the same command to resume. CPU is available via --device cpu in a fresh mode directory. Keep device type fixed across a run. The runner checks the manifest and holds a single-writer lock. Training snapshots are stored every 50 updates. Completed training, conditional and per-start outputs have atomic JSON markers. Analysis and audit use the full mode, even after filtered work. A completed model is skipped during resumed computation. To regenerate only derived outputs use --stage report. To revalidate archives use --stage audit. To inspect live progress including starts saved within the current model use --stage status.

```powershell
python -m width_study.run --mode formal --width 12 20 --start fixed --seed 11 17 --stage training --device cuda
python -m width_study.run --mode formal --stage conditional --device cuda
python -m width_study.run --mode formal --stage key --device cuda
python -m width_study.run --mode formal --stage rollout --device cuda
python -m width_study.run --mode formal --stage status
python -m width_study.run --mode formal --stage audit
python -m width_study.run --mode formal --stage report
```

These are separate examples. A stage evaluates only models with the prerequisite artifacts. Default all handles training, conditional evaluation, key starts, remaining starts, verification and reporting. The initial execution used --no-report followed by --stage report so reporting could be checked separately. Preexisting d=16 weights were not imported. If a complete sibling archive exists at ../phase3/results/formal, the report compares the six fresh d=16 runs to the two historical Phase 3A endpoints without writing there. Interpretation from the measured run appears only when the summary digest matches. Portable results include a copy of the original research report.

## Protocol

The width study predefines three primary endpoints in protocol.py and experiment_manifest.json. These are state-balanced common-history conditional TV, illegal transition rate at T=1000 and terminal TV at T=1000. The four widths are 12, 16, 20 and 24. Model count is 24 with two training start laws and three matched seeds. Width changes the four head dimensions and 4d MLP. No change is made to the original forward or categorical sampling equations. An explicit width is propagated in core/model.py and core/training.py. The latter derives architecture metadata per run. Earlier studies retain their original default model, run IDs and serialized architecture dictionary. The Phase 3 verifier calls this same metadata helper. The minimum canonical positional context of 16 for short legacy runs is independent of model width.

Smoke uses N=6, four training paths, seven evaluation starts and eight generated paths per start. Pilot uses N=50, 24 training paths, full validation, test and common-history budgets, and 1,000 generated paths each at 0, 25 and 50. It estimates formal execution cost from measured full-length batches. Both checks use seed 11 and both arms. Neither enters the formal aggregates.

Formal runs inherit Phase 3A endpoints including the PCG64 split, membership, start, step and shuffle streams. All widths within each arm and seed see the same paths in the same order. The independent common-history set covers all 51 states at position zero. Each rollout stream is keyed by model seed plus 500000 plus 1009 × testing start. Sampling uses one uniform draw per row per step on the full 51-state softmax with temperature 1. Different models can map a common draw to different tokens. T=100 is a prefix of T=1000. Free generation uses the Phase 3 lookup with C=L, without rolling beyond the context. The exact sampler archive is shared across all models.

## Files and metrics

- protocol.py and run.py define study identity, a preregistered endpoint list, selectors, stages and the pilot cost forecast. verify.py reuses Phase 3 checks on every trajectory batch and checks paired controls. analysis.py, figures.py, report.py and checks.py derive and validate the output.
- results/formal/index.html contains the report and all plots offline. report_en.md and validation.md are readable independently. integrity_audit.json and output_audit.json record separate archive and publication checks.
- summary.csv and summary.json give raw seed values, mean, sample SD (ddof=1), and changes computed as width minus 16 within seed. Each horizon repeats the static model metrics. Each seed contributes exactly once per endpoint. Blanks indicate unavailable quantities. seed_metrics.csv contains the wide model-level records.
- conditional_states.csv contains probe, state, counts, per-state errors, mean-law TV and variation over real histories. Each experimentwidth/<run>/conditional_probabilities.npz stores full matrices with rows denoting current states and columns denoting next states. Keys include exact, single, common_history, validation, test, empirical, training_transition_counts, matched_position_parity_laws and corresponding error arrays. Unavailable empirical rows are NaN.
- by_start.csv contains all test starts, including the simulator fields prefixed reference_. by_start_summary.csv pairs identical testing states and seeds. In fixed training even means same parity and odd means opposite. The local matched gap averages odd minus the two neighboring even starts, with all three input counts at least 100. The threshold follows Phase 3's rare-state cutoff.
- time_curves.csv and learning_curves.csv contain per-seed curves. Their summary files include paired changes by step. Training loss uses per-update online NLL, with a trailing 25-update mean on the formal chart. Validation is shown only at measured checkpoints. Final train NLL is rescored on the complete training set. Per-start diagnostics.npz stores time distributions, mean trajectory, first illegal times (0 when censored), event counts, survival, occupation and time TV. trajectories.npz stores the unaltered sampled paths.
- Sample SD and paired differences are descriptive across independent training seeds. Timing covers equal token budgets with different computational costs. The preexisting d=16 baseline check, when available, is post hoc and independent of model training.
