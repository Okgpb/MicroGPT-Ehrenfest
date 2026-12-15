# MicroGPT–Ehrenfest shared integration

This source integration preserves the original Phase 1 and Phase 2 archives and adds two clearly distinguished active studies sharing the same `core` model, training and generation code. No Phase 4 work is included.

| Path | Purpose | Formal runs |
|---|---|---:|
| `phase2a/` | Original user's experiment (N=50, L=10/100/1000; N=100, L=200; 5 starts, 2 context strategies, 3 seeds) | 120 |
| `phase2b/` | Colleague's N/length/start study (N=50/100, L=10/100/1000, 5 starts, C=L, 3 seeds) | 90 |
| `phase3/` | Existing percentage/parity/alpha study | 201 base, plus refinement |
| `core/` | Common active MicroGPT, optimizer, checkpoint, sampling, mathematical helpers | — |
| `phase2/` | Unmodified historical source and published results; not the shared active experiment | 120 historical |

Do not mix the different experimental outputs. New A and B runs default to `phase2a/results/` and `phase2b/results/`, respectively. The original Phase 2 archive remains at `phase2/results/`. Phase 3 keeps its existing experiment names and default result paths. Checkpoints and locally stored results are not copied automatically, and old checkpoint compatibility is subject to the normal metadata/hash validation. Use a separate complete copy of a historical run directory if you wish to test reuse; do not edit the historical archive.

## Integration and publication

This source-only integration is published on the `shared-phase2ab` review branch. The original `main` and historical results are unchanged. To use it, fetch the branch in a separate clean checkout, install the existing requirements and run the test commands below before starting new studies. Do not merge it into `main` before reviewing the tests and checkpoint compatibility.

```sh
git fetch origin shared-phase2ab
git switch -c shared-phase2ab --track origin/shared-phase2ab
```

## Active entry points

```sh
python -m phase2a.run_phase2 --mode smoke --stage all --device cpu
python -m phase2a.run_phase2 --mode formal --stage manifest
python -m experiments.length_and_start --n 50 --length 100 --start 50 --seed 11 --device cpu
python -m phase2b.run_phase2 --mode study_n50_l100 --stage manifest
python -m phase3.run_phase3 --mode smoke --stage all --device cpu
python -m unittest discover -s phase2a/tests -v
python -m unittest discover -s phase2b/tests -v
python -m unittest discover -s phase3/tests -v
python -m unittest tests.test_shared_integration -v
```

The first and fifth commands are small smoke experiments; the third is a formal training/evaluation run. The merge script itself runs only tests and manifest checks.

## Notes

- `core/` is based on the supplied colleague ZIP. The original published Phase 2 source is copied to Phase 2A at integration time; its model/training/rollout entry points import the shared core. The old Phase 2 package remains intact for provenance.
- The supplied ZIP omitted `phase2/dashboard.html`; Phase 2B receives the matching template from the original checkout. Phase 3 configuration imports shared architecture constants directly rather than depending on an experiment package.
- The historical `research.py`, `ehrenfest.py` and Phase 1 entry points are retained. The active studies import the shared mathematical core.
- This bundle was checked locally for Phase 2B (2 tests) and Phase 3 (10 tests). The original repository could not be cloned in the preparation environment, so the Phase 2A and cross-study tests remain to be executed in an actual Git checkout before merging into main. No CUDA or full formal experiment was rerun.
