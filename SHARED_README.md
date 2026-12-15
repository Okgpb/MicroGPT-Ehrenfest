> Integration note: `phase2a/` is the original 120-run experiment; `phase2b/` is the shared colleague study. The original `phase2/`, `ehrenfest.py`, and `research.py` are retained for historical reproduction. See `SHARED_INTEGRATION.md` for commands and scope.

# MicroGPT–Ehrenfest shared experiments

This folder lets two researchers run separate experiments against **one formal model
implementation**. Run commands from this folder's root in the VS Code terminal.

## Layout and ownership

| Path | Purpose | Edit for a new experiment? |
| --- | --- | --- |
| `core/model.py` | Sole formal MicroGPT implementation; emits logits for states `0..N` | No |
| `core/training.py` | Shared full-trajectory loss, Adam updates, checkpoint format | No |
| `core/generation.py` | Shared model sampling and Ehrenfest rollout metrics | No |
| `core/random_walk.py` | Shared exact Ehrenfest simulator | No |
| `core/common.py`, `core/diagnostics.py`, `core/environment.py`, `core/output.py` | Shared I/O, generic metrics, hardware inventory, and output helpers | No |
| `experiments/length_and_start.py`, `run_study.py`, `phase2b/` | N/length/start study and its plots | Yes, in its own files |
| `experiments/mixture_and_parity.py`, `phase3/` | Mixture, parity, and reflected-walk study | Yes, in its own files |
| `phase2b/model.py`, `phase2b/training.py`, `phase2b/rollout.py` | Import-only compatibility files for existing scripts | No |

Both experiment families import the *same Python class* from `core.model`.
`phase2b/model.py` re-exports it; it does not contain a second forward pass.
The old explicit-attention model is retained only at
`tests/reference_microgpt.py` for numerical comparisons. It is not
used for training or generation.

Each experiment owns its data protocol and analysis. The first writes to
`phase2b/results/study_n{N}_l{L}/`; the second writes to `phase3/results/{mode}/`
unless `--out` specifies another directory. **Do not point both at the same
output directory.** Results and previously trained checkpoints are not copied
into this source folder.

## What changed when the folders were combined

- Extracted the common model into `core/model.py` without changing its
  parameter names, initialization, one-block/four-head architecture, RMSNorm,
  MLP, or logits. It uses the fused causal attention forward pass that both
  formal studies already used.
- Moved the common training, generation, and general-purpose helper implementations into `core/`.
  The old `phase2b.*` import paths remain as thin compatibility imports, so
  existing Phase 2 analysis needs almost no edits. Phase 3 imports `core/`
  directly and no longer depends on the Phase 2 experiment package.
- Moved the exact Ehrenfest implementation to `core/random_walk.py`.
  The original root `ehrenfest.py` remains unchanged for Phase 1 provenance; the active studies import `core.random_walk` directly.
- Preserved the N/length/start study from the local
  `microgpt_ehrenfest_study` folder, including conditional, symmetry,
  trajectory, and parameter visualizations. Its `C=L` protocol remains.
- Added partner Phase 3 source at GitHub commit
  `b24e52ffbc6a55b4fd5843fdf675dba3ae4c4070` (2026-12-11).
  Its mixture and reflected-walk protocols remain separate. The provided
  PowerShell runner no longer assumes a Phase 2 formal archive is present.
- No prior result files were merged. Reusing a checkpoint in this folder
  requires placing its complete run directory under the matching protocol
  output root; checkpoint metadata is checked on load.

The first study and Phase 3 still use different experimental designs. Sharing
the model does not make their scores directly comparable without matching
training data, length, evaluation starts, precision, and sampling budgets.

## Install and run

In VS Code, open **this folder**, open a PowerShell terminal, then run:

```powershell
python -m pip install -r requirements.txt
```

### N, length, and start study

A single configuration (1,000 full training walks; 128 validation; 256 test):

```powershell
python -m experiments.length_and_start --n 50 --length 100 --start 50 --seed 11 --device cpu
```

Allowed `--n`: `50`, `100`. Allowed `--length`: `10`, `100`, `1000`.
Training `--start`: `N`, `0.8N`, `0.4N`, `0`, or `uniform`, entered
as the corresponding integer or `uniform`. Seeds are `11`, `17`, `29`.
The model's context is `C=L`; it generates exactly `L` transitions.
This command trains, evaluates, and refreshes plots in the study result root.
For all 15 configurations at one N and L, the existing staged interface is:

```powershell
python -m phase2b.run_phase2 --mode study_n50_l100 --stage training --device cpu
python -m phase2b.run_phase2 --mode study_n50_l100 --stage evaluation --device cpu
python -m phase2b.study_plots --mode study_n50_l100
python -m phase2b.symmetry --mode study_n50_l100
```

Saved-trajectory four-panel figures can be rebuilt with
`python -m phase2b.trajectory_plots --modes study_n50_l100`.
Parameter CSV/heatmap exports can be rebuilt with
`python -m phase2b.visualize_parameters --n 50 --length 100 --start 50 --seed 11`.
These commands read existing results and do not retrain.

### Mixture, parity, and reflected-walk study

Start with a small independent CPU check:

```powershell
python -m experiments.mixture_and_parity --mode smoke --stage all --device cpu
```

For one formal configuration, select the experiment, seed, and stage. Formal
`L=1000` runs are expensive; use CUDA if available. Example:

```powershell
python -m experiments.mixture_and_parity --mode formal --run-id ehrenfest_fixed0000_N50_L1000_C1000_seed11 --stage training --device cuda
```

The partner study also supports `--experiment 3B` and `--experiment 4`,
`--run-id`, `--testing-start`, and `--out`. Its implementation and detailed
configuration grid are in `phase3/protocol.py` and `phase3/run_phase3.py`.
The `phase3/execute_formal.ps1` script launches the full formal grid; it is
much larger than the one-run example.

## How to add an experiment

1. Write a new entry in `experiments/` and its data/analysis code in its own
   named package. Import `MicroGPT` or `initialize` from `core.model`,
   `train` from `core.training`, and sampling helpers from
   `core.generation`. The current protocols use compatibility paths so they
   remain runnable.
2. Set N, context, data generator, starts, seeds, optimizer budget, and output
   directory in that experiment's configuration. The model constructor
   automatically creates `N+1` state embeddings and output logits.
3. Give every experiment a distinct result root and save its configuration
   with the checkpoint. Do not make a plotting change inside the model.
4. A deliberate change to the model, training rule, or sampler affects both
   researchers. Review it together and run both test suites before comparing
   new results with old checkpoints.

The output of `model(ids)` is a tensor of shape
`[batch, positions, N+1]` containing **logits**, not probabilities. Apply
softmax in the analysis or sampling code. Conditional probabilities, illegal
moves, symmetry, means, and distributions are analyses of that same output.

## Checks

```powershell
python -m unittest discover -s phase2b/tests -v
python -m unittest discover -s phase3/tests -v
```

The numerical benchmark in `phase2b/benchmark.py` compares the shared fused
forward pass and lookup sampler against the explicit-attention reference.
Training and generation outputs should be kept separate across model changes
unless checkpoint compatibility and numerical equivalence have been checked.

---

## 给中文读者的简要说明

两组实验共用 `core/model.py`、`core/training.py`、`core/generation.py`；
各自修改实验配置和分析文件。你目前的 (N,L) 与起点实验使用
`experiments/length_and_start.py`；搭档的混合起点、奇偶性及反射游走实验使用
`experiments/mixture_and_parity.py`。两者结果目录独立。
`phase2b/model.py` 等旧路径只是兼容导入，不是第二套正式模型。
