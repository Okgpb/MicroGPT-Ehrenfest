# Formal Phase 2 publication and local archives

This publication records the complete formal study. It covers 40 configurations, 120 trained models, 120 conditional evaluations, and 7,620 model–test-start combinations. Each combination reports both horizons from one batch of trajectories. [Formal manifest](results/formal/experiment_manifest.json) · [Completion status](results/formal/experiment_status.json) · [Integrity audit](results/formal/integrity_audit.json)

## Published files

| Files | Contents |
| --- | --- |
| Phase 2 Python, HTML and Markdown sources | Model, experiment design, simulator integration, evaluation, visualization, tests, and report templates |
| `results/formal/**/*.csv` | Eight summary CSVs, including both critical boundary tables |
| `results/formal/**/*.json` | 8,078 records, including formal configuration, dataset hashes, model histories, conditional results, per-start rollout and simulator metrics, integrity, and raw benchmark data |
| `results/formal/figures/` | 458 scientific figures, including conditional probability curves, coverage, transition matrices and generalization |
| `results/formal/reports/` | Full English and Chinese reports and the study summary |
| `results/formal/index.html` | Offline catalog with relative links to the published records and figures |
| Benchmark report, validation report, and test log | Hardware and numerical checks, test results, and audit scope |

For interactive filters, open the dashboard from a local clone or extracted repository download. [Offline dashboard](results/formal/index.html) · [Exact published file list](PUBLISHED_FILES.txt) · [Benchmark report](results/formal/benchmark_report.md) · [Validation report](results/test_report.md)

## Local archive

The original completed workspace contains the full data under `phase2/results/formal/`. Keep that directory together when backing it up or restoring it. The model IDs, dataset hashes, checkpoint hashes, and trajectory hashes in the published JSON identify the corresponding files in the archive.

| Local files | Contents |
| --- | --- |
| `phase2/results/formal/**/*.npz` | 15,726 compressed arrays with simulated datasets, generated and reference trajectories, full probability matrices, and detailed diagnostics |
| `phase2/results/formal/**/*.pt` | 840 training milestone, recovery, and final checkpoints |
| `phase2/results/formal/.writer.lock` | Runtime lock, recreated by the runner |
| `phase2/results/pilot/` and `phase2/results/smoke/` | Separate development runs |
| Phase 1 result folders, virtual environments, caches, and temporary files | Local generated files and runtime infrastructure |

From the repository root, point validation at a restored copy of the full formal archive.

```powershell
python -m phase2.verify --out phase2/results/restored
```

To regenerate the study from a clean clone, install the dependencies in `requirements.txt` and use a dedicated output directory. Repeat the run command with the same directory to resume from its checkpoints and completed test-start records.

```powershell
python -m phase2.run_phase2 --device cuda --stage benchmark --out phase2/results/reproduction
python -m phase2.run_phase2 --device cuda --stage benchmark-rollout --out phase2/results/reproduction
python -m phase2.run_phase2 --device cuda --stage all --out phase2/results/reproduction
python -m phase2.verify --out phase2/results/reproduction
```

[Full experiment protocol and stage commands](README.md)
