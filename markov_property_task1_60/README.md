# Task 2 · The Markov property | 正式版

本目录仅分析 Task 1 实际使用的 60 个冻结模型。旧版 9 个模型未合并到正式统计中。仓库包含代码、模板和校验清单。运行需要单独提供 `trained_models_handoff.zip`。生成后可在浏览器中打开 `dashboard.html` 或 `report.html`。

## From a Git checkout

Run from the repository root with Python 3.11. Set the archive path to your local copy. The weights, raw arrays and rendered reports stay local.

~~~powershell
$archive = "D:\path\to\trained_models_handoff.zip"
python -m pip install -r markov_property_task1_60/requirements.txt
python -B -m markov_property_task1_60.probe --archive $archive
python -B -m markov_property_task1_60.test_probe
python -B -m markov_property_task1_60.figures
python -B -m markov_property_task1_60.publish
~~~

For the five-state comparison, run the following commands after the steps above. The first builds the local ZIP used by the comparison script. The script reloads the fixed-start checkpoint, checks its predictions against the saved probe and reads the matched uniform predictions. It uses N = 50, L = 1000, seed 11 and x = 25, 20, 15, 10, 5.

~~~powershell
python -B -m markov_property_task1_60.bundle --archive $archive
python -B -m markov_property_task1_60.fixed20_five.run
python -B -m markov_property_task1_60.fixed20_five.tables
~~~

## From a local reproduction bundle

The local Task2-formal-60.zip contains the 60 selected original checkpoints, a filtered copy of the handoff index without personal paths, shared source dependencies, Task 2 code and all outputs. It excludes Task 1 programs, Task 3, L = 10 models and the old nine-model experiment. No network is needed after installing dependencies. Extract to a short path. From the folder containing core, phase2b and markov_property_task1_60, use Python 3.11.9 and run

~~~powershell
python -m pip install -r markov_property_task1_60/requirements.txt
python -B -m markov_property_task1_60.probe
python -B -m markov_property_task1_60.test_probe
python -B -m markov_property_task1_60.figures
python -B -m markov_property_task1_60.publish
~~~

The installation step is optional in the original environment. The experiment uses one CPU thread, float64, and PyTorch 2.10.0 (recorded build +cu128). The test suite runs against saved exports without further inference. For an optional dashboard logic check with Node.js 24, run `node markov_property_task1_60/check_dashboard.cjs`. The bundle is local and includes model weights. It has not been sent or uploaded.

To rebuild the ZIP, use `python -B -m markov_property_task1_60.bundle` with the same optional --archive argument. If an earlier markov_property directory exists, bundling checks all 42 original files against prior_sha256.json. No historical directory is written. The no-argument probe and bundle commands read the extracted inputs directory. Missing or inconsistent weights stop execution. Only run the publication code with the locked model roster. The interpretation in manuscript.md is written for this cohort. The publishing step fills computed tables and renders report.md and report.html.

## Provenance

- [Shared implementation](https://github.com/Okgpb/MicroGPT-Ehrenfest/tree/9f0d9dce9ec5ce44844ea5c95424e54f7b59e14b) from shared-phase2ab. The model definition matches the supplied Task 1 program package. The model-width-study branch was inspected for the original study. This cohort uses Phase 2B experiment 3 checkpoints.
- Source archive SHA-256 is ec7cbe4e3cd35ecc37dfc236b13a860b6ddae2d0cf23a454bc94ed8ebbf5a3ff. The original checkpoint index uses used_in_task1=yes. N is 50 or 100. L and context are 100 or 1000. Start labels are 0, 0.4N, 0.8N, N and uniform. Seeds are 11, 17 and 29. There are 20 conditions, each with 3 seeds. Original split arrays were absent. Phase 2B build_data reproduces them in memory from archived seeds. All 180 SHA-256 checks must pass, including dtype and shape. Visits are counted over training positions 0 through L−1. No new training paths enter a model update.
- The archive omits the original training.json sidecar. The reader verifies locked file digests, configuration, step and architecture before loading the complete saved model strictly into core.model.MicroGPT. It uses the shared coverage, exact matrix and TV routines. Every input is checked against a solo call and an independent repository lookup. No sampling of model predictions, BOS, legal masking, parity correction or renormalization is performed.
- Source assignment is *microGPT-Ehrenfest-Research-Tasks 2.pdf*, page 2 with the inference guide on page 3. Only the paired-history probe is evaluated.

## Outputs

- The [checkpoint index](task1_index.json) ships with the source. Local outputs include `report.md`, `results/validation.md`, `results/tests.txt` and `results/manifest.json`.
- The two-panel atlas in `figures/two_panel_atlas.pdf` gives one page per N and L combination. Each panel shows all 15 checkpoint curves in that stratum. The figures directory also contains PNG and PDF versions of the overview, separate D and E plots, seed summaries, coverage plots, selected full distributions and error bound plots.
- results/paired_N50.npz and results/paired_N100.npz contain raw probability vectors without padding. The same data appear in paired_N50.json and paired_N100.json. CSV probability tables contain 74,970 and 299,970 rows respectively. Join probabilities_N*.csv with pairs.csv using N, L, start, seed, x. Read start as a string, for example with pandas dtype={"start":str}, and use float_precision="round_trip".
- by_seed.csv gives raw model summaries. by_start.csv and by_state.csv report means and sample SD across seeds. D_max_mean is the mean of the three within-seed maxima. matched_comparisons.csv pairs each fixed model with a uniform model sharing N, L and seed. The 12 controls recur in these contrasts only. by_law.csv and by_family.csv give equally weighted checkpoint means.
- coverage, parity and odd_minus_even CSVs each have per-seed and aggregated versions. Empty coverage groups have no rows. A single contributing seed has undefined sample SD. Observed denotes at least 100 visits, rare denotes 1–99, and unseen denotes 0.
- D is TV(q_minus,q_plus). E averages TV_minus and TV_plus. TV_average is M, the error of the average prediction. gap is E − M, pair_floor is D/2, and excess is E − D/2. Negative gaps within floating point tolerance are retained as computed in raw data and displayed as zero in the dashboard.

## Reading full-vocabulary vectors

The axes of each probability tensor are checkpoint, current-state index and next token. The shape is (30, 49, 51) for N = 50 and (30, 99, 101) for N = 100. State x uses index x−1. Next token y uses index y, including 0 and N. Every scalar metric and input_count has shape (30, N−1). History arrays have shape (N−1, 3). Metadata in models_json follows the checkpoint axis. No pickle is required.

~~~python
import json
import numpy as np

with np.load("markov_property_task1_60/results/paired_N50.npz", allow_pickle=False) as z:
    i = np.flatnonzero((z["L"] == 1000) & (z["start"] == "20") & (z["seed"] == 11)).item()
    j = np.flatnonzero(z["x"] == 25).item()
    print(json.loads(z["models_json"].item())[i]["checkpoint"])
    print(z["h_minus"][j], z["h_plus"][j])
    print(z["y"], z["q_minus"][i,j], z["q_plus"][i,j], z["P_x"][i,j])
    print(z["D"][i,j], z["E"][i,j], z["input_count"][i,j])
~~~
