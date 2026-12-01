"""Export the three reference charts for each archived Ehrenfest sweep combination."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from compare_outputs import (
    generate, load_model, save_comparison_graph, save_training_graph, save_transition_graph,
    transition_diagnostics,
)
from ehrenfest import EhrenfestModel


STATIONARY_STEPS = 3000
BURN_IN = 300


def chart_directory(n, update, steps):
    return Path(f"N{n}") / f"train_{update}" / f"walk_{steps}"


def plot_ball_count(n, source, output, config, device):
    urn = EhrenfestModel(n)
    horizons = config["walk_steps"]
    max_steps = max(horizons)
    theory = urn.exact_distributions(n, max_steps)
    mean = urn.expected_occupancy(n, max_steps)
    seed = config["sampling_seed"] + 1
    source = source / f"N{n}"
    training = source / "training"
    with np.load(training / "data.npz") as saved:
        validation_paths = saved["val"]
    reference_long = urn.sample_trajectory(STATIONARY_STEPS, n, np.random.default_rng(seed)).states
    dtype = torch.float32 if config["rollout_dtype"] == "float32" else torch.float64

    with np.load(source / "rollouts.npz") as archive:
        reference_paths = archive["exact_simulator"]
        for update in config["train_steps"]:
            first_dir = output / chart_directory(n, update, horizons[0])
            first_dir.mkdir(parents=True, exist_ok=True)
            model = load_model(n, torch_path=training / f"step_{update}.pt")
            diagnostics = transition_diagnostics(model, validation_paths, n)
            save_transition_graph(n, diagnostics, first_dir, checkpoint=update)
            save_training_graph(training / "results.json", first_dir, checkpoint=update, n=n)
            model.to(device=device, dtype=dtype)
            model_long = generate(model, 1, STATIONARY_STEPS, n, seed)[0]
            model_paths = archive[f"step_{update}"]
            long_paths = {"MicroGPT": model_long, "Exact simulator": reference_long}
            for steps in horizons:
                directory = output / chart_directory(n, update, steps)
                if directory != first_dir:
                    directory.mkdir(parents=True, exist_ok=True)
                    for name in ("training_loss.png", "transition_probabilities.png"):
                        copyfile(first_dir / name, directory / name)
                paths = {"MicroGPT": model_paths[:, :steps + 1],
                         "Exact simulator": reference_paths[:, :steps + 1]}
                save_comparison_graph(urn, paths, long_paths, theory[steps], mean[:steps + 1],
                                      BURN_IN, directory, checkpoint=update)
            print(f"N={n}, update={update}: saved {len(horizons)} sets of charts", flush=True)


def write_index(output, config):
    nav = " · ".join(f'<a href="#n{n}">N={n:,}</a>' for n in config["n"])
    horizons = config["walk_steps"]
    columns = "".join(f'<th scope="col">生成 {steps:,} 步</th>' for steps in horizons)
    sections = []
    for n in config["n"]:
        rows = []
        for update in config["train_steps"]:
            first = chart_directory(n, update, horizons[0]).as_posix()
            cells = ([f'<th scope="row">{update:,}</th>',
                      f'<td><a href="{first}/training_loss.png">训练损失</a> · '
                      f'<a href="{first}/transition_probabilities.png">转移概率</a></td>'])
            for steps in horizons:
                directory = chart_directory(n, update, steps).as_posix()
                cells.append(f'<td><a href="{directory}/comparison.png" '
                             f'aria-label="N={n}，训练 {update} 次，生成 {steps} 步的轨迹对比">轨迹对比</a></td>')
            rows.append('<tr>' + ''.join(cells) + '</tr>')
        sections.append(f'<section id="n{n}"><h2>N = {n:,}</h2><div class="table-wrap"><table>'
                        f'<thead><tr><th scope="col">训练更新次数</th><th scope="col">训练诊断</th>{columns}'
                        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>')
    html = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ehrenfest 实验图表</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ max-width: 72rem; margin: 0 auto; padding: 2rem 1rem 4rem;
          font: 1rem/1.6 system-ui, sans-serif; color: #172b38; background: #f8fafb; }}
  h1 {{ margin: 0; }}
  p {{ max-width: 48rem; }}
  section {{ margin-top: 2rem; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; background: white; }}
  th, td {{ padding: .55rem .75rem; text-align: left; border-bottom: 1px solid #dce4e9;
            white-space: nowrap; }}
  thead {{ background: #e8f0f5; }}
  a {{ color: #005993; text-underline-offset: 3px; }}
  a:focus-visible {{ outline: 2px solid currentColor; outline-offset: 3px; }}
</style>
<h1>Ehrenfest 实验图表</h1>
<p>每个检查点有 {config['paths_per_checkpoint']:,} 条生成轨迹。训练损失和转移概率由球数与训练更新次数决定，
   同一行的各个生成长度共用这两张图。轨迹图右下角使用 {STATIONARY_STEPS:,} 步的单独轨迹，舍弃前 {BURN_IN:,} 步后与理论平稳分布比较。</p>
<nav aria-label="按球数跳转">{nav}</nav>
{"".join(sections)}
</html>
"""
    (output / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path("results_sweep"))
    parser.add_argument("--out", type=Path, help="defaults to the sweep's figures directory")
    args = parser.parse_args()
    config = json.loads((args.sweep / "config.json").read_text(encoding="utf-8"))
    output = args.out or args.sweep / "figures"
    device = torch.device(config["rollout_device"] if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    for n in config["n"]:
        plot_ball_count(n, args.sweep, output, config, device)
    write_index(output, config)


if __name__ == "__main__":
    main()
