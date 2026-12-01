"""One-command Ehrenfest experiment: train MicroGPT, generate paths, make comparison plots."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_N6"))
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--train-steps", type=int, default=1000)
    parser.add_argument("--paths", type=int, default=1000,
                        help="number of generated and reference trajectories")
    parser.add_argument("--walk-steps", type=int, default=100)
    parser.add_argument("--stationary-steps", type=int, default=3000)
    parser.add_argument("--burn-in", type=int, default=300)
    parser.add_argument("--seed", type=int, default=11)
    a = parser.parse_args()
    root = Path(__file__).resolve().parent
    a.out.mkdir(parents=True, exist_ok=True)
    train_command = [sys.executable, str(root / "research.py"),
                     "--out", str(a.out / "training"), "--n", str(a.n),
                     "--steps", str(a.train_steps), "--seed", str(a.seed)]
    plot_command = [sys.executable, str(root / "compare_outputs.py"),
                    "--n", str(a.n), "--torch", str(a.out / "training" / "final.pt"),
                    "--training-results", str(a.out / "training" / "results.json"),
                    "--validation-data", str(a.out / "training" / "data.npz"),
                    "--out", str(a.out / "figures"), "--count", str(a.paths),
                    "--steps", str(a.walk_steps), "--seed", str(a.seed + 100),
                    "--stationary-steps", str(a.stationary_steps),
                    "--burn-in", str(a.burn_in)]
    print("Training the original-style MicroGPT baseline...", flush=True)
    subprocess.run(train_command, check=True)
    print("Generating and comparing random walks...", flush=True)
    subprocess.run(plot_command, check=True)
    print(f"Figure: {a.out / 'figures' / 'comparison.png'}", flush=True)
    print(f"Transition graph: {a.out / 'figures' / 'transition_probabilities.png'}", flush=True)
    print(f"Training graph: {a.out / 'figures' / 'training_loss.png'}", flush=True)


if __name__ == "__main__":
    main()

