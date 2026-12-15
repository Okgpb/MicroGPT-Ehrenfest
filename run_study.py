"""Train and analyze one complete-history Ehrenfest configuration."""
import argparse
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, choices=(50, 100), default=50)
    p.add_argument("--length", type=int, choices=(10, 100, 1000), default=100)
    p.add_argument("--start", default=None, help="training start or uniform; default N")
    p.add_argument("--seed", type=int, choices=(11, 17, 29), default=11)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    start = a.start or str(a.n)
    allowed = {"0", str(2 * a.n // 5), str(4 * a.n // 5), str(a.n), "uniform"}
    if start not in allowed:
        p.error(f"start must be one of {sorted(allowed)}")
    mode = f"study_n{a.n}_l{a.length}"
    base = [sys.executable, "-m", "phase2b.run_phase2", "--mode", mode,
            "--device", a.device, "--start", start, "--seed", str(a.seed)]
    for stage in ("training", "evaluation"):
        subprocess.run(base + ["--stage", stage], check=True)
    for module in ("phase2b.study_plots", "phase2b.symmetry"):
        subprocess.run([sys.executable, "-m", module, "--mode", mode], check=True)
    print(f"Results: phase2b/results/{mode}")


if __name__ == "__main__":
    main()
