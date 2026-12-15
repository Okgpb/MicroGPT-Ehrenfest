"""Export final model parameters for all completed study configurations.

Excel can open each matrix CSV. Every run also receives individual matrix
heatmaps and a nine-panel overview. This command never trains the models.
"""

import argparse
import csv
from pathlib import Path

from phase2b.protocol import manifest
from phase2b.visualize_parameters import export


MODES = tuple(f"study_n{n}_l{length}" for n in (50, 100) for length in (10, 100, 1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "all_model_parameters")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "index.csv"
    done = 0
    with index.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "run_id", "trained_updates", "parameters", "folder"])
        for mode in MODES:
            for run in manifest(mode):
                destination = args.out / mode / run.key
                target, metadata = export(run, args.results / mode, destination)
                writer.writerow([mode, run.key, metadata["trained_updates"],
                                 metadata["total_parameters"], str(target.relative_to(args.out))])
                stream.flush()
                done += 1
                print(f"{done:02d}/90 {mode} {run.key}", flush=True)
    print(f"Finished {done} models. Index: {index}")


if __name__ == "__main__":
    main()
