"""Stage or publish only a complete, independently audited Phase 3 release."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from core.common import read_json, write_json
from core.training import file_hash
from phase3.protocol import RESULTS
from phase3.reporting import write_text


REPOSITORY = "https://github.com/Okgpb/MicroGPT-Ehrenfest"
COMMIT_MESSAGE = "Publish verified Phase 3 random-walk experiments"
SOURCE = Path(__file__).resolve().parent


def ready(root):
    manifest = read_json(root / "experiment_manifest.json")
    status = read_json(root / "experiment_status.json")
    audit = read_json(root / "integrity_audit.json")
    if (manifest["mode"] != "formal" or manifest["base_runs"] != 201
            or manifest["base_configurations"] != 67
            or status["base_configurations_complete"] != 67 or not audit["complete_scope"] or audit["errors"]
            or audit["verified_training"] != status["training_completed"]
            or audit["verified_training"] != manifest["planned_runs"]
            or status["conditional_completed"] != audit["verified_conditional"]
            or audit["verified_conditional"] != manifest["planned_runs"]
            or status["rollouts_completed"] != audit["verified_rollouts"]
            or audit["verified_rollouts"] != manifest["planned_rollouts"]):
        raise ValueError("Publication requires current, complete, error-free formal results")
    expected = {"experiment_manifest.json", "experiment_status.json", "integrity_audit.json", "index.html"}
    markers = read_json(root / "publication_ready.json")
    if set(markers) != expected or any(file_hash(root / name) != digest for name, digest in markers.items()):
        raise ValueError("Rebuild the reports against the completed formal audit before publication")
    return manifest


def release_files(root, manifest):
    for path in SOURCE.iterdir():
        if path.is_file() and (path.suffix in {".py", ".ps1", ".md"} or path.name == ".gitignore"):
            yield path, Path(path.name)
    for path in (SOURCE / "tests").glob("test_*.py"):
        yield path, path.relative_to(SOURCE)
    yield RESULTS / "test_report.md", Path("results/test_report.md")
    for name in ("experiment_manifest.json", "refinement_manifest.json", "experiment_status.json",
                 "integrity_audit.json", "threshold_analysis.json", "hardware.json", "execution_protocol.json",
                 "benchmark_report.md", "index.html", "training_summary.csv", "conditional_probability.csv",
                 "generalization_metrics.csv", "matched_position_diagnostics.csv", "matrix_diagnostics.csv", "percentage_summary.csv",
                 "parity_summary.csv", "alpha_summary.csv"):
        yield root / name, Path("results/formal") / name
    for directory, suffix in (("figures", ".png"), ("reports", ".md")):
        for path in (root / directory).rglob(f"*{suffix}"):
            yield path, Path("results/formal") / path.relative_to(root)
    for run in manifest["runs"]:
        directory = Path(f"experiment{run['experiment'].lower()}") / run["run_id"]
        for name in ("conditional.json", "conditional_probabilities.npz"):
            path = directory / name
            yield root / path, Path("results/formal") / path
        figure = Path("figures/matrices") / f"{run['run_id']}.png"
        if not (root / figure).is_file():
            raise FileNotFoundError(root / figure)


def git(destination, *args):
    return subprocess.check_output(["git", "-C", str(destination), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "formal")
    parser.add_argument("--checkout", type=Path, default=SOURCE.parent / ".phase2-publication")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    root, checkout = args.out.resolve(), args.checkout.resolve()
    manifest = ready(root)
    if git(checkout, "remote", "get-url", "origin").removesuffix(".git") != REPOSITORY:
        raise ValueError(f"Checkout origin must be {REPOSITORY}")
    if git(checkout, "branch", "--show-current") != "main":
        raise ValueError("Select a publication checkout on main")
    if not (checkout / "core" / "model.py").is_file():
        raise ValueError("Merge the shared core into the publication checkout before publishing Phase 3")
    target = checkout / "phase3"
    files = sorted(release_files(root, manifest), key=lambda pair: pair[1].as_posix())
    file_list = sorted([f"phase3/{relative.as_posix()}" for _, relative in files] + ["phase3/PUBLISHED_FILES.txt"])
    staging = git(checkout, "status", "--porcelain", "--untracked-files=all").splitlines()
    if any(line[:3] not in ("A  ", "M  ") or line[3:] not in file_list for line in staging):
        raise ValueError("The publication checkout contains other changes")
    head = git(checkout, "rev-parse", "HEAD")
    pending_push = False
    if args.push:
        remote = git(checkout, "ls-remote", "origin", "refs/heads/main").split()[0]
        if head != remote:
            pending_push = (not staging and git(checkout, "rev-parse", "HEAD^") == remote
                            and git(checkout, "log", "-1", "--format=%s") == COMMIT_MESSAGE
                            and set(git(checkout, "diff", "--name-only", remote, head).splitlines()) == set(file_list))
            if not pending_push:
                raise ValueError("Publication checkout main has diverged from origin")
    previously_staged = {line[3:] for line in staging}
    for file, relative in files:
        if not file.is_file() or file.stat().st_size > 95 * 1024 ** 2:
            raise ValueError(f"Publication file unavailable or exceeds the per-file size budget: {relative}")
        if pending_push or f"phase3/{relative.as_posix()}" in previously_staged:
            expected = target / relative
            if not expected.is_file() or file_hash(expected) != file_hash(file):
                raise ValueError(f"Prepared publication file differs from the verified release: {relative}")
    for source, relative in files:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    write_text(target / "PUBLISHED_FILES.txt", "\n".join(file_list) + "\n")
    subprocess.run(["git", "-C", str(checkout), "add", "--", "phase3"], check=True)
    tracked = git(checkout, "-c", "core.quotePath=false", "ls-files", "--cached", "--", "phase3")
    if set(tracked.splitlines()) != set(file_list):
        raise ValueError("The staged Git inventory differs from the verified release file list")
    if args.push:
        if git(checkout, "diff", "--cached", "--name-only"):
            if pending_push:
                raise ValueError("Pending commit differs from the current release")
            subprocess.run(["git", "-C", str(checkout), "commit", "-m", COMMIT_MESSAGE], check=True)
        subprocess.run(["git", "-C", str(checkout), "push", "origin", "HEAD:refs/heads/main"],
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, check=True)
        digest = git(checkout, "rev-parse", "HEAD")
        url = f"{REPOSITORY}/commit/{digest}"
        write_json(root / "publication_result.json",
                   {"commit": digest, "url": url, "published_file_count": len(file_list),
                    "published_file_list": f"{REPOSITORY}/blob/{digest}/phase3/PUBLISHED_FILES.txt"})
        print(f"{digest}\n{url}")
    print(f"{len(file_list)} files listed in {target / 'PUBLISHED_FILES.txt'}")


if __name__ == "__main__":
    main()
