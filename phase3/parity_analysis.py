"""Pairwise seed summaries and auditable percentage refinement proposals."""

from collections import defaultdict

import numpy as np


ROLLOUT_METRICS = ("terminal_tv", "wrong_terminal_parity_rate", "first_step_tv",
                   "illegal_transition_rate", "fraction_with_illegal", "residual_tv")


def summarize_starts(rows, n):
    summary = {"starts_completed": len(rows),
               "even_starts_completed": sum(row["testing_start"] % 2 == 0 for row in rows),
               "odd_starts_completed": sum(row["testing_start"] % 2 == 1 for row in rows)}
    for group, selected in (("all", rows), ("even", [r for r in rows if r["testing_start"] % 2 == 0]),
                            ("odd", [r for r in rows if r["testing_start"] % 2])):
        for metric in ROLLOUT_METRICS:
            values = [r[metric] for r in selected]
            summary[f"{group}_{metric}"] = float(np.mean(values)) if values else None
    # Partial start samples remain visible with their counts. Only a full grid defines the gap.
    complete = {r["testing_start"] for r in rows} == set(range(n + 1))
    gap = summary["odd_terminal_tv"] - summary["even_terminal_tv"] if complete else None
    return {**summary, "all_starts_complete": complete, "signed_gap": gap,
            "absolute_gap": abs(gap) if gap is not None else None}


RULE = ("Earliest evaluated percentage where the mean of per-seed absolute terminal-TV gaps "
        "is at most 20% of the 0% mean and all three matched seeds improve absolute gap, "
        "common-history state-balanced TV and common-history state-balanced wrong next-state parity mass. "
        "The 0% mean absolute gap must be positive. A threshold is an operational criterion.")


def threshold_analysis(seed_rows, groups, seeds, horizon):
    outcome = {}
    for group, percentages in groups.items():
        by_percentage = defaultdict(dict)
        for r in seed_rows:
            if (r["experiment"] == group and r["horizon"] == horizon and r["all_starts_complete"]
                    and all(r.get(key) is not None for key in ("common_tv", "wrong_next_parity_mass"))):
                by_percentage[r["percentage"]][r["seed"]] = r
        complete = {p: per for p, per in by_percentage.items() if set(per) == set(seeds)}
        status = {"rule": RULE, "complete_percentages": sorted(complete), "candidate": None,
                  "reversals": [], "local_changes": [], "coarse_complete": set(percentages) <= complete.keys()}
        fields = ("signed_gap", "absolute_gap", "wrong_next_parity_mass", "common_tv")
        means = {p: {k: float(np.mean([r[k] for r in per.values()])) for k in fields}
                 for p, per in complete.items()}
        levels = sorted(means)
        base_gap = means.get(0, {}).get("absolute_gap", 0)
        if status["coarse_complete"] and base_gap > 0:
            for index, p in enumerate(levels[1:], start=1):
                paired = {seed: {key: complete[p][seed][key] - complete[0][seed][key]
                                 for key in fields[1:]} for seed in seeds}
                if (means[p]["absolute_gap"] <= .2 * base_gap
                        and all(all(delta < 0 for delta in s.values()) for s in paired.values())):
                    status["candidate"] = {"percentage": p, "previous_evaluated": levels[index - 1],
                                           "mean_absolute_gap": means[p]["absolute_gap"],
                                           "baseline_mean_absolute_gap": base_gap, "seed_deltas": paired}
                    break
        for left, right in zip(levels, levels[1:]):
            deltas = {k: means[right][k] - means[left][k] for k in fields}
            row = {"left": left, "right": right, "deltas": deltas,
                   "seed_signed_gap": {seed: [complete[left][seed]["signed_gap"],
                                              complete[right][seed]["signed_gap"]] for seed in seeds}}
            status["local_changes"].append(row)
            if (group == "3B" and (means[left]["signed_gap"] * means[right]["signed_gap"] < 0
                                   or (means[right]["signed_gap"] == 0 and means[left]["signed_gap"] != 0))):
                status["reversals"].append(row)
        outcome[group] = status
    return outcome


def propose_refinements(analysis, existing):
    """Use the strongest measured changes and repeated seed reversals to place new levels."""
    proposed = {}
    for group, info in analysis.items():
        if not info["coarse_complete"]:
            continue
        intervals = defaultdict(list)
        if info["candidate"]:
            candidate = info["candidate"]
            intervals[(candidate["previous_evaluated"], candidate["percentage"])].append("operational threshold")
        for row in info["reversals"]:
            if sum(a * b <= 0 and a != b for a, b in row["seed_signed_gap"].values()) >= 2:
                intervals[(row["left"], row["right"])].append("signed gap reversal in at least two seeds")
        changes = info["local_changes"]
        for key in ("signed_gap", "absolute_gap", "wrong_next_parity_mass", "common_tv"):
            decline = key == "absolute_gap"
            strongest = sorted(changes, key=lambda r: (-r["deltas"][key] if decline
                                                       else abs(r["deltas"][key])), reverse=True)
            if strongest and (strongest[0]["deltas"][key] < 0 if decline else strongest[0]["deltas"][key] != 0):
                row = strongest[0]
                intervals[(row["left"], row["right"])].append(f"largest coarse change in {key}")
        for (left, right), reasons in intervals.items():
            lo, hi = round(left * 10), round(right * 10)
            spacing = 10 if hi - lo > 10 else 5
            for tenths in range(lo + spacing, hi, spacing):
                if (group, tenths) not in existing:
                    row = proposed.setdefault((group, tenths), {"experiment": group, "mixture_tenths": tenths,
                                                                 "percentage": tenths / 10, "reasons": []})
                    row["reasons"].extend({"criterion": reason, "interval_percent": [left, right]}
                                          for reason in reasons)
    return list(proposed.values())
