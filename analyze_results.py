"""Summarize paired outcomes. Place beside run.py and run with Python 3."""
import csv
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
COST = 0.10


def summarize(filename):
    trials = defaultdict(dict)
    with (RESULTS / filename).open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = row["run"], row["case"]
            if row["policy"] in trials[key]:
                raise ValueError(f"Duplicate policy for trial {key}")
            trials[key][row["policy"]] = row

    totals = defaultdict(lambda: [0, 0])
    strata = defaultdict(list)
    for (run, case), rows in trials.items():
        direct = int(rows["never"]["correct"])
        checked = int(rows["always"]["correct"])
        kind = rows["never"]["type"]
        for policy in ("never", "always", "if_unsure"):
            totals[policy][0] += int(rows[policy]["correct"])
            totals[policy][1] += int(rows[policy]["checks"])
        use_label = kind == "unresolved"
        totals["unresolved label"][0] += checked if use_label else direct
        totals["unresolved label"][1] += int(use_label)
        strata[run, kind].append((direct, checked - direct, int(rows["if_unsure"]["checks"])))

    for group in strata.values():
        budget = sum(check for _, _, check in group)
        probability = budget / len(group)
        # Uniform sampling without replacement gives every trial this inclusion probability.
        totals["matched random"][0] += sum(direct + probability * gain for direct, gain, _ in group)
        totals["matched random"][1] += budget

    print(f"\n{filename} ({len(trials)} trials, cost {COST:.2f})")
    print(f"{'Policy':18} {'Correct':>8} {'Checks':>8} {'Utility':>9}")
    for policy, (correct, checks) in totals.items():
        print(f"{policy:18} {correct:8.2f} {checks:8d} {correct - COST * checks:9.2f}")


if __name__ == "__main__":
    for filename in ("main_results.csv", "followup190_results.csv"):
        summarize(filename)
