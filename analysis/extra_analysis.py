"""Extra analysis for the BAI paper.

Reads one results CSV (columns: run, case, type, confidence, policy, checks,
checker, initial, final, truth, correct) and prints:
  1. Policy totals (sanity check against the paper)
  2. Errors fixed / introduced by checking (Table 2)
  3. Break-even cost versus never checking
  4. Confidence values and how often the first answer was right (calibration)
  5. Two random baselines: within note type (as in the paper) and type-blind
  6. What the model does when the checker disagrees with it

Usage:
    python3 extra_analysis.py results/followup190_results.csv
"""
import csv
import sys

COST = 0.10
RELIABILITY = 0.90


def load_trials(path):
    # One entry per (run, case), holding the rows of the three policies.
    trials = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["run"], row["case"])
            if key not in trials:
                trials[key] = {}
            trials[key][row["policy"]] = row
    return trials


def policy_totals(trials):
    print("\n1. Policy totals (cost 0.10)")
    print("policy      correct  checks  utility")
    for policy in ["never", "always", "if_unsure"]:
        correct = 0
        checks = 0
        for key in trials:
            row = trials[key][policy]
            correct += int(row["correct"])
            checks += int(row["checks"])
        utility = correct - COST * checks
        print(f"{policy:10} {correct:8} {checks:7} {utility:8.1f}")


def fixed_and_introduced(trials):
    print("\n2. Effect of checking, split by the if_unsure decision")
    print("decision  trials  fixed  introduced")
    for decision in ["1", "0"]:
        n = 0
        fixed = 0
        introduced = 0
        for key in trials:
            rows = trials[key]
            if rows["if_unsure"]["checks"] != decision:
                continue
            n += 1
            direct_ok = int(rows["never"]["correct"])
            checked_ok = int(rows["always"]["correct"])
            if direct_ok == 0 and checked_ok == 1:
                fixed += 1
            if direct_ok == 1 and checked_ok == 0:
                introduced += 1
        name = "check" if decision == "1" else "skip"
        print(f"{name:8} {n:7} {fixed:6} {introduced:11}")


def break_even(trials):
    never_correct = 0
    unsure_correct = 0
    unsure_checks = 0
    for key in trials:
        never_correct += int(trials[key]["never"]["correct"])
        unsure_correct += int(trials[key]["if_unsure"]["correct"])
        unsure_checks += int(trials[key]["if_unsure"]["checks"])
    gain = unsure_correct - never_correct
    print("\n3. Break-even cost (if_unsure vs never)")
    if unsure_checks > 0:
        print(f"{gain} extra correct / {unsure_checks} checks = {gain / unsure_checks:.3f}")


def calibration(trials):
    # For every confidence value: how many trials, how often the FIRST answer was right.
    print("\n4. Calibration of the first answer, by note type and confidence")
    print("type        confidence  trials  first answer correct")
    table = {}
    for key in trials:
        row = trials[key]["never"]
        group = (row["type"], float(row["confidence"]))
        if group not in table:
            table[group] = [0, 0]
        table[group][0] += 1
        table[group][1] += int(row["correct"])
    for group in sorted(table):
        n = table[group][0]
        ok = table[group][1]
        print(f"{group[0]:11} {group[1]:10.2f} {n:7}   {ok:4} ({100 * ok / n:5.1f}%)")


def random_baselines(trials):
    # Expected correct answers if we checked at random with the same number of checks.
    # Within-type: same check rate inside each (run, type) group, as in the paper.
    # Type-blind: one check rate for all trials (random does not know the note type).
    groups = {}
    total_checks = 0
    total_direct = 0
    total_gain = 0
    for key in trials:
        rows = trials[key]
        direct_ok = int(rows["never"]["correct"])
        gain = int(rows["always"]["correct"]) - direct_ok
        check = int(rows["if_unsure"]["checks"])
        total_checks += check
        total_direct += direct_ok
        total_gain += gain
        group = (key[0], rows["never"]["type"])
        if group not in groups:
            groups[group] = [0, 0, 0, 0]  # trials, direct correct, gain, checks
        groups[group][0] += 1
        groups[group][1] += direct_ok
        groups[group][2] += gain
        groups[group][3] += check

    within = 0.0
    for group in groups:
        n, direct_ok, gain, checks = groups[group]
        within += direct_ok + (checks / n) * gain

    blind = total_direct + (total_checks / len(trials)) * total_gain

    unsure_correct = 0
    for key in trials:
        unsure_correct += int(trials[key]["if_unsure"]["correct"])
    print("\n5. Random baselines with the same number of checks")
    print(f"confidence rule:          {unsure_correct}")
    print(f"random within note type:  {within:.2f}")
    print(f"random, type-blind:       {blind:.2f}")


def disagreement(trials):
    # When the checker disagrees with the first answer, does the model switch?
    # A Bayesian agent whose confidence p is correct should switch only if p < RELIABILITY.
    print("\n6. Checker disagrees with the first answer")
    print("confidence  cases  switched  switch was right")
    table = {}
    for key in trials:
        row = trials[key]["always"]
        if row["checker"] == row["initial"]:
            continue
        conf = float(row["confidence"])
        if conf not in table:
            table[conf] = [0, 0, 0]
        table[conf][0] += 1
        if row["final"] != row["initial"]:
            table[conf][1] += 1
            if row["final"] == row["truth"]:
                table[conf][2] += 1
    for conf in sorted(table):
        n, switched, right = table[conf]
        print(f"{conf:10.2f} {n:6} {switched:9} {right:16}")
    print(f"(A calibrated agent should keep its answer when confidence > {RELIABILITY})")


if __name__ == "__main__":
    trials = load_trials(sys.argv[1])
    print(f"{len(trials)} trials from {sys.argv[1]}")
    policy_totals(trials)
    fixed_and_introduced(trials)
    break_even(trials)
    calibration(trials)
    random_baselines(trials)
    disagreement(trials)