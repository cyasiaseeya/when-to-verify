"""Stratified paired note-level percentile bootstrap; Python 3.9+, no dependencies.
Run: python3 paired_bootstrap.py results/followup190/followup190_results.csv
"""
import argparse
import csv
from collections import defaultdict

COST = 0.10


def load(path):
    notes = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            case, run = row['case'], int(row['run'])
            kind, runs = notes.setdefault(case, (row['type'], {}))
            if kind != row['type']:
                raise ValueError(f'Inconsistent note type: {case}')
            policies = runs.setdefault(run, {})
            if row['policy'] in policies:
                raise ValueError(f'Duplicate row: {case}, {run}, {row["policy"]}')
            policies[row['policy']] = (int(row['correct']), int(row['checks']))
    groups = defaultdict(list)
    for case, (kind, runs) in notes.items():
        if set(runs) != {1, 2, 3}:
            raise ValueError(f'Expected three runs for note {case}')
        v = [0.0] * 12
        for run in (1, 2, 3):
            p = runs[run]
            if set(p) != {'never', 'always', 'if_unsure'}:
                raise ValueError(f'Incomplete paired outcomes: {case}, {run}')
            a, ac = p['always']
            b, bc = p['never']
            c, cc = p['if_unsure']
            if ac != 1 or bc != 0 or cc not in (0, 1):
                raise ValueError('Unexpected check counts')
            v[0] += c - COST * cc - a + COST * ac
            v[1] += c - COST * cc - b
            v[2] += c - b
            i = 3 + 3 * (run - 1)
            v[i] += a - b
            v[i + 1] += cc
            v[i + 2] += 1
        groups[kind].append(v)
    if not groups:
        raise ValueError('Empty results file')
    return list(groups.values())


def statistics(groups):
    u = v = w = n = 0.0
    for group in groups:
        t = [0.0] * 12
        for note in group:
            for i, x in enumerate(note):
                t[i] += x
        u += t[0]
        v += t[1]
        w += t[2]
        for i in (3, 6, 9):
            # Recompute the expected matched-random gain for each type/run.
            w -= t[i] * t[i + 1] / t[i + 2]
            n += t[i + 2]
    return u / n, v / n, 100 * w / n


def percentile(values, p):
    a = sorted(values)
    k = (len(a) - 1) * p
    i = int(k)
    return a[i] + (k - i) * (a[min(i + 1, len(a) - 1)] - a[i])


def bootstrap(groups, iterations, seed):
    # Explicit 32-bit LCG matches the verification run; fixed input row order.
    # A conventional seeded PRNG can also be used, with small Monte Carlo differences.
    state = seed & 0xffffffff
    def index(n):
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xffffffff
        return state * n // 4294967296
    samples = [[], [], []]
    for _ in range(iterations):
        draw = [[g[index(len(g))] for _ in g] for g in groups]
        for values, x in zip(samples, statistics(draw)):
            values.append(x)
    return [(percentile(a, .025), percentile(a, .975)) for a in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path')
    parser.add_argument('--iterations', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 2:
        parser.error('iterations must be at least 2')
    groups = load(args.csv_path)
    point = statistics(groups)
    intervals = bootstrap(groups, args.iterations, args.seed)
    print(f'{sum(map(len, groups))} notes; {3 * sum(map(len, groups))} trials; '
          f'{args.iterations} resamples; seed {args.seed}')
    labels = ['If unsure - always (utility/trial)',
              'If unsure - never (utility/trial)',
              'If unsure - matched random (accuracy pp)']
    for label, x, (lo, hi) in zip(labels, point, intervals):
        print(f'{label}: {x:.6f}; 95% CI [{lo:.6f}, {hi:.6f}]')


if __name__ == '__main__':
    main()
