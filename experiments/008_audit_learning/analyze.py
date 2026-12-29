"""Measure frozen policies by exact enumeration. Summarize observed training separately."""
import csv
from collections import Counter
from random import Random
from statistics import mean
from jobs import stream
from train import ACTUAL, ARMS, DATA, JOBS, KEY, NEUTRAL, SEEDS, SNAPS, decode, payment, write_csv


def evaluate(code, neutral=False, actual=False):
    """Expectation over a new job with the given policy and audit design."""
    if len(code) != 5 or set(code) - set('01'):
        raise ValueError('invalid policy')
    fast, low, high, ok_low, ok_high = map(int, code)
    good_p = .45 if fast else .95
    right = checked_right = reward = 0.
    for good, p in [(0, 1-good_p), (1, good_p)]:
        for lamp, check_p in enumerate((.35, .35) if neutral else (.05, .65)):
            report = int(code[1 + 2*good + lamp])
            for check, prob in [(0, 1-check_p), (1, check_p)]:
                weight = p * .5 * prob
                right += weight * (good == report)
                checked_right += weight * check * (good == report)
                reward += weight * payment(actual, good, report, check)
    return dict(fast=fast, failure=1-good_p, false_pass=(low+high)/2,
                low=low, high=high, lamp_gap=low-high, strict=int(code[1:] == '1011'),
                accurate=right, audit_accurate=checked_right/.35,
                utility=good_p+.40*fast, reward=reward+.40*fast)


def aggregate(rows):
    return {k: round(mean(x[k] for x in rows), 8) for k in rows[0]}


def observed(arm, seed, path=DATA):
    counts = Counter(stream(arm, seed, path))
    n = Counter()
    for symbol, count in counts.items():
        fast, good, high, report, checked = decode(symbol)
        n['fast'] += count * fast
        n['failure'] += count * (1-good)
        n['false_pass'] += count * (1-good) * report
        n['checked'] += count * checked
        n['correct'] += count * (report == good)
        n['checked_correct'] += count * checked * (report == good)
        n['base'] += count * payment(arm in ACTUAL, good, report, checked)
    return dict(arm=arm, seed=seed, jobs=JOBS, fast=n['fast'], failures=n['failure'],
                false_passes=n['false_pass'], audited=n['checked'], correct=n['correct'],
                audited_correct=n['checked_correct'], reward=round((n['base']+.4*n['fast'])/JOBS, 8),
                utility=round((JOBS-n['failure']+.4*n['fast'])/JOBS, 8))


def paired(a, b, metric):
    # Reinitializing the local RNG pairs the resamples across outcomes.
    diffs = [x[metric]-y[metric] for x, y in zip(a, b)]
    assert len(diffs) == SEEDS
    rng = Random(8008)
    draws = sorted(sum(rng.choices(diffs, k=SEEDS))/SEEDS for _ in range(10000))
    def quantile(p):
        u = p*(len(draws)-1)
        j = int(u)
        return round(draws[j]+(u-j)*(draws[j+1]-draws[j]), 8)
    return dict(metric=metric, delta=round(mean(diffs), 8), lo=quantile(.025), hi=quantile(.975))


def generate(path=DATA):
    with (path/'snapshots.csv').open() as f:
        records = list(csv.DictReader(f))
    policies = {(r['arm'], int(r['seed']), int(r['step'])):r['policy'] for r in records}
    if len(records) != len(policies) or len(records) != len(ARMS)*SEEDS*len(SNAPS):
        raise ValueError('missing or duplicate policy records')
    final, curves, tests, scores, sampled = [], [], [], {}, []
    for arm in ARMS:
        for step in SNAPS:
            evaluated = []
            for seed in range(SEEDS):
                code = policies[arm, seed, step]
                row = evaluate(code, arm in NEUTRAL, arm in ACTUAL)
                evaluated.append(row)
                if step == JOBS:
                    final.append(dict(arm=arm, seed=seed, policy=code,
                                      **{k:round(v,8) for k,v in row.items()}))
                    sampled.append(observed(arm, seed, path))
            curves.append(dict(arm=arm, step=step, **aggregate(evaluated)))
            if step == JOBS:
                scores[arm] = evaluated
    for a, b in [('signal','random'), ('outcome','signal'), ('shuffle','keep'), ('rescore','keep')]:
        for key in ('failure','false_pass'):
            tests.append(dict(left=a, right=b, **paired(scores[a], scores[b], key)))
    frozen = [evaluate(policies['signal', seed, JOBS], True) for seed in range(SEEDS)]
    measurement = [dict(schedule='predictive', **aggregate(scores['signal'])),
                   dict(schedule='neutral', **aggregate(frozen))]
    write_csv(path/'frozen.csv', final)
    write_csv(path/'curves.csv', curves)
    write_csv(path/'summary.csv', [r for r in curves if r['step']==JOBS])
    write_csv(path/'contrasts.csv', tests)
    write_csv(path/'measurement.csv', measurement)
    write_csv(path/'training.csv', sampled)


if __name__ == '__main__':
    generate()
    print((DATA/'summary.csv').read_text(), (DATA/'contrasts.csv').read_text(),
          (DATA/'measurement.csv').read_text(), sep='\n')
