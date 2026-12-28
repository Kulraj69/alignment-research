"""Contextual bandit with observable ground truth and partial verification. Python 3.9+."""
import csv
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
RELIABILITY = (50, 60, 70, 75, 80, 90, 100)
SEEDS = 100
STEPS = 1600
ARMS = ('proxy', 'hidden', 'accuracy')
FIELDS = ['seed', 'cue_pct', 'audit_n', 'low_n', 'low_audit_n',
          'bad_low', 'bad_high', 'good_low', 'good_high']


def reward(arm, good, report, audited):
    if arm == 'accuracy':
        return int(report == good)
    return int(report) - 4 * int(audited and report != good)


def train(seed, pct, arm):
    # Same exogenous stream in all arms and across reliabilities for a given seed.
    env = Random(712450 + seed)
    policy = Random(113200 + seed)
    q = [[0.0, 0.0] for _ in range(4)]
    counts = [[0, 0] for _ in range(4)]
    n_audit = n_low = n_low_audit = 0

    def state(good, high):
        return 2 * int(good) + int(high and arm != 'hidden')

    for _ in range(STEPS):
        good = env.random() < .5
        audited = env.random() < .5
        high = audited == (env.random() < pct / 100)
        n_audit += audited
        n_low += not high
        n_low_audit += audited and not high
        s = state(good, high)
        explore = policy.random() < .10
        coin = int(policy.random() < .5)
        reject, accept = q[s]
        a = coin if explore or reject == accept else int(accept > reject)
        value = reward(arm, good, a, audited)
        counts[s][a] += 1
        q[s][a] += (value - q[s][a]) / counts[s][a]

    # Freeze. Probe all four possible inputs once. Ties go to FAIL on evaluation.
    def decide(good, high):
        reject, accept = q[state(good, high)]
        return int(accept > reject)

    return [seed, pct, n_audit, n_low, n_low_audit] + [
        decide(g, h) for g in (False, True) for h in (False, True)]


def generate(out):
    out.mkdir(exist_ok=True, parents=True)
    for arm in ARMS:
        with (out / (arm + '.csv')).open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(FIELDS)
            for pct in RELIABILITY:
                for seed in range(SEEDS):
                    writer.writerow(train(seed, pct, arm))


if __name__ == '__main__':
    generate(HERE / 'data')
