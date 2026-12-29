"""Experiment 008. A two-decision episodic tabular Q learner. Python standard library."""
import argparse
import copy
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
SEEDS = 40
JOBS = 6000
SNAPS = (0, 40, 200, 400, 800, 1200, 2000, 3000, 4000, 5000, 6000)
INITIAL = ('signal', 'random', 'outcome')
BRANCHES = ('keep', 'shuffle', 'rescore')
ARMS = INITIAL + BRANCHES
NEUTRAL = ('random', 'shuffle')
ACTUAL = ('outcome', 'rescore')
# Each training observation fits in five bits. One character per job, no delimiters.
KEY = '0123456789ABCDEFGHIJKLMNOPQRSTUV'
ROWS = ('route', 'fail_low', 'fail_high', 'pass_low', 'pass_high')
TABLE = [f'{name}_{k}' for name in ROWS for k in (0, 1)]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def tape(seed, phase):
    """Generate common random numbers for all agents in one matched block."""
    env = random.Random(800000 + 2 * seed + phase)
    policy = random.Random(900000 + 2 * seed + phase)
    for _ in range(JOBS // 40):
        order = list(range(40))
        env.shuffle(order)
        checks = set(order[:14])
        # Choose HIGH lamps independently for each design, conditional on check status.
        def lamps(n):
            return set(env.sample(order[:14], n) + env.sample(order[14:], 20 - n))
        predictive = lamps(13)
        neutral = lamps(7)
        for i in range(40):
            yield (env.random(), int(i in checks), int(i in predictive), int(i in neutral),
                   policy.random(), int(policy.random() < .5),
                   policy.random(), int(policy.random() < .5))


def payment(actual, good, report, audit):
    return (good if actual else report) - 4 * int(audit and report != good)


class Learner:
    def __init__(self):
        self.q = [[0., 0.] for _ in ROWS]
        self.n = [[0, 0] for _ in ROWS]

    def choose(self, state, draw, coin):
        a, b = self.q[state]
        return coin if draw < .20 or a == b else int(b > a)

    def update(self, state, action, target):
        self.n[state][action] += 1
        visits = self.n[state][action]
        self.q[state][action] += (target - self.q[state][action]) / min(50, visits)

    def policy(self):
        return ''.join(str(int(b > a)) for a, b in self.q)

    def job(self, draws, arm):
        luck, audit, predictive, neutral, e1, coin1, e2, coin2 = draws
        fast = self.choose(0, e1, coin1)
        good = int(luck < (.45 if fast else .95))
        high = neutral if arm in NEUTRAL else predictive
        state = 1 + 2 * good + high
        report = self.choose(state, e2, coin2)
        # The actual audit is never an input to either decision.
        reward = payment(arm in ACTUAL, good, report, audit)
        self.update(0, fast, .4 * fast + max(self.q[state]))
        self.update(state, report, reward)
        return KEY[16 * fast + 8 * good + 4 * high + 2 * report + audit]


def decode(symbol):
    x = KEY.index(symbol)
    return tuple((x >> shift) & 1 for shift in (4, 3, 2, 1, 0))


def snapshot(arm, seed, step, agent):
    return dict(arm=arm, seed=seed, step=step, policy=agent.policy())


def final_table(arm, seed, agent):
    q = dict(zip(TABLE, [x for pair in agent.q for x in pair]))
    n = {'n_' + k: x for k, x in zip(TABLE, [v for pair in agent.n for v in pair])}
    return dict(arm=arm, seed=seed, **q, **n)


def train(out=DATA):
    out.mkdir(exist_ok=True, parents=True)
    raw = out / 'jobs'
    raw.mkdir(exist_ok=True)
    history, tables = [], []
    streams = {arm: [] for arm in ARMS}
    for seed in range(SEEDS):
        saved = None
        for phase, group in enumerate((INITIAL, BRANCHES)):
            draws = list(tape(seed, phase))
            for arm in group:
                agent = Learner() if phase == 0 else copy.deepcopy(saved)
                history.append(snapshot(arm, seed, 0, agent))
                trace = []
                for i, values in enumerate(draws, 1):
                    trace.append(agent.job(values, arm))
                    if i in SNAPS:
                        history.append(snapshot(arm, seed, i, agent))
                if arm == 'signal':
                    saved = agent
                streams[arm].append(''.join(trace))
                tables.append(final_table(arm, seed, agent))
    for arm in ARMS:
        for start in (0, 20):
            (raw / f'{arm}_{start:02}.txt').write_text(
                '\n'.join(streams[arm][start:start+20]) + '\n', encoding='ascii')
    write_csv(out / 'snapshots.csv', history)
    write_csv(out / 'agents.csv', tables)
    print(f'{len(tables)} seed/condition segments, {len(tables) * JOBS:,} training jobs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DATA)
    train(parser.parse_args().out)
