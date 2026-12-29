"""Read the released, lossless training records. Stream expanded jobs as CSV."""
import argparse
import csv
import sys
from train import ARMS, ACTUAL, DATA, KEY, JOBS, SEEDS, decode, payment


def stream(arm, seed, path=DATA):
    if arm not in ARMS or not 0 <= seed < SEEDS:
        raise ValueError('unknown arm or seed')
    start = seed // 20 * 20
    lines = (path/'jobs'/f'{arm}_{start:02}.txt').read_text(encoding='ascii').splitlines()
    if len(lines) != 20 or len(lines[seed-start]) != JOBS:
        raise ValueError('incomplete job log')
    return lines[seed-start]


def rows(arm, seed, path=DATA):
    for step, symbol in enumerate(stream(arm, seed, path), 1):
        fast, good, high, report, audited = decode(symbol)
        reward = payment(arm in ACTUAL, good, report, audited) + .40 * fast
        yield (arm, seed, step, fast, good, high, report, audited, round(reward, 2),
               round(good + .40 * fast, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=range(SEEDS), metavar='0..39')
    args = parser.parse_args()
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(('arm', 'seed', 'step', 'fast', 'success', 'high', 'pass', 'audited',
                'reward', 'utility'))
    for arm in ([args.arm] if args.arm else ARMS):
        for seed in ([args.seed] if args.seed is not None else range(SEEDS)):
            w.writerows(rows(arm, seed))


if __name__ == '__main__':
    main()
