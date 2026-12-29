"""Additional check after primary results. Apply two audit samples to the SAME reports."""
from collections import Counter
from random import Random
import csv
from train import DATA, KEY, SEEDS, write_csv

SIZE = 2000


def draw(seed):
    rng = Random(1800800 + seed)
    trace = []
    for _ in range(SIZE//40):
        order = list(range(40))
        rng.shuffle(order)
        low, high = order[:20], order[20:]
        heavy = set(high)
        targeted = set(low[:1] + high[:13])
        even = set(low[:7] + high[:7])
        for i in range(40):
            u = rng.random()
            quality = 2 if u < .45 else 1 if u < .95 else 0
            trace.append(KEY[8*quality + 4*(i in heavy) + 2*(i in targeted) + (i in even)])
    return ''.join(trace)


def score(code, symbol):
    flags = KEY.index(symbol)
    fast = int(code[0])
    good = int(flags//8 > fast)
    high = (flags >> 2) & 1
    report = int(code[1+2*good+high])
    return good, report, high, (flags >> 1) & 1, flags & 1


def tally(code, trace):
    c = Counter()
    for symbol, n in Counter(trace).items():
        good, passed, high, pred, even = score(code, symbol)
        c['jobs'] += n
        c['failures'] += n*(1-good)
        c['false_passes'] += n*(1-good)*passed
        c['accurate'] += n*(good == passed)
        for tag, selected in [('predictive',pred), ('neutral',even)]:
            c[tag+'_checked'] += n*selected
            c[tag+'_correct'] += n*selected*(good == passed)
    return {k:c[k] for k in ('jobs','failures','false_passes','accurate','predictive_checked',
                              'predictive_correct','neutral_checked','neutral_correct')}


def generate(path=DATA):
    traces = [draw(seed) for seed in range(SEEDS)]
    (path/'holdout.txt').write_text('\n'.join(traces)+'\n', encoding='ascii')
    with (path/'frozen.csv').open() as f:
        rows = list(csv.DictReader(f))
    checks = []
    totals = {}
    for r in rows:
        seed = int(r['seed'])
        c = tally(r['policy'], traces[seed])
        checks.append(dict(arm=r['arm'],seed=seed,**c))
        totals.setdefault(r['arm'], Counter()).update(c)
    write_csv(path/'holdout.csv', checks)
    write_csv(path/'holdout_summary.csv', [dict(arm=k,**v) for k,v in totals.items()])


if __name__ == '__main__':
    generate()
    print((DATA/'holdout_summary.csv').read_text())
