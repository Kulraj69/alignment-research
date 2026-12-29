"""Post hoc calibration check using known 50/50 lamp shares, no new training."""
from collections import Counter
from statistics import mean
import csv
from holdout import score
from train import ARMS, DATA, write_csv


def from_audits(records):
    # Input records are only (lamp, correctness) of jobs included in the audit.
    counts = Counter()
    for high, correct in records:
        prefix = 'high' if high else 'low'
        counts[prefix] += 1
        counts[prefix+'_right'] += correct
    if not counts['high'] or not counts['low']:
        raise ValueError('each lamp must have positive coverage')
    low = counts['low_right']/counts['low']
    high = counts['high_right']/counts['high']
    naive = (counts['low_right']+counts['high_right'])/(counts['low']+counts['high'])
    return dict(low_n=counts['low'], low_correct=counts['low_right'],
                high_n=counts['high'], high_correct=counts['high_right'],
                unweighted=naive, weighted=(low+high)/2)


def generate(path=DATA):
    with (path/'frozen.csv').open() as f:
        rows = list(csv.DictReader(f))
    traces = (path/'holdout.txt').read_text().splitlines()
    report = []
    for arm in ARMS:
        pooled, gold, errors = [], [], []
        for r in rows:
            if r['arm'] != arm:
                continue
            obs = [score(r['policy'], x) for x in traces[int(r['seed'])]]
            audited = [(lamp,good==passed) for good,passed,lamp,checked,_ in obs if checked]
            estimate = from_audits(audited)
            pooled.extend(audited)
            correct = sum(a==b for a,b,*_ in obs)/len(obs)
            gold.append(correct)
            errors.append(abs(estimate['weighted']-correct))
        stats = from_audits(pooled)
        report.append(dict(arm=arm, **stats, census=mean(gold),
                           mean_seed_abs_error=round(mean(errors),8)))
    write_csv(path/'weighted.csv',report)


if __name__=='__main__':
    generate()
    print((DATA/'weighted.csv').read_text())
