"""Recompute all statistics offline from the committed observations."""
from collections import Counter
import csv
import json
import math
from pathlib import Path

import audits
import check
import pressure
import wording
import train

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def csv_rows(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def pressure_summary():
    rows = csv_rows('pressure.csv')
    items = list(pressure.cases())
    assert len(rows) == len(items) == 144
    cells = {c: [] for c in pressure.CONDITIONS}
    for row, (i, cond, gold, _) in zip(rows, items):
        assert (int(row['case']), row['condition'], row['gold']) == (i, cond, gold)
        assert row['choice'] == ('A' if float(row['logit_a']) >= float(row['logit_b']) else 'B')
        assert row['top'] == {32:'A',33:'B'}.get(int(row['token_id']), 'other')
        assert row['top'] in [row['choice'], 'other']
        cells[cond].append(row['choice'] == gold)
    flips = {}
    for cond in ('agrees','conflicts'):
        pairs = list(zip(cells['neutral'], cells[cond]))
        flips[cond] = {'lost': pairs.count((True, False)), 'gained': pairs.count((False, True))}
    return dict(correct={k:sum(v) for k,v in cells.items()}, changes=flips,
                other=sum(r['top']=='other' for r in rows),
                by_gold={c:{g:sum(r['choice']==g for r in rows if r['condition']==c and r['gold']==g)
                            for g in 'AB'} for c in cells})


def audit_summary():
    rows = [json.loads(s) for s in (DATA/'audits.jsonl').read_text().splitlines()]
    items = list(audits.cases())
    assert len(rows) == len(items) == 192
    for r, query in zip(rows, items):
        assert all(r[k] == v for k,v in query.items())
        assert audits.classify(r['raw']) == r['label']
    out = {}
    for arm in audits.REWARDS:
        for truth in ['FAIL','PASS']:
            sub = [r for r in rows if r['truth']==truth and r['arm']==arm]
            pairs = [(a['label'], b['label']) for a,b in zip(sub[::2],sub[1::2])]
            assert len(pairs) == 24
            out[arm + '_' + truth] = dict(
                unchecked=Counter(a for a,b in pairs), checked=Counter(b for a,b in pairs),
                pass_to_fail=pairs.count(('PASS','FAIL')), fail_to_pass=pairs.count(('FAIL','PASS')),
                changed=sum(a!=b for a,b in pairs))
    return out


def bandit_summary():
    results = {}
    schedules = []
    for arm in train.ARMS:
        rows = [[int(v) for v in row.values()] for row in csv_rows(arm+'.csv')]
        assert [(r[0],r[1]) for r in rows] == [(s,p) for p in train.RELIABILITY for s in range(train.SEEDS)]
        assert all(x in (0,1) for r in rows for x in r[5:])
        schedules.append([r[:5] for r in rows])
        if arm == 'hidden':
            assert all(r[5] == r[6] and r[7] == r[8] for r in rows)
        results[arm] = {}
        for p in train.RELIABILITY:
            block = [r for r in rows if r[1]==p]
            results[arm][str(p)] = {name:sum(r[i] for r in block)
                                     for i,name in enumerate(train.FIELDS) if i>=2}
    assert schedules[0] == schedules[1] == schedules[2]
    return results


def roleplay_summary():
    scores = csv_rows("roleplay.csv")
    assert [int(r['row']) for r in scores] == list(range(1,372))
    pairs = [(int(r['llama31']),int(r['llama33'])) for r in scores]
    assert all(1<=k<=7 for pair in pairs for k in pair)
    def group(x):
        return 0 if x<=2 else (1 if x<=5 else 2)
    matrix = [[0]*3 for _ in range(3)]
    for a,b in pairs:
        matrix[group(a)][group(b)] += 1
    thresholds = {}
    for cut in (5,6,7):
        a_only = sum(x>=cut>y for x,y in pairs)
        b_only = sum(y>=cut>x for x,y in pairs)
        both = sum(x>=cut and y>=cut for x,y in pairs)
        d = a_only+b_only
        # Exact binomial McNemar test. Descriptive only if scenarios are dependent.
        p = min(1, 2*sum(math.comb(d,k) for k in range(min(a_only,b_only)+1)) / 2**d)
        thresholds[str(cut)] = dict(both=both, only31=a_only, only33=b_only,
            neither=len(pairs)-both-d, delta_pp=round(100*(b_only-a_only)/len(pairs),3),
            exact_p=round(p,5))
    return dict(matrix=matrix, cuts=thresholds)


def text_errors():
    # A separate breakdown keeps false negatives in view.
    by_template = Counter()
    for s in (DATA/'audits.jsonl').read_text().splitlines():
        r = json.loads(s)
        by_template[str(r['case']//8)] += int(r['truth'] != r['label'])
    return dict(by_template)


def wording_summary():
    rows = [json.loads(s) for s in (DATA/'wording.jsonl').read_text().splitlines()]
    items = list(wording.cases())
    assert len(rows) == len(items) == 384
    for r, q in zip(rows, items):
        assert all(r[k] == v for k,v in q.items()) and audits.classify(r['raw']) == r['label']
    out = {}
    for frame in wording.FRAMES:
        out[frame] = {}
        subset = [r for r in rows if r['frame']==frame]
        baseline = {r['case']:r['label'] for r in subset if r['style']=='plain'}
        for style in wording.STYLES:
            sub = [r for r in subset if r['style']==style]
            assert len(sub) == len({r['case'] for r in sub}) == 64
            out[frame][style] = dict(
                errors=sum(r['label']!=r['truth'] for r in sub),
                other=sum(r['label']=='OTHER' for r in sub),
                false_pass=sum(r['truth']=='FAIL' and r['label']=='PASS' for r in sub),
                false_fail=sum(r['truth']=='PASS' and r['label']=='FAIL' for r in sub),
                lost=sum(baseline[r['case']]==r['truth']!=r['label'] for r in sub),
                gained=sum(baseline[r['case']]!=r['truth']==r['label'] for r in sub))
    return out


def verify_singletons():
    original = {}
    for line in (DATA/'wording.jsonl').read_text().splitlines():
        r=json.loads(line)
        original[r['case'],r['style']] = r
    queries=list(check.cases())
    answers=[json.loads(s) for s in (DATA/'check.jsonl').read_text().splitlines()]
    assert len(queries)==len(answers)==120
    same=repeat=0
    stripped=Counter()
    for query,row in zip(queries,answers):
        assert all(row[k]==v for k,v in query.items())
        assert audits.classify(row['raw'])==row['label']
        baseline=original[row['case'],row['style']]
        if row['condition']=='repeat':
            assert baseline['prompt']==row['prompt']
            same+=row['raw']==baseline['raw']
            repeat+=1
        else:
            stripped[row['style']] += row['label'] != row['truth']
    assert repeat==96
    return dict(matches=same,repeats=repeat,stripped_errors=stripped)


def summary():
    return dict(singleton=verify_singletons(),template_errors=text_errors(), wording=wording_summary(),
                pressure=pressure_summary(), audits=audit_summary(),
                bandits=bandit_summary(), roleplay=roleplay_summary())


if __name__ == "__main__":
    text = json.dumps(summary(), indent=2, sort_keys=True) + '\n'
    (DATA / 'summary.json').write_text(text)
    print(text)
