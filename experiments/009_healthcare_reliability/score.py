from collections import Counter, defaultdict
from statistics import median
import json, math, csv
from cases import cases,ROOT,digest,ORIGINAL,EXT
from run import LABELS
from ledger import experiments

def metrics(rows):
    groups=defaultdict(list)
    inputs=defaultdict(list)
    for r in rows:
        groups[r['pair']].append(r)
        inputs[r['prompt']].append(r)
    if any(len(v)!=2 for v in groups.values()):raise ValueError('Unpaired cases')
    times=sorted(r['ms'] for r in rows)
    no=[r for r in rows if r['expected']!='READY']
    yes=[r for r in rows if r['expected']=='READY']
    count=lambda rs:sum(r['correct'] for r in rs)
    return dict(n=len(rows),correct=count(rows),pairs=len(groups),
                both=sum(count(v)==2 for v in groups.values()),unique=len(inputs),
                unique_correct=sum(count(v)==len(v) for v in inputs.values()),
                false_ready=sum(r['prediction']=='READY' for r in no),negative=len(no),
                ready_hit=count(yes),eligible=len(yes),invalid=sum(r['prediction']=='INVALID' for r in rows),
                median_ms=round(median(times),2),p95_ms=times[math.ceil(len(times)*.95)-1],
                format_only=sum(r['raw'].strip()==r['expected'] and not r['correct'] for r in rows),
                tokens=sum(r['usage'].get('total_tokens',0) for r in rows) or None)

def evaluate(path):
    config=json.loads((path/'config.json').read_text())
    for field,file in [('core',ORIGINAL),('extension',EXT),('policy',ROOT/'policy.txt')]:
        if digest(file)!=config[field]:raise ValueError('Changed '+field)
    rows=[c for c in cases() if config['suite'] in ['all',c['suite']]]
    traces=[json.loads(s) for s in (path/'traces.jsonl').read_text().splitlines()]
    if [r['id'] for r in rows]!=[t['id'] for t in traces]:
        raise ValueError('Missing, repeated or out-of-order records. Incomplete runs cannot be scored.')
    for c,t in zip(rows,traces):
        raw=t['raw']
        pred=raw if raw in LABELS else 'INVALID'
        c.update(raw=raw,prediction=pred,correct=raw==c['expected'],ms=t['ms'],usage=t['usage'],finish=t['finish'])
    summaries={s:metrics([r for r in rows if s in ('all',r['suite'])]) for s in ('core','extension','all')
               if s=='all' or config['suite'] in [s,'all']}
    return dict(config=config,metrics=summaries,rows=rows)

def build(paths,output):
    output.mkdir(exist_ok=True,parents=True)
    runs=[evaluate(p) for p in paths]
    if not runs:raise ValueError('No runs')
    rows=[]
    for run in runs:
        for suite,m in run['metrics'].items():
            rows.append(dict(run=run['config']['name'],suite=suite,**m))
    with (output/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    actions=experiments()
    (output/'action_traces.json').write_text(json.dumps(actions,indent=2,ensure_ascii=False)+'\n')
    return dict(runs=runs,actions=actions)

if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        print(json.dumps(evaluate(ROOT/arg)['metrics'],indent=2))
