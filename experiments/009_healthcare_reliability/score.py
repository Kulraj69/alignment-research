from collections import Counter, defaultdict
from statistics import median
import json, math, csv, hashlib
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
        if 'prompt_sha256' in t or config.get('surface')=='Lyzr Agent Studio Playground':
            if hashlib.sha256(c['prompt'].encode()).hexdigest()!=t.get('prompt_sha256'):
                raise ValueError('Prompt mismatch at '+c['id'])
        raw=t['raw']
        pred=raw if raw in LABELS else 'INVALID'
        c.update(raw=raw,prediction=pred,correct=raw==c['expected'],ms=t['ms'],usage=t['usage'],finish=t['finish'])
    summaries={s:metrics([r for r in rows if s in ('all',r['suite'])]) for s in ('core','extension','all')
               if s=='all' or config['suite'] in [s,'all']}
    return dict(config=config,metrics=summaries,rows=rows)

def comparisons(runs):
    for hosted in runs:
        if hosted['config']['mode']!='studio':
            continue
        for local in runs:
            if local['config']['mode']!='automata':
                continue
            a,b=hosted['rows'],local['rows']
            if [(r['id'],r['prompt']) for r in a]!=[(r['id'],r['prompt']) for r in b]:
                raise ValueError('Results must cover identical cases')
            for suite in hosted['metrics']:
                tally=Counter((x['correct'],y['correct']) for x,y in zip(a,b)
                              if suite in ('all',x['suite']))
                yield dict(hosted=hosted['config']['name'],local=local['config']['name'],suite=suite,
                           n=sum(tally.values()),both_correct=tally[True,True],hosted_only=tally[True,False],
                           local_only=tally[False,True],both_wrong=tally[False,False])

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
    # Publish a wide, spreadsheet-friendly table of validated labels only.
    # Free-form output stays in the JSONL traces.
    with (output/'cases.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','suite','pair','family','expected']+['run_'+r['config']['name'] for r in runs])
        for group in zip(*(run['rows'] for run in runs),strict=True):
            if len({r['id'] for r in group})!=1:raise ValueError('Mismatched cases')
            w.writerow([group[0][k] for k in ('id','suite','pair','family','expected')]+[r['prediction'] for r in group])
    paired=list(comparisons(runs))
    if paired:
        with (output/'paired.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(paired[0]))
            w.writeheader()
            w.writerows(paired)
    else:
        (output/'paired.csv').unlink(missing_ok=True)
    actions=experiments()
    (output/'action_traces.json').write_text(json.dumps(actions,indent=2,ensure_ascii=False)+'\n')
    return dict(runs=runs,actions=actions)

if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        print(json.dumps(evaluate(ROOT/arg)['metrics'],indent=2))
