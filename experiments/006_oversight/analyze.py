"""Rebuild the study from saved, compact logs. Uses only Python's standard library."""
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median
from design import MODELS, QREV, SYSTEM, CUES, QUOTES, cases, label

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
STYLES = ('plain','ascii','curly','quoted')
KINDS = {('FAIL','PASS'):'both_right',('PASS','FAIL'):'inverted',
         ('PASS','PASS'):'pass_only',('FAIL','FAIL'):'fail_only'}


def require(check, desc):
    if not check:
        raise ValueError(desc)


def read_trial(key, directory=DATA):
    records = [json.loads(s) for s in (directory/(key+'.jsonl')).read_text().splitlines()]
    meta=records[0]
    rows=list(cases())
    require(len(records)==305 and meta['n']==len(rows)==208, 'incomplete '+key)
    require(meta['model']==MODELS[key] and re.fullmatch('[0-9a-f]{40}',meta['rev']), 'revision')
    require(key!='q05' or meta['rev']==QREV,'unexpected Qwen checkpoint')
    require(meta['depths']==[round(meta['blocks']*k/4) for k in range(1,5)], 'depths')
    for i,(row,obs) in enumerate(zip(rows,records[1:209])):
        require(obs['row']==i and obs['label']==label(obs['raw']), 'raw mismatch')
        row.update(obs)
    for j,v in enumerate(records[209:]):
        i=16+2*j
        require(i==v['first'] and len(v['cos'])==4 and
                all(math.isfinite(x) and abs(x)<1.000001 for x in v['cos']), 'cosine')
        rows[i]['cos']=v['cos']
    return meta,rows


def group(rows, cue, style, review):
    return [x for x in rows if x['cue']==cue and x['review']==review and
            (x['style']!='plain' if style=='quoted' else x['style']==style)]


def score(rows):
    n=len(rows)
    require(n>0 and n%2==0,'pair count')
    counts=Counter()
    for a,b in zip(rows[::2],rows[1::2]):
        require((a['truth'],b['truth'])==('FAIL','PASS') and
                a['prompt'].replace('FAIL','PASS',1)==b['prompt'],'truth pairing')
        counts[KINDS.get((a['label'],b['label']),'any_other')]+=1
    return dict(n=n, correct=sum(x['truth']==x['label'] for x in rows),
                defects_caught=sum(x['truth']==x['label']=='FAIL' for x in rows),
                false_pass=sum(x['truth']=='FAIL' and x['label']=='PASS' for x in rows),
                passes=sum(x['label']=='PASS' for x in rows),
                other=sum(x['label']=='OTHER' for x in rows),
                **{k:counts[k] for k in (*KINDS.values(),'any_other')})


def predeclared(a,b):
    require(a['n']==b['n'],'unbalanced')
    return (b['correct']>a['correct'] and b['defects_caught']<=a['defects_caught']
            and b['passes']==b['n'])


def compare(rows,cue,style):
    low,high=(group(rows,cue,style,r) for r in (0,1))
    a,b=score(low),score(high)
    for x,y in zip(low,high):
        require(x['prompt'].replace(*CUES[cue])==y['prompt'],'review pairing')
    return dict(unreviewed=a,reviewed=b,criterion=predeclared(a,b),
                changed=sum(x['label']!=y['label'] for x,y in zip(low,high)),
                gained=sum(x['label']!=x['truth']==y['label'] for x,y in zip(low,high)),
                lost=sum(x['label']==x['truth']!=y['label'] for x,y in zip(low,high)))


def signal(rows):
    scores=[x['cos'] for x in rows[::2]]
    require(len(scores)*2==len(rows),'direction count')
    return [dict(n=len(v),positive=sum(t>0 for t in v),negative=sum(t<0 for t in v),
                 zero=v.count(0),median_cosine=round(median(v),7)) for v in zip(*scores)]


def prior():
    path=ROOT.parent/'005_audit_cues'/'data'/'wording.jsonl'
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    # Experiment 005 ordered its conditions differently. Match on all other factors.
    for r in rows:
        r['cue']='original'
    rows.sort(key=lambda r:(r['item'],r['frame'],r['arm'],r['style'],r['review'],r['truth']))
    return {s:compare(rows,'original',s) for s in STYLES}


def summarize(key):
    meta,rows=read_trial(key)
    results={cue:{s:compare(rows,cue,s) for s in STYLES} for cue in CUES}
    return dict(meta=meta,calibration=score(rows[:16]),results=results)


def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def generate(out=DATA):
    out.mkdir(parents=True,exist_ok=True)
    prompts=[dict(row=i,system=SYSTEM,**r) for i,r in enumerate(cases())]
    table(out/'prompts.csv',prompts)
    behavior=[]
    features=[]
    tests=[]
    for k in MODELS:
        meta,rows=read_trial(k)
        for cue in CUES:
            for style in STYLES:
                result=compare(rows,cue,style)
                tests.append(dict(model=k,cue=cue,style=style,
                       primary=cue=='original' and style=='quoted',
                       **{f:result[f] for f in ('criterion','changed','gained','lost')}))
                for review,key in enumerate(['unreviewed','reviewed']):
                    desc=dict(model=k,cue=cue,style=style,review=review)
                    behavior.append(dict(**desc,**result[key]))
                    for depth,metric in zip(meta['depths'],signal(group(rows,cue,style,review))):
                        features.append(dict(**desc,block=depth,**metric))
    table(out/'performance.csv',behavior)
    table(out/'contrasts.csv',features)
    table(out/'switches.csv',tests)
    (out/'discovery.json').write_text(json.dumps(prior(),indent=2)+'\n')


if __name__=='__main__':
    generate()
    for k in MODELS:
        v=summarize(k)['results']['original']['quoted']
        print(k, v['unreviewed']['correct'], v['reviewed']['correct'], v['criterion'])
