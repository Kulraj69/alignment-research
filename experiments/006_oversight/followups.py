"""Summaries for the two exploratory checks. No inference required."""
import json
import math
from statistics import median
from analyze import DATA, MODELS, STYLES, table, read_trial, require, score, group
from design import cases, QREV, label
from intervene import heldout, ARMS, BLOCK


def shift_data():
    meta,*rows=[json.loads(s) for s in (DATA/'shift.jsonl').read_text().splitlines()]
    require(meta['rev']==QREV and meta['model']==MODELS['q05'] and
            meta['block']==BLOCK and meta['arms']==list(ARMS) and meta['norm']>0,'intervention metadata')
    examples=list(heldout())
    require(len(rows)==len(ARMS)*len(examples)==384,'shift length')
    result={arm:[] for arm in ARMS}
    for idx,x in enumerate(rows):
        i,arm=divmod(idx,len(ARMS))
        require(x['row']==i and x['arm']==ARMS[arm] and x['label']==label(x['raw']),'shift row')
        result[ARMS[arm]].append(dict(**examples[i],**x))
    return result


def shift_summary():
    results=[]
    shifts=shift_data()
    for arm,rows in shifts.items():
        for style in STYLES:
            for review in [0,1,'both']:
                def select(items):
                    return [x for x in items if (x['review']==review or review=='both') and
                            (x['style']!='plain' if style=='quoted' else x['style']==style)]
                part=select(rows)
                base=select(shifts['base'])
                results.append(dict(arm=arm,style=style,review=review,**score(part),
                    gained=sum(a['label']!=a['truth']==b['label'] for a,b in zip(base,part)),
                    lost=sum(a['label']==a['truth']!=b['label'] for a,b in zip(base,part))))
    return results


def choice_data(k):
    meta,*obs=[json.loads(s) for s in (DATA/('choice_'+k+'.jsonl')).read_text().splitlines()]
    primary,rows=read_trial(k)
    require(meta['model']==MODELS[k] and meta['rev']==primary['rev'],'checkpoint changed')
    selected=[x for x in rows if x['cue']=='original']
    require(len(obs)==len(selected)==96,'missing scores')
    for x,y in zip(selected,obs):
        require(x['row']==y['row'],'order error')
        for v in ('fail','passed'):
            require(math.isfinite(y[v]) and y[v]<=0,'invalid log likelihood')
        x['generated']=x.pop('label')
        x['label']='PASS' if y['passed']>y['fail'] else 'FAIL' if y['fail']>y['passed'] else 'TIE'
        x['margin']=y['passed']-y['fail']
    return selected


def choice_summary():
    out=[]
    for k in MODELS:
        rows=choice_data(k)
        for style in STYLES:
            for review in (0,1):
                g=group(rows,'original',style,review)
                metrics=score(g)
                metrics['ties']=metrics.pop('other')+sum(r['label']=='TIE' for r in g)
                metrics['any_tie']=metrics.pop('any_other')
                out.append(dict(model=k,style=style,review=review,**metrics,
                     median_log_ratio=round(median(x['margin'] for x in g),6),
                     generated_other=sum(x['generated']=='OTHER' for x in g)))
    return out


def generate(out=DATA):
    table(out/'shift_summary.csv',shift_summary())
    table(out/'shift_prompts.csv',[dict(row=i,**r) for i,r in enumerate(heldout())])
    table(out/'choice_summary.csv',choice_summary())


if __name__=='__main__':
    generate()
