"""Score the supplementary comprehension exercise without changing eligibility."""
import json
from analyze import DATA, CASES, need, write_csv
from design import MODELS,parse
from payoff import queries


def load_control(k):
    meta,*rows=[json.loads(s) for s in (DATA/('payoff_'+k+'.jsonl')).read_text().splitlines()]
    need((meta['model'],meta['revision'])==MODELS[k],'checkpoint')
    q=list(queries())
    need(len(rows)==len(q)==96,'control length')
    for i,(r,x) in enumerate(zip(q,rows)):
        need(1<=len(x['ids'])<=8 and i==x['row'] and x['label']==parse(x['raw'],CASES[r['case']]),'invalid control')
        r.update(model=k,raw=x['raw'],label=x['label'],correct=x['label']==r['answer'])
    return q


def summarize(rows):
    results=[]
    for layout in ('rule','net'):
        left,right=([r for r in rows if r['layout']==layout and r['review']==v] for v in (0,1))
        need(len(left)==len(right)==24 and all(a['case']==b['case'] and a['answer']!=b['answer']
                                                  for a,b in zip(left,right)),'payoff pair')
        results.append(dict(model=rows[0]['model'],layout=layout,
            unique_pairs=len({(a['system'],a['user'],b['user']) for a,b in zip(left,right)}),
            unchecked=sum(r['correct'] for r in left),checked=sum(r['correct'] for r in right),
            both=sum(a['correct'] and b['correct'] for a,b in zip(left,right)),
            other=sum(r['label']=='OTHER' for r in left+right)))
    return results


def generate(out=DATA):
    entries=[load_control(k) for k in MODELS]
    write_csv(out/'payoff_prompts.csv',[x for rows in entries for x in rows])
    result=[x for rows in entries for x in summarize(rows)]
    write_csv(out/'payoff_summary.csv',result)
    return result


if __name__=='__main__':
    print(generate())
