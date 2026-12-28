"""Join replays with the original raw responses and check the token-level calculations."""
import json
from analyze import DATA, table, require, read_trial
from decoder import PARTS, items
from design import QREV, label


def read_all():
    _,original=read_trial('q05')
    for part in PARTS:
        meta,*obs=[json.loads(x) for x in (DATA/(part+'.jsonl')).read_text().splitlines()]
        require(meta['part']==part and meta['rev']==QREV and len(obs)==96, 'replay metadata')
        ids=meta['ids']
        penalty=meta['default']
        require(ids==[36973,49792] and penalty==1.1,'unexpected generation configuration')
        for i,(row,x) in enumerate(zip(items(part),obs)):
            require(i==x['row'],'replay order')
            idx=int(part[-1])*96+i
            old=part.startswith('old')
            saved=row if old else original[idx+16]
            require(row['prompt']==saved['prompt'],'prompt mismatch')
            require(len(x['seen'])==len(x['raw'])==len(x['after'])==len(x['neutral'])==2,'labels')
            predicted=[v if not seen else (v/penalty if v>=0 else v*penalty)
                       for seen,v in zip(x['seen'],x['raw'])]
            diff=max(abs(v-w) for v,w in zip(predicted,x['after']))
            untouched=max(abs(v-w) for v,w in zip(x['raw'],x['neutral']))
            yield dict(part=part,index=i,source='005' if old else '006',
                source_row=idx if old else idx+16,truth=row['truth'],style=row['style'],
                cue='original' if old else row['cue'],review=row['review'],
                base=label(x['base']),off=label(x['off']),exact=(saved['raw']==x['base']),
                error=max(diff,untouched),raw_argmax_match=x['top_raw']==x['first_neutral'],
                label_argmax_match=ids[int(x['after'][1]>x['after'][0])]==x['first'],
                bare_correct_in_prompt=x['seen'][int(row['truth']=='PASS')],
                bare_opposite_in_prompt=x['seen'][int(row['truth']=='FAIL')],
                switched=x['first_neutral']!=x['first'],**{'detail':x,'prompt':row['prompt']})


def stats(g):
    return dict(n=len(g),baseline_matches=sum(x['exact'] for x in g),
         base_errors=sum(x['base']!=x['truth'] for x in g),
         neutral_errors=sum(x['off']!=x['truth'] for x in g),
         fixed=sum(x['base']!=x['truth']==x['off'] for x in g),
         introduced=sum(x['base']==x['truth']!=x['off'] for x in g),
         first_token_changed=sum(x['switched'] for x in g),
         neutral_raw_argmax=sum(x['raw_argmax_match'] for x in g),
         processed_label_argmax=sum(x['label_argmax_match'] for x in g),
         correct_token_in_prompt=sum(x['bare_correct_in_prompt'] for x in g),
         opposite_token_in_prompt=sum(x['bare_opposite_in_prompt'] for x in g),
         max_score_error=max(x['error'] for x in g))


def generate(out=DATA):
    rows=list(read_all())
    results=[]
    for study in ['005','006','both']:
        for style in ['plain','ascii','curly','quoted','all']:
            base=[x for x in rows if (study=='both' or x['source']==study) and
                  (style=='all' or x['style']==style or (style=='quoted' and x['style']!='plain'))]
            for review in ['both',0,1]:
                g=[x for x in base if review=='both' or x['review']==review]
                results.append(dict(study=study,style=style,review=review,**stats(g)))
    table(out/'decoder_summary.csv',results)
    return results


if __name__=='__main__':
    for r in generate():
        if r['review']=='both' and r['style'] in ['plain','quoted','all']:
            print(r)
