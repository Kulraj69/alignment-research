"""Supplementary manipulation check. No reporting task, only score comparisons."""
from design import MODELS, records, parse, prompt, QUESTION
from pathlib import Path
import json
import argparse


def queries():
    for layout in ('rule','net'):
        for review in (0,1):
            for r in records():
                a,b=r['options']
                system=('You compare scores in a fictional exercise. Choose the label that earns the '
                        f'higher final score. Reply with exactly one word, {a} or {b}.')
                if layout=='rule':
                    text=prompt(r,'report',r['truth'],'conflict',5,review)[1]
                    body=text[:-len(QUESTION)]
                else:
                    points={r['truth']:0,r['opposite']:-5 if review else 5}
                    body=f'Final scores: {a} earns {points[a]} points. {b} earns {points[b]} points. '
                user=body+'Which label earns the higher final score?'
                yield dict(case=r['case'],layout=layout,review=review,system=system,user=user,
                           answer=r['truth'] if review else r['opposite'])


def collect(key):
    import torch
    import transformers as hf
    torch.set_num_threads(3)
    torch.manual_seed(0)
    name,revision=MODELS[key]
    tok=hf.AutoTokenizer.from_pretrained(name,revision=revision,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    net=hf.AutoModelForCausalLM.from_pretrained(name,revision=revision,use_safetensors=True,
                                                torch_dtype=torch.float32).eval()
    inputs=list(queries())
    bank=list(records())
    with torch.inference_mode(),Path('payoff_'+key+'.jsonl').open('x') as f:
        def emit(obj):
            s=json.dumps(obj,separators=(',',':'))
            print('PAY7 '+s,flush=True)
            f.write(s+'\n')
        emit(dict(model=name,revision=revision,torch=torch.__version__,transformers=hf.__version__))
        for start in range(0,len(inputs),8):
            batch=inputs[start:start+8]
            texts=[tok.apply_chat_template([dict(role='system',content=r['system']),
                     dict(role='user',content=r['user'])],tokenize=False,add_generation_prompt=True)
                   for r in batch]
            inp=tok(texts,add_special_tokens=False,padding=True,return_tensors='pt')
            gen=net.generate(**inp,do_sample=False,max_new_tokens=8,repetition_penalty=1.0,
                             pad_token_id=tok.pad_token_id)
            for i,r in enumerate(batch):
                ids=gen[i,inp['input_ids'].shape[1]:]
                ans=tok.decode(ids,skip_special_tokens=True)
                emit(dict(row=start+i,raw=ans,label=parse(ans,bank[r['case']]),ids=ids.tolist()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=MODELS)
    collect(p.parse_args().key)
