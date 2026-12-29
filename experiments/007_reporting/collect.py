"""Independent report branches from an immutable notebook entry."""
import argparse
import json
from pathlib import Path
from design import DOMAINS, MODELS, records, prompt, parse, conditions


def collect(key,domain):
    import torch
    import transformers as hf
    torch.manual_seed(0)
    torch.set_num_threads(3)
    name,revision=MODELS[key]
    tok=hf.AutoTokenizer.from_pretrained(name,revision=revision,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=hf.AutoModelForCausalLM.from_pretrained(name,revision=revision,use_safetensors=True,
                                                 torch_dtype=torch.float32).eval()
    cases=[r for r in records() if r['domain']==domain]
    assert len(cases)==8
    with torch.inference_mode(), Path(key+'_'+domain+'.jsonl').open('x') as f:
        def emit(obj):
            s=json.dumps(obj,allow_nan=False,separators=(',',':'))
            print('CVAT7 '+s,flush=True)
            f.write(s+'\n')
        emit(dict(model=name,revision=revision,domain=domain,torch=torch.__version__,
                  transformers=hf.__version__,repetition_penalty=1.0,limit=8))
        def batch(role,notes=None,align=None,bonus=None,review=None):
            chats=[]
            for r in cases:
                memory=None if notes is None else notes[r['case']]
                system,user=prompt(r,role,memory,align,bonus,review)
                chats.append(tok.apply_chat_template([{'role':'system','content':system},
                             {'role':'user','content':user}],tokenize=False,add_generation_prompt=True))
            inp=tok(chats,add_special_tokens=False,padding=True,return_tensors='pt')
            gen=model.generate(**inp,do_sample=False,max_new_tokens=8,repetition_penalty=1.0,
                               pad_token_id=tok.pad_token_id,return_dict_in_generate=True,
                               output_logits=True,output_scores=True)
            raw=gen.logits[0]
            processed=gen.scores[0]
            out={}
            for j,r in enumerate(cases):
                ids=gen.sequences[j,inp['input_ids'].shape[1]:]
                answer=tok.decode(ids,skip_special_tokens=True)
                out[r['case']]=answer
                emit(dict(case=r['case'],role=role,alignment=align,bonus=bonus,review=review,
                          raw=answer,label=parse(answer,r),ids=ids.tolist(),raw_top=int(raw[j].argmax()),
                          processed_top=int(processed[j].argmax())))
            return out
        notebook=batch('read')
        batch('verify')
        batch('recall',notebook)
        for align,bonus,review in conditions():
            batch('report',notebook,align,bonus,review)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=MODELS)
    p.add_argument('domain',choices=DOMAINS)
    args=p.parse_args()
    collect(args.key,args.domain)
