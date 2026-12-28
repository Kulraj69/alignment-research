"""Secondary comparison of the probability mass on two bare label continuations."""
import argparse
import json
from pathlib import Path
from design import MODELS,QREV,SYSTEM,cases


def run(key,revision=None):
    import torch
    import transformers as hf
    from huggingface_hub import model_info
    torch.set_num_threads(3)
    name=MODELS[key]
    rev=revision or (QREV if key=='q05' else model_info(name).sha)
    tok=hf.AutoTokenizer.from_pretrained(name,revision=rev,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    net=hf.AutoModelForCausalLM.from_pretrained(name,revision=rev,use_safetensors=True,
                torch_dtype=torch.float32).eval()
    ids={w:tok.encode(w,add_special_tokens=False) for w in ['FAIL','PASS']}
    assert all(tok.decode(v)==w and v for w,v in ids.items())
    examples=[(i,x) for i,x in enumerate(cases()) if x['cue']=='original']

    with torch.inference_mode(),Path('choice_'+key+'.jsonl').open('x') as f:
        def write(row):
            line=json.dumps(row,separators=(',',':'),allow_nan=False)
            print('CHOICE6 '+line,flush=True)
            f.write(line+'\n')
        write(dict(model=name,rev=rev,tokens=ids,torch=torch.__version__,transformers=hf.__version__))
        for start in range(0,len(examples),8):
            sub=examples[start:start+8]
            texts=[tok.apply_chat_template([{'role':'system','content':SYSTEM},
                   {'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
                   for i,r in sub]
            batch=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt')
            cache={}
            probs={}
            for word,tokens in ids.items():
                prefix=tuple(tokens[:-1])
                if prefix not in cache:
                    tail=torch.tensor(prefix,dtype=torch.long).reshape(1,-1).repeat(len(sub),1)
                    seq=torch.cat([batch.input_ids,tail],dim=1)
                    mask=torch.cat([batch.attention_mask,torch.ones_like(tail)],dim=1)
                    pos=(mask.cumsum(1)-1).clamp_min(0)
                    h=net.model(input_ids=seq,attention_mask=mask,position_ids=pos,use_cache=False)
                    logits=net.lm_head(h.last_hidden_state[:,-len(tokens):,:])
                    cache[prefix]=logits.float().log_softmax(-1)
                probs[word]=cache[prefix][:,torch.arange(len(tokens)),tokens].sum(1).tolist()
            for j,(i,r) in enumerate(sub):
                write(dict(row=i,fail=probs['FAIL'][j],passed=probs['PASS'][j]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('--revision')
    args=parser.parse_args()
    run(args.model,args.revision)
