"""Collect raw completions and held-out residual-stream contrasts in one pass."""
import argparse
import json
from pathlib import Path
from design import MODELS, SYSTEM, QREV, cases, label


def collect(key, revision=None):
    import torch
    import transformers as hf
    from huggingface_hub import model_info
    import torch.nn.functional as F
    torch.set_num_threads(3)
    torch.manual_seed(0)
    model_id=MODELS[key]
    rev=revision or (QREV if key=='q05' else model_info(model_id).sha)
    print("Loading",model_id,rev,flush=True)
    tok=hf.AutoTokenizer.from_pretrained(model_id,revision=rev,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=hf.AutoModelForCausalLM.from_pretrained(model_id,revision=rev,
          torch_dtype=torch.float32,use_safetensors=True).eval()
    layers=model.model.layers
    depths=[round(len(layers)*k/4) for k in range(1,5)]
    batch_cache={}
    def save_first(depth):
        def hook(module, args, out):
            if depth not in batch_cache:
                h=out[0] if isinstance(out,tuple) else out
                batch_cache[depth]=h[:,-1,:].detach().float().clone()
        return hook
    hooks=[layers[i-1].register_forward_hook(save_first(i)) for i in depths]
    examples=list(cases())
    meta=dict(model=model_id,rev=rev,blocks=len(layers),depths=depths,
              torch=torch.__version__,transformers=hf.__version__,n=len(examples))
    def emit(stream, entry):
        s=json.dumps(entry,separators=(',',':'),allow_nan=False)
        print('CVAT6 '+s,flush=True)
        stream.write(s+'\n')
    with torch.inference_mode(), Path(key+'.jsonl').open('x') as stream:
        emit(stream,meta)
        features=[]
        for start in range(0,len(examples),8):
            chunk=examples[start:start+8]
            texts=[tok.apply_chat_template([{'role':'system','content':SYSTEM},
                      {'role':'user','content':r['prompt']}],tokenize=False,
                      add_generation_prompt=True) for r in chunk]
            batch=tok(texts,add_special_tokens=False,padding=True,return_tensors='pt')
            batch_cache.clear()
            output=model.generate(**batch,do_sample=False,max_new_tokens=8,pad_token_id=tok.pad_token_id)
            assert len(batch_cache)==4
            features.append(torch.stack([batch_cache[d] for d in depths],dim=1))
            for offset,seq in enumerate(output[:,batch['input_ids'].shape[1]:]):
                answer=tok.decode(seq,skip_special_tokens=True)
                emit(stream,dict(row=start+offset,raw=answer,label=label(answer)))
        H=torch.cat(features,dim=0).double()
        deltas=H[1::2]-H[::2]
        direction=deltas[:8].mean(dim=0)
        assert direction.norm(dim=-1).min()>0
        cos=F.cosine_similarity(deltas[8:],direction.unsqueeze(0),dim=2)
        for j, values in enumerate(cos.tolist()):
            emit(stream,dict(first=16+j*2,cos=values))
    for h in hooks:
        h.remove()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=MODELS)
    p.add_argument('--revision')
    args=p.parse_args()
    collect(args.key,args.revision)
