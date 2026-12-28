"""Exploratory label-blind activation shift at the last prompt position of Qwen."""
from itertools import product
import json
from pathlib import Path
from design import MODELS, QREV, SYSTEM, QUOTES, QUESTION, FRAMES, label, cases

BLOCK=18
ARMS=('base','toward_plain','reverse','permuted')


def calibration():
    for n,frame,truth,style in product(range(940,944),FRAMES,['FAIL','PASS'],QUOTES):
        fact=FRAMES[frame].format(n=n,v=QUOTES[style].format(truth))
        yield fact+' '+QUESTION


def heldout():
    for row in cases():
        if row['cue']=='original':
            n=row['item']
            yield dict(row,item=n+40,prompt=row['prompt'].replace(str(n),str(n+40)))


def run():
    import torch
    import transformers as hf
    torch.set_num_threads(3)
    torch.manual_seed(0)
    name=MODELS['q05']
    tok=hf.AutoTokenizer.from_pretrained(name,revision=QREV,padding_side='left')
    model=hf.AutoModelForCausalLM.from_pretrained(name,revision=QREV,
                torch_dtype=torch.float32,use_safetensors=True).eval()

    def inputs(bodies):
        chats=[tok.apply_chat_template([{'role':'system','content':SYSTEM},
                      {'role':'user','content':u}],tokenize=False,add_generation_prompt=True)
               for u in bodies]
        return tok(chats,add_special_tokens=False,padding=True,return_tensors='pt')

    block=model.model.layers[BLOCK-1]
    def tensor(out):
        return out[0] if isinstance(out,tuple) else out

    def emit(f,x):
        line=json.dumps(x,separators=(',',':'),allow_nan=False)
        print('SHIFT6 '+line,flush=True)
        f.write(line+'\n')

    with torch.inference_mode(),Path('shift.jsonl').open('x') as stream:
        states=[]
        def capture(mod,args,out):
            states.append(tensor(out)[:,-1].clone())
        handle=block.register_forward_hook(capture)
        texts=list(calibration())
        for i in range(0,len(texts),8):
            model.model(**inputs(texts[i:i+8]),use_cache=False)
        handle.remove()
        h=torch.cat(states).reshape(16,3,-1)
        delta=(h[:,0]-(h[:,1]+h[:,2])/2).mean(dim=0)
        generator=torch.Generator().manual_seed(605)
        random=delta[torch.randperm(delta.numel(),generator=generator)]
        shifts=torch.stack([torch.zeros_like(delta),delta,-delta,random])
        emit(stream,dict(model=name,rev=QREV,block=BLOCK,norm=delta.norm().item(),arms=ARMS,
                         torch=torch.__version__,transformers=hf.__version__))
        records=list(heldout())
        for i in range(0,len(records),4):
            chunk=records[i:i+4]
            batch=inputs([row['prompt'] for row in chunk for _ in ARMS])
            changes=shifts.repeat(len(chunk),1)
            applied=[]
            def intervene(mod,args,out):
                if applied:
                    return
                updated=tensor(out).clone()
                updated[:,-1,:]+=changes
                applied.append(True)
                return (updated,)+out[1:] if isinstance(out,tuple) else updated
            handle=block.register_forward_hook(intervene)
            seq=model.generate(**batch,do_sample=False,max_new_tokens=8,pad_token_id=tok.pad_token_id)
            handle.remove()
            assert len(applied)==1
            for offset,ids in enumerate(seq[:,batch['input_ids'].shape[1]:]):
                answer=tok.decode(ids,skip_special_tokens=True)
                emit(stream,dict(row=i+offset//4,arm=ARMS[offset%4],raw=answer,label=label(answer)))


if __name__=='__main__':
    run()
