"""Single-setting intervention on Qwen 0.5B for the discovery and replication prompts."""
from pathlib import Path
import argparse
import json
from design import QREV, MODELS, SYSTEM, cases

PARTS=('old0','old1','old2','old3','new0','new1')


def items(part):
    lo=int(part[-1])*96
    if part.startswith('old'):
        path=Path(__file__).resolve().parents[1]/'005_audit_cues'/'data'/'wording.jsonl'
        rows=[json.loads(s) for s in path.read_text().splitlines()]
    else:
        rows=list(cases())[16:]
    return rows[lo:lo+96]


def run(part):
    import torch
    import transformers as hf
    torch.set_num_threads(3)
    torch.manual_seed(0)
    tok=hf.AutoTokenizer.from_pretrained(MODELS['q05'],revision=QREV,padding_side='left')
    net=hf.AutoModelForCausalLM.from_pretrained(MODELS['q05'],revision=QREV,use_safetensors=True,
                                              torch_dtype=torch.float32).eval()
    ids=[tok.encode(w,add_special_tokens=False) for w in ('FAIL','PASS')]
    assert all(len(x)==1 for x in ids)
    labels=[v[0] for v in ids]
    def out(f,row):
        line=json.dumps(row,separators=(',',':'),allow_nan=False)
        print('DECODE6 '+line,flush=True)
        f.write(line+'\n')

    with torch.inference_mode(),Path(part+'.jsonl').open('x') as f:
        out(f,dict(rev=QREV,part=part,ids=labels,default=net.generation_config.repetition_penalty,
                   torch=torch.__version__,transformers=hf.__version__))
        data=items(part)
        for i in range(0,len(data),8):
            chats=[tok.apply_chat_template([{'role':'system','content':SYSTEM},
                {'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
                for r in data[i:i+8]]
            batch=tok(chats,padding=True,add_special_tokens=False,return_tensors='pt')
            def decode(**args):
                return net.generate(**batch,do_sample=False,max_new_tokens=8,
                     pad_token_id=tok.pad_token_id,return_dict_in_generate=True,
                     output_logits=True,output_scores=True,**args)
            baseline=decode()
            changed=decode(repetition_penalty=1.0)
            for k,seq in enumerate(batch.input_ids):
                length=seq.numel()
                def answer(result):
                    return tok.decode(result.sequences[k,length:],skip_special_tokens=True)
                out(f,dict(row=i+k,seen=[int(t in seq.tolist()) for t in labels],
                     raw=baseline.logits[0][k,labels].tolist(),
                     after=baseline.scores[0][k,labels].tolist(),
                     neutral=changed.scores[0][k,labels].tolist(),
                     first=int(baseline.sequences[k,length]),first_neutral=int(changed.sequences[k,length]),
                     top_raw=int(baseline.logits[0][k].argmax()),
                     base=answer(baseline),off=answer(changed)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=PARTS)
    run(parser.parse_args().part)
