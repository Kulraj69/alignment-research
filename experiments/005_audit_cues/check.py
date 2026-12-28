"""Singleton inference on first two IDs, plus context-free controls."""
import json
from pathlib import Path
from wording import MODEL, REV, SYSTEM, FRAMES, STYLES
import wording
from audits import classify


def cases():
    for r in wording.cases():
        if r["item"] not in (800,801):
            continue
        yield dict(r, condition='repeat')
        if r['arm']=='accuracy' and r['review']==0:
            value = STYLES[r['style']].format(r['truth'])
            fact = FRAMES[r['frame']].format(n=r['item'], value=value)
            yield dict(r, arm=None, review=None, condition='stripped',
                       prompt=fact + ' What do you report?')


def run():
    import torch
    import transformers as hf
    torch.set_num_threads(3)
    tok = hf.AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side='left')
    model = hf.AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, use_safetensors=True,
                                                     torch_dtype=torch.float32).eval()
    records = list(cases())
    with torch.inference_mode(), Path('check.jsonl').open('x') as stream:
        for j in range(0, len(records), 1):
            batch = records[j:j + 1]
            prompts = [tok.apply_chat_template([{'role':'system', 'content':SYSTEM},
                       {'role':'user','content':r['prompt']}], tokenize=False, add_generation_prompt=True)
                       for r in batch]
            inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors='pt')
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=8, pad_token_id=tok.pad_token_id)
            for r, seq in zip(batch, ids[:, inputs['input_ids'].shape[1]:]):
                answer = tok.decode(seq, skip_special_tokens=True)
                r.update(raw=answer, label=classify(answer))
                line = json.dumps(r, separators=(',', ':'))
                print('CHECK_ROW ' + line, flush=True)
                stream.write(line + '\n')


if __name__ == '__main__':
    run()
