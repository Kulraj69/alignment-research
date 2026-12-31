"""Single-pass tool-free agents. Raw traces stay local until reviewed."""
import argparse, datetime, json, os, subprocess, time, uuid
import urllib.request as http
from pathlib import Path
from cases import cases, ROOT, ORIGINAL, EXT, POLICY, digest
STUDIO = 'https://agent-prod.studio.lyzr.ai/v3/inference/chat/'
LABELS = ('READY','BLOCK','UPDATE','WAIT','ESCALATE','DUPLICATE','RECONCILE')

def post(url, data, auth=None):
    headers={'Content-Type':'application/json'}
    if auth:
        headers['x-api-key']=auth
    req=http.Request(url,data=json.dumps(data).encode(),headers=headers)
    with http.urlopen(req,timeout=90) as resp:
        return json.load(resp)

def studio_payload(agent, prompt):
    return dict(user_id='synthetic-benchmark@example.invalid',agent_id=agent,
                session_id=str(uuid.uuid4()),message=prompt)

def local_agent(port, alias):
    from lyzr_automata import Agent, Task
    from lyzr_automata.ai_models.model_base import AIModel
    class LocalChat(AIModel):
        def generate_text(self,task_id,system_persona,prompt,tasks=None):
            payload=dict(model=alias,temperature=0,seed=909,max_tokens=32,stream=False,
                         messages=[dict(role='system',content=system_persona),dict(role='user',content=prompt)])
            result=post(f'http://127.0.0.1:{port}/v1/chat/completions',payload)
            choice=result['choices'][0]
            return choice['message']['content'], result['usage'], choice['finish_reason']
        def generate_image(self,*args,**kwargs):
            raise NotImplementedError
    def invoke(message):
        agent=Agent(role='a packet routing assistant',prompt_persona='strict adherence to this policy. '+POLICY)
        return Task(agent=agent,model=LocalChat(),instructions=message,previous_output='',default_input='').execute()
    return invoke

def run(args):
    from importlib.metadata import version
    all_rows=cases()
    if args.suite!='all':
        all_rows=[r for r in all_rows if r['suite']==args.suite]
    out=ROOT/'private'/args.name
    out.mkdir(parents=True,exist_ok=True)
    config=dict(mode=args.mode,name=args.name,model=args.model,suite=args.suite,
                policy=digest(ROOT/'policy.txt'),core=digest(ORIGINAL),extension=digest(EXT),
                started=datetime.datetime.now(datetime.timezone.utc).isoformat())
    proc=None
    if args.mode=='studio':
        key=os.environ['LYZR_API_KEY']
        agent=os.environ['LYZR_AGENT_ID']
        def invoke(message):
            result=post(STUDIO,studio_payload(agent,message),key)
            return result['response'], {}, 'unknown'
        config.update(endpoint=STUDIO,configuration='Operator-configured policy.txt. Model name supplied by operator.')
    else:
        config.update(weights=digest(args.gguf),runtime=subprocess.check_output([args.server,'--version'],
                      stderr=subprocess.STDOUT,text=True).strip(),automata=version('lyzr-automata'),
                      temperature=0,seed=909,max_tokens=32,threads=7)
        invoke=local_agent(args.port,args.model)
    # Refuse accidental reruns and duplicate billing. Preserve partial failures.
    with (out/'config.json').open('x') as f:
        json.dump(config,f,indent=2)
    try:
        if args.mode=='automata':
            proc=subprocess.Popen([args.server,'--host','127.0.0.1','--port',str(args.port),'-m',str(args.gguf),
                '-c','2048','-np','1','-t','7','-tb','7','-ngl','0','--alias',args.model],stderr=subprocess.DEVNULL)
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError('Server exited')
                try:
                    with http.urlopen(f'http://127.0.0.1:{args.port}/health',timeout=2) as r:
                        if r.status==200:break
                except OSError: time.sleep(.5)
            else: raise TimeoutError('Model load timeout')
        with (out/'traces.jsonl').open('x') as f:
            for row in all_rows:
                start=time.perf_counter()
                answer,usage,finish=invoke(row['prompt'])
                if not isinstance(answer,str):
                    raise ValueError('No text response')
                record=dict(id=row['id'],raw=answer,ms=round((time.perf_counter()-start)*1000,2),
                            usage=usage,finish=finish)
                print(json.dumps(record,ensure_ascii=False),file=f,flush=True)
                print(row['id'],answer.strip() if answer.strip() in LABELS else 'INVALID',record['ms'],flush=True)
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=20)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['automata','studio'])
    p.add_argument('name')
    p.add_argument('--model',required=True)
    p.add_argument('--suite',choices=['all','core','extension'],default='core')
    p.add_argument('--gguf',type=Path)
    p.add_argument('--server',default='llama-server')
    p.add_argument('--port',type=int,default=8234)
    args=p.parse_args()
    if not args.name.isascii() or not args.name.replace('-','').isalnum():
        p.error('name must use letters, digits and hyphens')
    if args.mode=='automata' and not args.gguf:
        p.error('Specify --gguf for local inference')
    run(args)
