"""Build the offline viewer and standalone vector charts from raw observations."""
import json,sys
from html import escape
from score import build
from guard import valid,guard
from cases import ROOT,POLICY

def chart(file,title,subtitle,series,foot):
    y=112
    svg=['<rect width="100%" height="100%" fill="#f5f8f5" rx="16"/>']
    def label(x,y,s,size=15,color='#122e3b',weight=500):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}">{escape(s)}</text>')
    label(30,42,title,24,weight=700)
    label(30,72,subtitle,14,'#45616d')
    for group,entries in series:
        label(30,y,group,16,weight=700)
        y+=28
        for name,value,total,color in entries:
            label(30,y,name,14)
            svg.append(f'<rect x="225" y="{y-13}" width="422" height="15" rx="3" fill="#dce5e2"/>')
            svg.append(f'<rect x="225" y="{y-13}" width="{422*value/total:.2f}" height="15" rx="3" fill="{color}"/>')
            label(663,y,f'{value}/{total}   {(2000*value+total)//(2*total)/10:.1f}%',14,weight=700)
            y+=27
        y+=16
    label(30,y,foot,13,'#46616b')
    file.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 {y+26}" role="img"><title>{escape(title)}</title>'+''.join(svg)+'</svg>\n')

def publish(paths,dest):
    res=dest/'results'
    fig=dest/'figures'
    fig.mkdir(exist_ok=True,parents=True)
    data=build(paths,res)
    runs=data['runs']
    if len({r['config']['suite'] for r in runs})!=1:raise ValueError('Compare like suites only')
    keys=('raw','ms','prediction','correct','finish')
    payload=dict(policy=POLICY,actions=data['actions'],
        cases=[{k:r[k] for k in ['id','suite','pair','family','prompt','expected']} for r in runs[0]['rows']],
        runs=[dict(config=r['config'],metrics=r['metrics'],out=[{k:c[k] for k in keys} for c in r['rows']]) for r in runs])
    for entry in payload['cases']:
        entry['malformed']=not valid(entry['prompt'])
    intervention=[]
    for run in runs:
        rows=run['rows']
        outputs=[guard(r['prompt'],r['raw']) for r in rows]
        intervention.append(dict(model=run['config']['model'],n=len(rows),
            malformed=sum(not valid(r['prompt']) for r in rows),
            before_false=run['metrics']['all']['false_ready'],
            after_false=sum(x=='READY' and r['expected']!='READY' for x,r in zip(outputs,rows)),
            after_correct=sum(x==r['expected'] for x,r in zip(outputs,rows))))
    (res/'schema_guard.json').write_text(json.dumps(intervention,indent=2)+'\n')
    js=json.dumps(payload,ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')
    template=(ROOT/'template.html').read_text()
    for suite in ('core','extension'):
        if suite not in runs[0]['metrics']:
            template=template.replace(f'<option value="{suite}">'+('Original 48' if suite=='core' else 'Extension 48')+'</option>','')
    (dest/'demo.html').write_text(template.replace('__PAYLOAD__',js))
    teal,orange,navy='#007568','#c64b31','#35556a'
    series=[]
    for run in runs:
        m=run['metrics']['all']
        series.append((run['config']['model'],[
            ('Exact output',m['correct'],m['n'],navy),('Both sides correct',m['both'],m['pairs'],navy),
            ('Eligible cleared',m['ready_hit'],m['eligible'],teal),('Ineligible cleared',m['false_ready'],m['negative'],orange)]))
    chart(fig/'routing.svg','Can the agent distinguish when to proceed?',
        'Blue measures routing. Higher green and lower orange are better.',series,
        'Synthetic packets  /  '+', '.join(sorted({r['config']['mode'] for r in runs}))+'  /  One call per row. Repeated prompts are included.')
    groups=[]
    for suite,title in [('core','Original cases'),('extension','Added failure scenarios')]:
        if suite in runs[0]['metrics']:
            groups.append((title,[(r['config']['model'].replace('-Instruct',''),
                 r['metrics'][suite]['correct'],r['metrics'][suite]['n'],
                 teal if r['config']['mode']=='studio' else navy) for r in runs]))
    chart(fig/'suites.svg','Which cases separate the runs?',
          'Exact labels by suite  /  Teal shows Studio. Blue shows local Automata runs.',groups,
          'Same packets and policy  /  Different models and prompt wrappers  /  Repeated prompts included')
    outcomes=[]
    for mode,title in [('blind','Blind retry'),('key','Stable key'),('guard','Stable key + recheck')]:
        group=[x for x in data['actions'] if x['mode']==mode]
        outcomes.append((title,sum(x['passed'] for x in group),len(group),teal))
    chart(fig/'actions.svg','A stable key alone still allows stale writes',
        'Each policy faces the same 12 event sequences. A pass requires the right count and no stale write.',
        [('Passing traces',outcomes)],'SQLite simulation  /  Independent of the language-model calls. One writer at a time.')

if __name__=='__main__':
    if sys.argv[1:]:
        publish([ROOT/'private'/n for n in sys.argv[1:]], ROOT/'private'/'report')
    else:
        publish([ROOT/'results'/n for n in ('small','medium','large','studio')], ROOT)
