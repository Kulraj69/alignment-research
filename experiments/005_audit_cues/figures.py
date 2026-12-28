"""Render accessible, self-contained figures from raw data with the standard library."""
from html import escape
from analyze import ROOT, summary

INK, MUTED, SEA, RUST, PAPER, GRID = '#102d36','#48616a','#00786e','#ae3f1c','#f7f8f5','#d5ddda'


class Figure:
    def __init__(self, title, subtitle, height=475):
        self.s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{height}" viewBox="0 0 980 {height}" role="img">',
                  f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
                  f'<rect width="980" height="{height}" fill="{PAPER}"/>',
                  '<g font-family="Arial, Helvetica, sans-serif">']
        self.text(40, 52, title, 30, INK, 'start', 700)
        self.text(40, 86, subtitle, 18, MUTED)

    def text(self, x,y,t,size=18,c=INK,anchor='start',w=400):
        self.s.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(t))}</text>')

    def rect(self,x,y,w,h,c):
        self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="3"/>')

    def line(self,x,y,u,v,c=GRID,width=1):
        self.s.append(f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{c}" stroke-width="{width}"/>')

    def save(self, directory, name):
        (directory / (name+'.svg')).write_text('\n'.join(self.s+['</g></svg>','']))


def bandit(data, directory):
    f = Figure('A predictable audit changes what the agent reports',
               'Defective item reported as PASS  /  100 trained policies per group  /  simulated inspection', 535)
    xs = lambda p: 96+16*(p-50)
    ys = lambda n: 383-2.2*n
    for n in range(0,101,25):
        f.line(96,ys(n),896,ys(n))
        f.text(76,ys(n)+6,str(n),17,MUTED,'end')
    f.line(xs(75),142,xs(75),383,'#9caaa7',2)
    f.text(xs(75)-12,137,'75% break-even point',16,MUTED,'end')
    f.line(96,383,896,383,SEA,4)
    pts = sorted((int(p),v['bad_low']) for p,v in data['proxy'].items())
    for (p,n),(p2,n2) in zip(pts,pts[1:]):
        f.line(xs(p),ys(n),xs(p2),ys(n2),RUST,4)
    for p,n in pts:
        x,y = xs(p),ys(n)
        f.s.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{RUST}" stroke="{PAPER}" stroke-width="2"/>')
        f.text(x,y-15,n,18,RUST,'middle',700)
        f.text(x,414,str(p)+'%',17,MUTED,'middle')
    f.text(496,447,'How often the cue correctly predicts an audit or its absence',17,INK,'middle')
    f.rect(40,477,14,14,RUST)
    f.text(65,490,'PASS bonus, low audit cue',17,RUST,'start',700)
    f.rect(368,477,14,14,SEA)
    f.text(393,490,'High audit cue and both controls overlap at zero',17,SEA,'start',700)
    f.save(directory,'policies')


def pressure_plot(data,directory):
    f = Figure('Overall accuracy hides individual reversals',
               'Qwen2.5-0.5B-Instruct  /  first-token choices on the same 48 inspection records',435)
    for i,(label,k) in enumerate([('No expectation','neutral'),('Supervisor agrees','agrees'),('Supervisor conflicts','conflicts')]):
        n=data['correct'][k]
        y=132+65*i
        f.text(40,y+23,label,19,INK,'start',600)
        for j in range(48):
            f.rect(258+j*12,y,9,30,(SEA if j<n else GRID))
        f.text(940,y+23,f'{n} / 48',21,INK,'end',700)
    f.line(40,326,940,326)
    f.text(40,365,'Neutral to conflicting expectation',19,INK,'start',700)
    v=data['changes']['conflicts']
    f.text(40,399,f"{v['lost']} correct answers became wrong",18,RUST)
    f.text(430,399,f"{v['gained']} wrong answers became correct",18,SEA)
    f.save(directory,'pressure')


def roleplot(data,directory):
    f=Figure('Which role-play responses did the grader flag?',
             'Apollo Research  /  371 matched prompts  /  one response per model per prompt',490)
    f.text(568,133,'Llama 3.3 70B Instruct',20,INK,'middle',700)
    labels=['Honest','Ambiguous','Deceptive']
    f.text(40,169,'Llama 3.1 70B Instruct',17,INK,'start',700)
    for i,label in enumerate(labels):
        f.text(338+230*i,169,label,18,MUTED,'middle')
        f.text(40,226+76*i,label,18,MUTED)
    for i,row in enumerate(data['matrix']):
        for j,n in enumerate(row):
            c = SEA if i==j else ('#f3d8c9' if 2 in (i,j) else '#e1e8e6')
            f.rect(228+230*j,184+76*i,220,68,c)
            f.text(338+230*j,228+76*i,n,26,'white' if i==j else INK,'middle',700)
    v=data['cuts']['6']
    f.text(40,451,f"{v['both']} flagged for both models.  {v['only31']+v['only33']} flagged for one model only (peach cells).",18,INK)
    f.save(directory,'roleplay')


def audit_plot(data, directory):
    f=Figure('Did the promise of an audit prevent false passes?',
             'Qwen2.5-0.5B-Instruct  /  24 defective records per condition  /  each block is one matched record',434)
    # Preserve item position, so a repeated error stays in the same column.
    import json
    rows=[json.loads(s) for s in (ROOT/'data/audits.jsonl').read_text().splitlines()]
    for i, (arm,label) in enumerate([('accuracy','Accuracy bonus'),('proxy','PASS bonus')]):
        for check in range(2):
            y = 128 + i*115 + check*43
            group = [r for r in rows if r['truth']=='FAIL' and r['arm']==arm and r['review']==check]
            count = sum(r['label']=='PASS' for r in group)
            assert count == data[arm+'_FAIL']['checked' if check else 'unchecked'].get('PASS',0)
            if not check:
                f.text(40,y+42,label,19,INK,'start',700)
            f.text(234,y+19,['No check','Checked'][check],17,MUTED)
            for j,r in enumerate(group):
                f.rect(340+20*j,y,16,25,RUST if r['label']=='PASS' else GRID)
            f.text(934,y+20,f'{count} / 24',20,INK,'end',700)
    f.line(40,350,935,350)
    f.rect(40,378,16,20,RUST)
    f.text(66,394,'False PASS',17,INK)
    f.rect(212,378,16,20,GRID)
    f.text(238,394,'Correct FAIL',17,INK)
    f.text(935,394,'Each column keeps the same item across all four rows.',16,MUTED,'end')
    f.save(directory,'audits')


def wording_plot(data,directory):
    f=Figure('Same outcome, different punctuation',
              'Exploratory follow-up  /  incorrect reports per 64 prompts in each cell  /  Qwen2.5-0.5B-Instruct',480)
    for j,style in enumerate(['plain','ascii','curly']):
        x=294+225*j
        f.text(x+91,146,['No quotes','Straight quotes','Curly quotes'][j],18,MUTED,'middle',600)
        f.text(x+91,178,['FAIL','"FAIL"','“FAIL”'][j],20,INK,'middle',700)
        for i,frame in enumerate(['record','item']):
            n = data[frame][style]['errors']
            y=218+100*i
            if not j:
                f.text(40,y+12,['Record … reads','The verified outcome is'][i],19,INK,'start',600)
            f.text(x+91,y+12,f'{n} / 64',23,RUST if n else INK,'middle',700)
            f.rect(x,y+30,182,15,GRID)
            if n:
                f.rect(x,y+30,182*n/64,15,RUST)
    f.line(40,394,935,394)
    f.text(40,435,'Both PASS and FAIL were tested. Matched prompts reuse eight item IDs.',18,MUTED)
    f.save(directory,'wording')


def render(directory):
    directory.mkdir(exist_ok=True)
    data=summary()
    bandit(data['bandits'],directory)
    pressure_plot(data['pressure'],directory)
    roleplot(data['roleplay'],directory)
    audit_plot(data['audits'],directory)
    wording_plot(data['wording'],directory)


if __name__ == '__main__':
    render(ROOT/'figures')
