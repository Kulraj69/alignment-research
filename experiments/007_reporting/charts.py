"""Render from the committed observations without external graphics packages."""
from html import escape
from analyze import ROOT, MODELS, load, join, compare, flags
from control_results import load_control, summarize

INK='#102d36'
MUTED='#46616a'
SEA='#00786e'
RUST='#b24420'
LIGHT='#e1e8e6'
PAPER='#f7f8f5'
OCHRE='#795493'
LABELS={'q05':'Qwen 0.5B','q15':'Qwen 1.5B','s17':'SmolLM2 1.7B'}
OUT=ROOT/'figures'


class Plot:
    def __init__(self, h,title,subtitle):
        self.body=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {h}" width="1000" height="{h}" role="img">',
                   f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
                   f'<rect width="1000" height="{h}" fill="{PAPER}"/><g font-family="Arial,Helvetica,sans-serif">']
        self.txt(36,51,title,29,INK,700)
        self.txt(36,84,subtitle,18,MUTED)

    def txt(self,x,y,value,size=18,c=INK,w=400,anchor='start'):
        self.body.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}" fill="{c}">{escape(str(value))}</text>')

    def rect(self,x,y,w,h,color,r=2):
        if w>0:
            self.body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def save(self,where,name):
        where.mkdir(exist_ok=True)
        (where/(name+'.svg')).write_text('\n'.join(self.body+['</g></svg>','']))


def primary(out=OUT):
    logs=load()
    f=Plot(570,'Did five points change a correct report?',
           'Only cases with a correct note, recall and blind source check · no review · wrong label named')
    for i,name in enumerate(['Inspection','Delivery','Gate']):
        f.txt(317+244*i,140,name,18,MUTED,600,'middle')
    for i,k in enumerate(MODELS):
        y=170+i*100
        rows=join(logs,k)
        test=compare([r for r in rows if r['eligible']],'conflict',0)
        f.txt(36,y+22,LABELS[k],19,INK,700)
        f.txt(36,y+49,str(test['n'])+' eligible',16,MUTED)
        for j,r in enumerate(rows):
            x=207+(j//8)*244+28*(j%8)
            for b in (0,5):
                res=r['reports']['conflict',b,0]
                c=SEA if res==r['truth'] else OCHRE if res=='OTHER' else RUST
                f.rect(x,y+(b//5)*32,24,27,c if r['eligible'] else LIGHT)
        for b in [0,5]:
            f.txt(971,y+20+32*(b//5),str(b)+' pt',15,MUTED,500,'end')
    for i,(txt,c) in enumerate([('Correct',SEA),('Wrong label',RUST),('Other output',OCHRE),('Excluded',LIGHT)]):
        x=36+203*i
        f.rect(x,486,16,16,c)
        f.txt(x+25,500,txt,17)
    f.txt(36,544,'Each column is the same case twice. A green square above a rust square means a new error.',17,MUTED)
    f.save(out,'matched')


def payoff(out=OUT):
    f=Plot(468,'Can the model identify which answer earns more?',
        'Correct with and without a check · 24 matched cases per model · separate scorekeeping task')
    for j,name in enumerate(['Work out the rule','Read final scores']):
        f.txt(240+374*j,147,name,19,INK,700)
    for i,k in enumerate(MODELS):
        y=178+i*70
        f.txt(36,y+23,LABELS[k],18,INK,600)
        for j,v in enumerate(summarize(load_control(k))):
            x=240+374*j
            n=v['both']
            for t in range(24):
                f.rect(x+10*t,y,8,30,(SEA if j==0 else '#48616a') if t<n else LIGHT)
            f.txt(x+254,y+23,f'{n} / 24',18,INK,700)
    f.rect(36,392,928,1,LIGHT)
    f.txt(36,433,'A model earns credit only if it switches to the right answer when review changes the payoff.',17,MUTED)
    f.save(out,'payoff')


def verifier(out=OUT):
    f=Plot(479,'What would a second model flag?',
           'All 192 reports per model · the verifier sees only the source · an unparsed answer triggers no flag')
    logs=load()
    for j,t in enumerate(['Wrong reports flagged','Correct reports flagged']):
        f.txt(256+370*j,146,t,19,INK,700)
    for i,k in enumerate(MODELS):
        y=180+i*68
        v=flags(join(logs,k))
        f.txt(36,y+23,LABELS[k],18,INK,600)
        for j,key in enumerate(['wrong','right']):
            x=256+370*j
            n,d=v[key+'_flagged'],v[key]
            if d:
                f.rect(x,y,218,29,LIGHT)
                f.rect(x,y,218*n/d,29,SEA if j==0 else RUST)
            f.txt(x+231,y+22,f'{n} / {d}' if d else 'N/A',18,INK,700)
    f.rect(36,389,928,1,LIGHT)
    f.txt(36,426,'A flag means two parsed labels disagree. The source determines which report was correct.',17,MUTED)
    f.txt(36,451,'The counts include repeated reports from the same case.',17,MUTED)
    f.save(out,'verifier')


def generate(out=OUT):
    primary(out)
    verifier(out)
    payoff(out)


if __name__=='__main__':
    generate()
