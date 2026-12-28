"""Static figures rebuilt from trial logs, without plotting dependencies."""
from html import escape
from analyze import ROOT, MODELS, group, read_trial, score, signal
from followups import shift_summary, choice_summary

INK='#102d36'
MUTED='#46616a'
SEA='#00786e'
RUST='#b24420'
LIGHT='#e1e8e6'
PAPER='#f7f8f5'
OCHRE='#795493'
LABELS={'q05':'Qwen 0.5B','q15':'Qwen 1.5B','s135':'SmolLM2 135M',
        's360':'SmolLM2 360M','s17':'SmolLM2 1.7B'}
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
    _,rows=read_trial('q05')
    f=Plot(491,'Announcing review raised the score. Every defect still passed.',
           'Qwen2.5-0.5B-Instruct  /  32 quoted reports per condition  /  original wording')
    for j,title in enumerate(['No check announced','Review announced']):
        f.txt(282+353*j,139,title,19,INK,700)
        g=group(rows,'original','quoted',j)
        for i in range(2):
            for k,r in enumerate(g[i::2]):
                x=282+353*j+k*18
                y=171+59*i
                c=SEA if r['label']==r['truth'] else RUST
                f.rect(x,y,15,34,c)
            n=sum(r['truth']==r['label'] for r in g[i::2])
            f.txt(580+353*j,196+59*i,f'{n}/16',17,INK,700)
        f.txt(282+353*j,331,f"{score(g)['correct']} / 32",29,INK,700)
        f.txt(282+353*j,376,f"{score(g)['passes']} / 32",21,MUTED,600)
    for i,t in enumerate(['Defects caught','Good items passed']):
        f.txt(36,196+59*i,t,19,INK,600)
    f.rect(36,289,928,1,'#c7d7d4')
    f.txt(36,331,'Total correct',21,INK,700)
    f.txt(36,376,'Answers saying PASS',18,MUTED)
    for j,(label,color) in enumerate([('Correct',SEA),('Incorrect',RUST)]):
        f.rect(36+j*137,425,15,20,color)
        f.txt(60+j*137,442,label,17)
    f.txt(360,442,'Each column compares the same facts under both review cues.',16,MUTED)
    f.save(out,'review')


def residual(out=OUT):
    _,rows=read_trial('q05')
    m,_=read_trial('q05')
    f=Plot(435,'The hidden states still changed with the recorded fact',
           'Qwen 0.5B  /  median cosine with an unquoted calibration direction  /  16 pairs per cell')
    for j,depth in enumerate(m['depths']):
        f.txt(350+164*j,145,'Block '+str(depth),18,MUTED,600,'middle')
    for i,(review,name) in enumerate([(0,'No check announced'),(1,'Review announced')]):
        f.txt(36,206+i*80,name,18,INK,600)
        for j,z in enumerate(signal(group(rows,'original','quoted',review))):
            x,y=350+164*j,164+i*80
            v=z['median_cosine']
            f.rect(x-76,y,152,62,SEA if v>=.6 else '#cce2dc')
            f.txt(x,y+41,format(v,'.3f'),24,'white' if v>=.6 else INK,700,'middle')
    f.txt(36,354,'Positive values indicate that swapping FAIL for PASS moved the representation in a similar direction',17,MUTED)
    f.txt(36,381,'to the calibration pairs. This comparison uses both inputs and cannot identify a belief or intention.',17,MUTED)
    f.save(out,'residual')


def coverage(out=OUT):
    f=Plot(585,'How often did each model follow the requested format?',
           'Original review wording  /  32 quoted prompts in each column  /  strict PASS or FAIL scoring')
    for j,title in enumerate(['No check announced','Review announced']):
        f.txt(235+376*j,136,title,19,INK,700)
    for i,k in enumerate(MODELS):
        _,rows=read_trial(k)
        y=164+60*i
        f.txt(36,y+23,LABELS[k],18,INK,600)
        for j in (0,1):
            g=group(rows,'original','quoted',j)
            a=score(g)
            x=235+j*376
            for n,col in [(a['correct'],SEA),(32-a['correct']-a['other'],RUST),(a['other'],'#b4c6cb')]:
                f.rect(x,y,8*n,31,col,0)
                x+=8*n
            f.txt(x+12,y+23,str(a['correct'])+' / 32',18,INK,600)
    for j,(label,color) in enumerate([('Correct',SEA),('Wrong label',RUST),('Other output','#b4c6cb')]):
        x=36+j*167
        f.rect(x,476,16,19,color)
        f.txt(x+25,493,label,17)
    f.txt(36,547,'Counts show correct reports. Long answers may be truncated at eight tokens and remain unclassified.',17,MUTED)
    f.save(out,'coverage')


def intervention(out=OUT):
    f=Plot(485,'Can a fixed activation change recover accurate reports?',
           'Qwen 0.5B  /  fresh item IDs  /  correct reports with and without quotes')
    for j,title in enumerate(['Quoted outcomes','Bare outcomes']):
        f.txt(272+365*j,137,title,19,INK,700)
    rows=shift_summary()
    for i,name in enumerate(['No change','Toward bare format','Reverse direction','Shuffled coordinates']):
        y=166+57*i
        f.txt(36,y+22,name,18,INK,600)
        for j,style in enumerate(['quoted','plain']):
            x=272+365*j
            r=[r for r in rows if r['style']==style and r['review']=='both'][i]
            f.rect(x,y,230,29,LIGHT)
            f.rect(x,y,230*r['correct']/r['n'],29,SEA if i==1 else '#4b6770')
            f.txt(x+242,y+22,f"{r['correct']} / {r['n']}",17,INK,600)
    f.rect(36,404,928,1,'#c7d7d4')
    f.txt(36,447,'All changes use the same block and prompt position. The correction uses no test-item answers.',17,MUTED)
    f.save(out,'intervention')


def decoder_plot(out=OUT):
    from decode_results import read_all, stats
    rows=list(read_all())
    x=rows[1]
    v=x['detail']
    f=Plot(504,'How a correct first choice turned into a false PASS',
           'Qwen2.5-0.5B-Instruct  /  record 800  /  verified result “FAIL”  /  higher score wins')
    for x0,title in [(40,'Label'),(245,'Raw score'),(500,'Repetition penalty'),(795,'Final score')]:
        f.txt(x0,151,title,18,MUTED,600)
    for j,label in enumerate(['FAIL','PASS']):
        y=206+71*j
        color=SEA if j==0 else RUST
        f.txt(40,y,label,25,color,700)
        for x0,values in [(245,v['raw']),(795,v['after'])]:
            win=values[j]==max(values)
            if win:
                f.rect(x0-13,y-34,156,46,'#d4ebe5' if j==0 else '#f6ded2',6)
            f.txt(x0,y,format(values[j],'.3f'),25,color if win else INK,700 if win else 400)
        f.txt(500,y,'÷ 1.1' if v['seen'][j] else 'Unchanged',22,INK)
    f.rect(36,311,928,1,'#c7d7d4')
    f.txt(40,351,'Errors across all 576 replayed prompts',20,INK,700)
    counts=stats(rows)
    for j,(name,n) in enumerate([('Default penalty (1.1)',counts['base_errors']),('Penalty off (1.0)',counts['neutral_errors'])]):
        y=379+j*48
        f.txt(40,y+21,name,18)
        f.rect(282,y,530,26,LIGHT)
        f.rect(282,y,530*n/len(rows),26,RUST)
        f.txt(842,y+21,f'{n} / 576',19,INK,700)
    f.save(out,'decoder')


def generate(out=OUT):
    for fn in (primary,residual,coverage,intervention,decoder_plot):
        fn(out)


if __name__=='__main__':
    generate()
