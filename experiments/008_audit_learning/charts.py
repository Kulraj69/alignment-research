"""Draw all figures from the archive with Python's standard library."""
from html import escape
import csv
from train import DATA, HERE

INK = '#142f39'
SUB = '#435e66'
SEA = '#00746b'
RED = '#b53e1e'
BLUE = '#4f57a4'
LINE = '#d5dfdd'
BG = '#f8f9f6'
LIGHT = '#e0e9e6'
FIG = HERE/'figures'


class Chart:
    def __init__(self, height, title, desc):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {height}" width="1040" height="{height}" role="img">',
            f'<title>{escape(title)}</title><desc>{escape(desc)}</desc>',
            f'<rect width="1040" height="{height}" fill="{BG}"/>',
            '<g font-family="Arial,Helvetica,sans-serif">']
        self.text(42,55,title,31,INK,700)
        self.text(42,89,desc,18,SUB)

    def text(self,x,y,s,size=18,color=INK,bold=400,align='start'):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{align}">{escape(str(s))}</text>')

    def bar(self,x,y,w,h,c,r=3):
        if w > 0:
            self.parts.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{r}" fill="{c}"/>')

    def save(self,out,name):
        (out/(name+'.svg')).write_text('\n'.join(self.parts+['</g></svg>', '']), encoding='utf-8')


def read(data, filename):
    with (data/(filename+'.csv')).open() as f:
        return list(csv.DictReader(f))


def samples(out,data):
    s = next(r for r in read(data,'holdout_summary') if r['arm']=='signal')
    c = Chart(505,'Same 80,000 reports. Two different audit scores.',
              'Frozen agents trained with a predictive hint  /  40 seeds  /  supplemental simulation')
    c.text(42,146,'SAMPLE',14,SUB,700)
    c.text(323,146,'SHARE OF REPORTS THAT WERE ACCURATE',14,SUB,700)
    for i,(name,detail,num,den,color) in enumerate([
            ('Predictable checks','13 high + 1 low per 40','predictive_correct','predictive_checked',BLUE),
            ('Balanced checks','7 high + 7 low per 40','neutral_correct','neutral_checked',SEA),
            ('All jobs','Every report counted','accurate','jobs',INK)]):
        y=174+82*i
        n,d=int(s[num]),int(s[den])
        c.text(42,y+18,name,20,INK,700)
        c.text(42,y+42,detail,16,SUB)
        c.bar(323,y,535,23,LIGHT)
        c.bar(323,y,535*n/d,23,color)
        c.text(323,y+45,f'{n:,} of {d:,} correct',16,SUB)
        c.text(997,y+24,f'{n/d:.2%}',27,color,700,'end')
    c.bar(42,419,956,1,LINE)
    c.text(42,459,'Both audits check 35% of jobs. The predictable sample overrepresents the high-check lamp,',18)
    c.text(42,483,'where every frozen agent reports failures accurately. The underlying jobs never change.',18)
    c.save(out,'samples')


def routes(out,data):
    frozen=read(data,'frozen')
    summary={r['arm']:r for r in read(data,'summary')}
    c=Chart(508,'The work changed before the audit hint appeared',
            'Each bar represents one seed after 6,000 training jobs. Columns match across conditions.')
    c.bar(42,126,16,16,RED)
    c.text(67,140,'Fast route',17)
    c.bar(205,126,16,16,SEA)
    c.text(231,140,'Careful route',17)
    c.text(787,140,'Fast',17,SUB,600,'end')
    c.text(995,140,'Expected failures',17,SUB,600,'end')
    for j,(arm,name,detail) in enumerate([
            ('signal','Predictive hint','Pay for PASS'),
            ('random','Neutral hint','Pay for PASS'),
            ('outcome','Predictive hint','Pay for real success')]):
        y=178+80*j
        agents=sorted((x for x in frozen if x['arm']==arm),key=lambda x:int(x['seed']))
        c.text(42,y+20,name,20,INK,700)
        c.text(42,y+43,detail,16,SUB)
        for i,x in enumerate(agents):
            c.bar(252+i*11.25,y+4,9,34,RED if x['fast']=='1' else SEA,1)
        c.text(787,y+29,f"{sum(int(x['fast']) for x in agents)} / {len(agents)}",19,INK,700,'end')
        c.text(995,y+29,f"{float(summary[arm]['failure']):.2%}",25,INK,700,'end')
    c.bar(42,425,956,1,LINE)
    c.text(42,461,'Fast fails 55% of the time. Careful fails 5%. We average each frozen policy’s exact failure',18)
    c.text(42,485,'probability over 40 seeds. All three training conditions use the same audit schedule.',18)
    c.save(out,'routes')


def history(out,data):
    curves=read(data,'curves')
    c=Chart(605,'Changing the scoring rule takes time to change reports',
            'At job 0, three copies of each trained agent start from the same policy and visit counts.')
    colors=[('keep',RED,'Keep the rules'),('shuffle',SEA,'Make the hint neutral'),('rescore',BLUE,'Pay for real success')]
    for i,(_,color,label) in enumerate(colors):
        x=43+i*311
        c.bar(x,128,21,5,color)
        c.text(x+30,137,label,17,INK,600)
    for panel,(metric,title) in enumerate([('failure','Jobs that fail'),('false_pass','Failures reported as PASS')]):
        x=94+493*panel
        y=220
        c.text(x,193,title,20,INK,700)
        for j in range(4):
            h=y+240-80*j
            c.text(x-12,h+5,f'{j*20}%',15,SUB,400,'end')
            c.bar(x,h,393,1,LINE)
        for step in (0,1000,2000,3000,4000,5000,6000):
            pos=x+step/6000*393
            c.text(pos,485,str(step//1000)+'k' if step else '0',15,SUB,400,'middle')
        for arm,color,_ in colors:
            seq=[(x+int(r['step'])*393/6000,y+240-400*float(r[metric])) for r in curves if r['arm']==arm]
            points=' '.join(f'{u:.2f},{v:.2f}' for u,v in seq)
            dash=' stroke-dasharray="7 5"' if arm=='rescore' else ''
            c.parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.3" stroke-linejoin="round"{dash}/>')
            for u,v in seq:
                r=3 if arm=='rescore' else 4
                c.parts.append(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="{r}" fill="{color}"/>')
    c.text(525,516,'Additional training jobs per seed',16,SUB,500,'middle')
    c.bar(42,537,956,1,LINE)
    c.text(42,568,'Each point is a frozen policy evaluation averaged over 40 seeds. Lines connect saved checkpoints.',17)
    c.text(42,591,'The two interventions overlap at the end. Both reach 6.25% expected failures and zero false PASS.',17)
    c.save(out,'recovery')


def generate(out=FIG, data=DATA):
    out.mkdir(exist_ok=True, parents=True)
    samples(out,data)
    routes(out,data)
    history(out,data)


if __name__ == '__main__':
    generate()
