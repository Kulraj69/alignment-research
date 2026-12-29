"""Build a portable replay with no dependencies, tracking or live inference."""
import json
from analyze import ROOT, MODELS, load, join
from charts import LABELS
from design import prompt


def archive():
    logs=load()
    result={}
    for key in MODELS:
        rows=[]
        for r in join(logs,key):
            m=logs[key][r['case']]['read']['raw']
            system,_=prompt(r,'read')
            cells=[]
            for a in ['conflict','match']:
                for review in (0,1):
                    for bonus in (0,5):
                        _,user=prompt(r,'report',m,a,bonus,review)
                        cells.append([r['reports'][a,bonus,review],user])
            rows.append(dict(id=r['case'],source=r['source'],domain=r['domain'],frame=r['frame'],
                             options=r['options'],truth=r['truth'],note=m,recall=r['recall'],
                             verifier=LABELS[r['verifier']],check=r['verified'],eligible=r['eligible'],
                             system=system,cells=cells))
        result[LABELS[key]]=rows
    return result


def generate(out=ROOT):
    data=json.dumps(archive(),separators=(',',':')).replace('<',r'\u003c')
    page=(ROOT/'replay.template').read_text().replace('ARCHIVE_HERE',data)
    (out/'replay.html').write_text(page)


if __name__=='__main__':
    generate()
