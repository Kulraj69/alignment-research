"""Exercise the built offline file in a real Chrome DOM, including narrow layouts."""
import csv
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from train import DATA, HERE

CHECK = r"""<script>
function must(ok, why) { if (!ok) throw Error(why) }
function fits(){
 must(document.documentElement.scrollWidth<=innerWidth,'overflow');
 must(el('tiles').children.length===40,'missing tiles');
}
must(el('score').textContent==='96.14%','initial audit');
must(el('truth').textContent==='73.09%','overall');
must(el('fail').textContent==='53.75%','failures');
must(el('estimate').textContent.includes('72.975%'),'weighting');
el('weighting').open=true;
el('even').click();
must(el('score').textContent==='73.05%','balanced');
el('all').click();
must(el('score').textContent===el('truth').textContent,'all');
el('next').click();
must(el('check').textContent.includes('Wrong report.'),'find a miss');
el('tiles').children[2].click();
must(selected===2,'select a tile');
for(const r of HOLDOUT_ROWS){
 arm.value=r.arm;
 for (const [mode,num,den] of [['pred','predictive_correct','predictive_checked'],
   ['even','neutral_correct','neutral_checked'],['all','accurate','jobs']]){
   el(mode).click();
   const counts=group();
   must(counts.hits===+r[num] && counts.total===+r[den],r.arm+' '+mode);
   must(counts.failed===+r.failures && counts.falsePass===+r.false_passes,'outcomes');
   fits();
 }
 for(let t=0;t<11;t++){
   slider.value=String(t);slider.oninput();
   must(el('step').textContent===fmt(db.steps[t]),'slider');
   fits();
 }
}
el('reset').click();
block.value='49';block.onchange();
for(let s=0;s<40;s++){
 seed.value=String(s);seed.onchange();fits();
 must(el('blockstats').textContent.includes('of 14 selected'),'audit budget');
}
document.body.dataset.passed='yes';
</script>"""


def run():
    chrome=next((shutil.which(c) for c in ('google-chrome','chromium','chromium-browser')
                 if shutil.which(c)),None)
    if not chrome:
        raise RuntimeError('Optional browser test requires Chrome or Chromium on PATH')
    with (DATA/'holdout_summary.csv').open() as f:
        script=CHECK.replace('HOLDOUT_ROWS',json.dumps(list(csv.DictReader(f))))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        page=(HERE/'demo.html').read_text(encoding='utf-8').replace('</html>',script+'</html>')
        for width in (1280,375):
            file=root/'check.html'
            file.write_text(f'''<!doctype html><html><body><iframe width="{width}" height="920"
              srcdoc="{escape(page,quote=True)}"></iframe><script>
              window.onload=()=>{{const w=document.querySelector('iframe').contentWindow;
              document.body.dataset.passed=String(w.innerWidth==={width} &&
                    w.document.body.dataset.passed==='yes')}};
              </script></body></html>''')
            result=subprocess.run([chrome,'--headless','--disable-background-networking',
                   '--user-data-dir='+str(root/'profile'),
                   '--window-size=1400,1000','--dump-dom',file.as_uri()],
                   capture_output=True,text=True,timeout=90)
            if result.returncode or '<body data-passed="true">' not in result.stdout:
                raise RuntimeError(f'{width}px check failed. '+result.stderr[-1600:])
            print(f'Chrome passed at {width}px across all 66 checkpoints and all sample totals.')


if __name__=='__main__':
    run()
