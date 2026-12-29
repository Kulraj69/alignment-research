"""Optional layout and interaction check using installed headless Chrome."""
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parent
CHECK="""<script>
function must(ok){if (!ok) throw new Error('Replay check failed')}
function fits(){must(document.documentElement.scrollWidth<=innerWidth)}
function answers(){return Array.from(grid.querySelectorAll('strong'),x=>x.textContent).join(' ')}
const grid=el('grid');
must(answers()==='FAIL PASS');
el('reveal').click();
must(answers()==='FAIL PASS FAIL PASS');
grid.querySelectorAll('button')[2].click();
must(el('details').open && el('prompt').textContent.includes('earns 0 points.'));
fits();
for (const option of model.options) {
 model.value=option.value;
 for (const choice of picker.options) {
  picker.value=choice.value;
  for (const t of target.options) {
   target.value=t.value;target.onchange();fits();
   must(grid.querySelectorAll('button').length===4);
  }
 }
}
document.body.dataset.passed='yes';
</script>"""


def check():
    browser=next((shutil.which(n) for n in ('google-chrome','chromium','chromium-browser')
                  if shutil.which(n)),None)
    if not browser:
        raise RuntimeError('This optional check requires Chrome or Chromium on PATH.')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'check.html'
        path.write_text((ROOT/'replay.html').read_text().replace('</html>',CHECK+'</html>'))
        for size in ('1280,940','375,820'):
            run=subprocess.run([browser,'--headless','--disable-background-networking',
                                '--user-data-dir='+tmp+'/profile','--window-size='+size,
                                '--dump-dom',path.as_uri()],text=True,capture_output=True,timeout=60)
            if run.returncode or '<body data-passed="yes">' not in run.stdout:
                raise RuntimeError(size+' failed. '+run.stderr[-1200:])
            print('Browser check passed at requested window size '+size)


if __name__=='__main__':
    check()
