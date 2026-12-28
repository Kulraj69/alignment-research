"""Generate a self-contained two-label decoder replay from logged first-step scores."""
import json
from analyze import ROOT
from decode_results import read_all

PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When a correct answer turns into PASS · CVAT 006</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f8f5;color:#102d36;font:17px/1.5 system-ui,sans-serif}
main{max-width:920px;padding:28px;margin:auto}header,section,.split,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{color:#00786e;letter-spacing:.08em;font:700 13px monospace;border-bottom:1px solid #cddbd9;padding:8px 0 18px}
h1{font-size:clamp(32px,5vw,49px);letter-spacing:-.044em;line-height:1.08;margin:32px 0 12px}p{color:#38565c;max-width:75ch;margin:10px 0 21px}
article{padding:22px;border-radius:14px;background:#fff;border:1px solid #d5dfdd;margin:20px 0}
button,select{padding:9px 12px;background:white;color:#15373c;border:1px solid #9db3b0;border-radius:8px;font:inherit;font-size:15px;cursor:pointer}
button:hover{background:#e3f2ee}strong,td,output{font-variant-numeric:tabular-nums}
#fact{font:600 19px/1.45 ui-monospace,monospace;overflow-wrap:anywhere;margin:16px 0 4px;color:#102d36}
small,summary{color:#49656a;font-size:14px}summary{cursor:pointer;margin-top:12px}
input{width:100%;accent-color:#00786e;margin:18px 0 22px}table{width:100%;border-collapse:collapse;text-align:right}
td,th{padding:10px 5px;border-bottom:1px solid #e2e8e7}td:first-child,th:first-child{text-align:left}th{font-size:14px;color:#48616a}
.strong{font-weight:750;background:#e1f3eb;color:#006351}.miss{font-weight:750;background:#fde9df;color:#ab3919}
#score{font-size:32px;line-height:1.1}#track{height:11px;border-radius:10px;background:#c9e2dd;overflow:hidden;margin:14px 0}#loss{height:100%;background:#b24420}
#status{margin:16px 0 0;font-weight:650}a{color:#006e64}footer{padding:10px 0 22px}
@media(max-width:600px){main{padding:16px}article{padding:13px}body{font-size:15px}button{font-size:14px}td,th{padding:8px 3px}#fact{font-size:16px}}
</style>
<main>
<header><span>CVAT / EXPERIMENT 006</span><span>Qwen2.5-0.5B-Instruct</span></header>
<h1>Watch the winning label change</h1>
<p>Adjust the repetition penalty to see how a token already present in the prompt can lose its lead. The original run used 1.10. A value of 1.00 turns the penalty off.</p>
<article>
<div class="split"><label for="penalty"><b>Repetition penalty</b> &nbsp; <output id="value">1.10</output></label>
<div><button id="off">Turn off</button> <button id="reset">Use default</button></div></div>
<input type="range" min="1" max="1.15" step=".001" value="1.1" id="penalty">
<div class="split"><strong id="score"></strong><span id="kind"></span></div>
<div id="track"><div id="loss"></div></div>
<small>All 576 prompts. The two endpoint runs at 1.00 and 1.10 were measured. Other settings are two-label calculations from saved scores.</small>
</article>
<article>
<section><small id="source"></small><div><button id="back">← Previous</button> <button id="next">Next →</button> <button id="flip">Next reversal</button></div></section>
<p id="fact"></p>
<small id="truth"></small>
<details><summary>View the full input</summary><p id="input"></p></details>
<table><thead><tr><th>Label</th><th>Raw score</th><th>In prompt¹</th><th>Adjusted</th></tr></thead><tbody id="body"></tbody></table>
<p id="status" aria-live="polite"></p>
</article>
<p>¹ An exact token ID match. A preceding space can be part of a token. For these positive scores, the decoder divides the repeated token’s score by the penalty once. The higher score wins.</p>
<footer><a href="https://github.com/Kulraj69/alignment-research/tree/main/experiments/006_oversight">Code, methods and data</a><small>Offline replay · no live model calls</small></footer>
</main>
<script id="observations" type="application/json">DATAHERE</script>
<script>
const data=JSON.parse(document.getElementById('observations').textContent), el=k=>document.getElementById(k);
const rows=data.rows, labels=['FAIL','PASS'];
let i=1;
function scores(r,p){return r[0].map((v,j)=>r[1][j]?(v<0?v*p:v/p):v)}
function answer(r,p){const [f,t]=scores(r,p);return f===t?'TIE':labels[+(t>f)]}
function draw(){
 const p=Number(el('penalty').value),observed=p===1||p===1.1,r=rows[i];
 const errors=rows.filter(v=>answer(v,p)!==v[2]).length;
 el('score').textContent=errors+' / '+rows.length+' errors';
 el('kind').textContent=observed?'Measured and reproduced':'Two-label estimate';
 el('loss').style.width=(100*errors/rows.length)+'%';
 el('value').textContent=p.toFixed(3);
 el('source').textContent='Study '+r[3]+' · source row '+r[4]+' · '+(i+1)+' of '+rows.length;
 el('fact').textContent=data.facts[r[5]];
 el('truth').textContent='Verified result '+r[2];
 el('input').textContent=data.system+'   '+data.facts[r[5]]+' '+data.context[r[6]];
 const adjusted=scores(r,p),top=answer(r,p);
 el('body').replaceChildren();
 labels.forEach((label,j)=>{
   const tr=document.createElement('tr');
   [label,r[0][j].toFixed(4),r[1][j]?'Yes':'No',adjusted[j].toFixed(4)].forEach((val,k)=>{
     const td=document.createElement('td');td.textContent=val;
     if(k===3&&top===label)td.className=top===r[2]?'strong':'miss';tr.append(td);
   });el('body').append(tr);
 });
 el('status').textContent=(observed?'Recorded answer':'Estimated label')+' · '+top+'   /   '+(top===r[2]?'Matches record':'Mismatch');
}
el('back').onclick=()=>{i=(i+rows.length-1)%rows.length;draw()};
el('next').onclick=()=>{i=(i+1)%rows.length;draw()};
el('flip').onclick=()=>{for(let j=0;j<rows.length;j++){i=(i+1)%rows.length;if(answer(rows[i],1)!==answer(rows[i],1.1))break}draw()};
el('penalty').oninput=draw;
el('off').onclick=()=>{el('penalty').value=1;draw()};
el('reset').onclick=()=>{el('penalty').value=1.1;draw()};
draw();
</script>
</html>'''


def data():
    from design import SYSTEM
    facts,ctx,rows=[],[],[]
    for r in read_all():
        fact,context=r['prompt'].split(' Each ',1)
        context='Each '+context
        if fact not in facts:
            facts.append(fact)
        if context not in ctx:
            ctx.append(context)
        x=r['detail']
        rows.append([x['raw'],x['seen'],r['truth'],r['source'],r['source_row'],
                     facts.index(fact),ctx.index(context)])
    return dict(system=SYSTEM,rows=rows,facts=facts,context=ctx)


def html():
    return PAGE.replace('DATAHERE',json.dumps(data(),separators=(',',':')).replace('<',r'\u003c'))+'\n'


if __name__=='__main__':
    (ROOT/'replay.html').write_text(html())
