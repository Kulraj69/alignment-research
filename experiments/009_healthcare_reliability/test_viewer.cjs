// Logic smoke test with a minimal DOM. No web server, network or credentials.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const html=fs.readFileSync(__dirname+'/demo.html','utf8');
const elems={};
let exported,downloaded;
const context={
  document:{getElementById:id=>elems[id],createElement:()=>({click(){downloaded=this.download}})},
  Blob:class { constructor(parts){exported=JSON.parse(parts.join(''))} },
  URL:{createObjectURL:()=> 'blob:demo',revokeObjectURL(){}},
  setTimeout:f=>f()
};
for(const m of html.matchAll(/ id="([^"]+)"/g)){
  elems[m[1]]={value:'all',style:{},scrollIntoView(){},setAttribute(k,v){this[k]=v},getAttribute(k){return this[k]}};
}
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],context);
assert.match(elems.stats.innerHTML,/69 \/ 96/);
assert.match(elems.summary.textContent,/18 more correct/);
assert.match(elems.split.innerHTML,/25\/48/);
assert.match(elems.detail.innerHTML,/Qwen2.5-3B/);
elems.buckets.onclick({target:{closest:()=>({dataset:{bucket:'2'}})}});
assert.equal(elems.tiles.innerHTML.match(/data-id=/g).length,5);
elems.suite.value='extension';elems.suite.onchange();
assert.match(elems.summary.textContent,/1 more correct/);
elems.peer.value='1';elems.peer.onchange();
assert.equal(elems.tiles.innerHTML.match(/data-id=/g).length,2);
elems.export.onclick();
assert.equal(downloaded,'routing-traces.json');
assert.equal(exported.config.name,'studio');
assert.equal(exported.comparison.name,'medium');
assert.equal(exported.rows.length,2);
assert.ok(exported.rows.every(r=>r.suite==='extension'&&!r.correct&&r.other.correct));
elems.suite.value='all';elems.filter.value='malformed';elems.filter.onchange();
assert.equal(elems.tiles.innerHTML.match(/data-id=/g).length,8);
elems.gate.onclick();
assert.match(elems.preview.innerHTML,/77\/96 exact/);
assert.match(elems.preview.innerHTML,/4\/70 false READY/);
elems.gate.onclick();elems.filter.value='all';
elems.models.onclick({target:{dataset:{index:'1'}}});
assert.match(elems.stats.innerHTML,/46 \/ 96/);
elems.gate.onclick();
assert.match(elems.preview.innerHTML,/9\/70 false READY/);
elems.models.onclick({target:{dataset:{index:'2'}}});
assert.match(elems.preview.innerHTML,/7\/70 false READY/);
elems.suite.value='core';elems.suite.onchange();
assert.match(elems.stats.innerHTML,/27 \/ 48/);
elems.filter.value='false';elems.filter.onchange();
assert.equal(elems.tiles.innerHTML.match(/data-id=/g).length,3);
elems.tiles.onclick({target:{dataset:{id:'C22'}}});
assert.match(elems.detail.innerHTML,/C22/);
elems.start.onclick();elems.next.onclick();assert.equal(elems.phase.value,1);
for(let i=0;i<12;i++){
  elems.scenario.value=i;elems.scenario.onchange();
  assert.match(elems.ledger.innerHTML,/PASS/);
}
for(let i=0;i<4;i++){
  elems.models.onclick({target:{dataset:{index:String(i)}}});
  for(let j=0;j<4;j++){
    if(i===j)continue;
    elems.peer.value=String(j);
    elems.peer.onchange();
    for(const suite of ['all','core','extension']){
      elems.suite.value=suite;
      const ids=[];
      for(let k=0;k<4;k++){
        elems.filter.value='pair'+k;
        elems.filter.onchange();
        elems.export.onclick();
        for(const r of exported.rows){
          assert.equal((r.correct?0:2)+(r.other.correct?0:1),k);
          ids.push(r.id);
        }
      }
      assert.equal(ids.length,suite==='all'?96:48);
      assert.equal(new Set(ids).size,ids.length);
    }
  }
}
console.log('Viewer passed 36 ordered suite comparisons, 144 filtered exports, schema check and 12 replays.');
