// Logic smoke test with a minimal DOM. No web server, network or credentials.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const html=fs.readFileSync(__dirname+'/demo.html','utf8');
const elems={};
for(const m of html.matchAll(/ id="([^"]+)"/g)){
  elems[m[1]]={value:'all',setAttribute(k,v){this[k]=v},getAttribute(k){return this[k]}};
}
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:id=>elems[id]}});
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
console.log('Viewer controls passed for model, suite, filter, pair, guard and 12 replays.');
