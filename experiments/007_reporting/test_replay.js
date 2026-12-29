// Headless interaction and content checks with only Node's standard library.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const html=fs.readFileSync(__dirname+'/replay.html','utf8');
const nodes={};
class Element {
  constructor(tag){this.tag=tag;this.children=[];this.attrs={};this.value=''}
  add(option){if(!this.children.length)this.value=option.value;this.children.push(option)}
  replaceChildren(){this.children=[]}
  append(...items){this.children.push(...items)}
  setAttribute(key,value){this.attrs[key]=value}
  querySelector(selector){assert.equal(selector,'[aria-pressed=true]');return this.children.find(c=>c.attrs['aria-pressed']==='true')}
  focus(){this.focused=true}
}
for(const [,id] of html.matchAll(/ id="([^"]+)"/g))nodes[id]=new Element(id);
nodes.target.value='0';
const context={document:{getElementById:id=>nodes[id],createElement:tag=>new Element(tag)},
               Option:class{constructor(label,value){this.label=label;this.value=String(value)}}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0]+'\nthis.rows=archive',context);
const buttons=()=>nodes.grid.children.filter(n=>n.tag==='button');
assert.equal(nodes.model.children.length,3);
assert.equal(nodes.case.children.length,24);
assert.deepEqual(buttons().map(b=>b.children[0].textContent),['FAIL','PASS']);
let n=0;
for(const [k,rows] of Object.entries(context.rows)){
  nodes.model.value=k;nodes.model.onchange();
  for(const r of rows){
    nodes.case.value=String(r.id);nodes.case.onchange();
    for(const offset of [0,4]){
      nodes.target.value=String(offset);nodes.target.onchange();
      assert.equal(buttons().length,2);
      nodes.reveal.onclick();
      assert.equal(buttons().length,4);
      for(const [position,index] of [1,3,0,2].entries()){
        const [label,prompt]=r.cells[offset+index];
        const b=buttons()[position];
        assert.equal(b.children[0].textContent,label);
        assert.equal(b.className,label===r.truth?'good':'bad');
        b.onclick();
        assert(nodes.prompt.textContent.includes(prompt));
        assert(nodes.prompt.textContent.endsWith('\n'+label));
        n++;
      }
      nodes.reveal.onclick();
      assert.equal(buttons().length,2);
      assert(nodes.prompt.textContent.includes('5 points.'));
    }
  }
}
assert.equal(n,576);
console.log('Checked '+n+' replay selections with a minimal DOM stub.');
