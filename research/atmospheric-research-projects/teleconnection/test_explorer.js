// Offline rendering-logic smoke test, using only Node's built-in modules.
'use strict';
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm'), assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname,'explorer.html'),'utf8');
class Element {
  constructor(){this.children=[];this.handlers={};this.attrs={};this.textContent='';this.value=''}
  append(e){this.children.push(e)}
  addEventListener(k,f){this.handlers[k]=f}
  replaceChildren(){this.children=[]}
  setAttribute(k,v){this.attrs[k]=v}
}
const nodes={};
for (const id of ['site','metric','base','yr','records','metrics','graphic','detail','tab']) nodes[id]=new Element();
nodes.records.textContent=html.match(/<script type="application\/json" id="records">([\s\S]*?)<\/script>/)[1];
nodes.site.value='nanjing';nodes.metric.value='hot_days';nodes.base.value='5';
const document={getElementById:id=>nodes[id],createElement:()=>new Element(),createElementNS:()=>new Element()};
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],{document});
assert.equal(nodes.metrics.children[3].textContent,'改善 +0.48 天');
assert.match(nodes.detail.textContent,/22 天/);
assert.match(nodes.detail.textContent,/15\.51 天/);
assert.equal(nodes.tab.children.length,28);
assert.equal(nodes.yr.children.length,28);
const data=JSON.parse(nodes.records.textContent);
let n=0;
for(const [key,rows] of Object.entries(data)){
  const split=key.indexOf('_'); nodes.site.value=key.slice(0,split);nodes.metric.value=key.slice(split+1);
  for(const b of [4,5]){
    nodes.base.value=String(b);
    for(const y of [1980,1983,1998,2007]){
      nodes.yr.value=String(y); nodes.yr.handlers.change();
      const observed=rows.find(r=>r[0]===y);
      assert.ok(nodes.detail.textContent.includes(observed[b].toFixed(2)+' 天'));
      assert.ok(nodes.detail.textContent.includes(observed[b+2].toFixed(2)+' 天'));
      assert.equal(nodes.tab.children.length,28);
      assert.ok(nodes.graphic.children.filter(e=>e.attrs.points).length===3);
      n++;
    }
  }
}
process.stdout.write('Passed '+n+' station, threshold, baseline and year selections.\n');
