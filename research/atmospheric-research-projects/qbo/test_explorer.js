// Optional offline check that all six ranges render labels, colors and values.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname,'explorer.html'),'utf8');
const ids={};for(const x of ['range','c','t','m','head','data'])ids[x]={value:'',innerHTML:'',textContent:''};
const ctx={fillRect(){},fillText(){},beginPath(){},moveTo(){},lineTo(){},stroke(){}};
ids.c.getContext=()=>ctx;ids.range.value='0,600';ids.t.value='480';
const doc={getElementById:id=>ids[id]};
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],{document:doc});
let checks=0;
for(const win of ['0,600','0,120','120,240','240,360','360,480','444,588']){
  ids.range.value=win;ids.range.onchange();const [a,b]=win.split(',').map(Number);
  for (const i of [a,Math.floor((a+b)/2),b-1]){
    ids.t.value=i;ids.t.oninput();
    assert.equal(ids.m.textContent,(1976+Math.floor(i/12))+'-'+String(1+i%12).padStart(2,'0'));
    assert.equal((ids.data.innerHTML.match(/<td>/g)||[]).length,7);
    assert.ok(!ids.data.innerHTML.includes('NaN'));
    checks++;
  }
}
console.log('Verified '+checks+' displayed time slices across six selectable windows.');
