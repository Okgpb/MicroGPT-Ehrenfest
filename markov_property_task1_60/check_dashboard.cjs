// Offline rendering logic smoke test. No browser or external packages needed.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname,'dashboard.html'),'utf8');
const elements=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{setAttribute(){}}]));
const presets=[...html.matchAll(/data-case="([^"]+)"/g)].map(m=>({dataset:{case:m[1]}}));
const document={getElementById(id){assert.ok(elements[id],id);return elements[id]},querySelectorAll(){return presets}};
const context=vm.createContext({document,assert});
const code=html.split('<script>')[1].split('</script>')[0];
vm.runInContext(code,context);
assert.equal(presets.length,4);
for(const b of presets) b.onclick();
vm.runInContext(`
let total=0;
for (const n of [50,100]) {
 assert.equal(db[n].length,30);
 for(const r of db[n]){
  for (const x of [1,n/2,n-1]){
   example([n,r.L,r.start,r.seed,x].join(','));
   assert.ok(el('stats').innerHTML.includes(fmt(r.D[x-1])));
   assert.ok(el('stats').innerHTML.includes(fmt(r.E[x-1])));
   assert.equal(el('tokens').innerHTML.split('<tr ').length-1,n+1);
   assert.equal(el('curves').innerHTML.split('<polyline').length-1,30);
   assert.equal(el('bars').innerHTML.split('<rect').length-1,3*(n+1));
   assert.equal(el('summary').innerHTML.split('data-arm=').length-1,5);
   assert.ok(!el('bars').innerHTML.includes('NaN'));
   total++;
  }
 }
}
assert.equal(total,180);
el('mode').onclick();
assert.equal(el('curves').innerHTML.split('<polyline').length-1,2);
`,context);
console.log("PASS. All 60 models at three states, four case buttons, full token tables and curve isolation.");
