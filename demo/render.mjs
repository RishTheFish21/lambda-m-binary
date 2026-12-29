// Capture frames of index.html with headless Chrome: node render.mjs OUTDIR [frame,frame,...]
import {spawn} from 'node:child_process';import {writeFileSync,mkdirSync,mkdtempSync,rmSync} from 'node:fs';import {tmpdir} from 'node:os';import {join} from 'node:path';
const out=process.argv[2];mkdirSync(out,{recursive:true});const profile=mkdtempSync(join(tmpdir(),'lmb-'));
const chrome=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless=new','--remote-debugging-port=0','--user-data-dir='+profile,'--no-first-run','--hide-scrollbars','--allow-file-access-from-files','about:blank'],{stdio:['ignore','ignore','pipe']});
const base=await new Promise(r=>{let s='';chrome.stderr.on('data',d=>{s+=d;const m=s.match(/ws:\/\/([^/]+)\//);if(m)r('http://'+m[1])})});
async function tab(){const t=await(await fetch(base+'/json/new?about:blank',{method:'PUT'})).json(),ws=new WebSocket(t.webSocketDebuggerUrl),wait=new Map;let id=0;await new Promise(r=>ws.onopen=r);
 ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){wait.get(m.id)(m);wait.delete(m.id)}};
 const call=(method,params={})=>new Promise((r,j)=>{wait.set(++id,m=>m.error?j(Error(m.error.message)):r(m.result));ws.send(JSON.stringify({id,method,params}))});
 await call('Emulation.setDeviceMetricsOverride',{width:1080,height:1080,deviceScaleFactor:1,mobile:false});
 await call('Page.navigate',{url:new URL('index.html#still',import.meta.url).href});
 for(;;){const r=await call('Runtime.evaluate',{expression:'window.TOTAL_&&document.fonts.ready.then(()=>TOTAL_)',awaitPromise:true});if(r.result.value){call.total=r.result.value;break}await new Promise(r=>setTimeout(r,50))}
 return call}
const tabs=await Promise.all([1,2,3,4,5].map(tab)),list=process.argv[3]?process.argv[3].split(',').map(Number):[...Array(tabs[0].total).keys()];let next=0;
await Promise.all(tabs.map(async call=>{while(next<list.length){const n=list[next++];await call('Runtime.evaluate',{expression:`render(${n})`});
 const s=await call('Page.captureScreenshot',{format:'png'});writeFileSync(join(out,String(n).padStart(5,'0')+'.png'),Buffer.from(s.data,'base64'))}}));
chrome.kill();await new Promise(r=>chrome.on('exit',r));rmSync(profile,{recursive:true,force:true,maxRetries:5});console.log(list.length+' frames');process.exit(0);
