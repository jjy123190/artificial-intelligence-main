/** Two-minute comprehensive real browser demonstration. No subtitles, narration or mock results. */
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {performance} from 'node:perf_hooks';
import assert from 'node:assert/strict';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const require=createRequire(path.join(root,'源码/web/package.json'));
const {chromium}=require('playwright');
const work=path.join(process.env.LAB04_RELEASE_WORK || path.join(root,'源码/.local/lab04-dog-demo-20261130'),'demo');
const ffmpeg='D:/miniconda/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe';
const base='http://127.0.0.1:8765';
if(await fs.stat(path.join(work,'recording-evidence.json')).then(()=>true,e=>{if(e.code==='ENOENT')return false;throw e;}))
  throw Error('此目录已保存完整录制。请指定新的 LAB04_RELEASE_WORK，并先准备 demo-input。');
await fs.mkdir(path.join(work,'captures'),{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
const context=await browser.newContext({viewport:{width:1920,height:1080},deviceScaleFactor:1});
const page=await context.newPage();page.setDefaultTimeout(12000);
const cdp=await context.newCDPSession(page);
const imageBoxes={};
const errors=[],runs=[],responseJobs=[],timeline=[],coverage=[],exports=[];
page.on('pageerror',e=>errors.push(e.message));
let recorder,recordTask,recording=false,frames=0,started=0,encoderLog='',recordingFailure=null;
const fps=15;let targetFrames=Number.MAX_SAFE_INTEGER,timelineOffset=0;const waitCuts=[];let classificationPresented=false;
function elapsed(){return (performance.now()-started)/1000;}
function delay(ms){return new Promise(resolve=>setTimeout(resolve,ms));}
async function until(sec){while(elapsed()<sec){if(recordingFailure)throw recordingFailure;await delay(Math.min(200,Math.max(1,(sec-elapsed())*1000)));}}
async function frameWrite(frame){if(!recorder.stdin.write(frame))await once(recorder.stdin,'drain');frames++;}
async function screenshot(format,quality){
  // Playwright's page.screenshot() restores its original device metrics. Capture the actual zoomed compositor surface.
  const r=await cdp.send('Page.captureScreenshot',{format,...(quality?{quality}:{}),fromSurface:true,captureBeyondViewport:false});
  return Buffer.from(r.data,'base64');
}
async function captureFrames(){
  while(recording&&frames<targetFrames){
    const frame=await screenshot('jpeg',88);
    const due=Math.min(targetFrames,Math.max(frames+1,Math.floor(elapsed()*fps)+1));
    while(frames<due)await frameWrite(frame);
    const nextAt=frames*1000/fps-(performance.now()-started);
    if(nextAt>0)await delay(nextAt);
  }
}
async function scrollTo(y){
  await page.evaluate(async y=>{
    const from=window.scrollY,to=Math.max(0,Math.min(y,document.documentElement.scrollHeight-innerHeight)),start=performance.now(),dur=650;
    await new Promise(resolve=>{function tick(now){const t=Math.min(1,(now-start)/dur),ease=t*t*(3-2*t);window.scrollTo(0,from+(to-from)*ease);if(t<1)requestAnimationFrame(tick);else resolve();}requestAnimationFrame(tick);});
  },y);
}
async function show(locator,offset=100){const y=await locator.evaluate((el,off)=>el.getBoundingClientRect().top+window.scrollY-off,offset);await scrollTo(y);}
async function click(locator){
  await locator.waitFor({state:'visible'});let b=await locator.boundingBox();const bottom=await page.evaluate(()=>innerHeight-12);if(!b||b.y<85||b.y+b.height>bottom){await show(locator,180);b=await locator.boundingBox();}
  assert.ok(b,'Click target missing');
  // Zoomed classroom scenes use native keyboard activation; raw pointer coordinates differ between CDP sessions with a DPI override.
  if(await page.evaluate(()=>devicePixelRatio!==1)){
    await locator.focus();assert.ok(await locator.evaluate(el=>document.activeElement===el),'Target must have keyboard focus');
    await delay(140);await page.keyboard.press('Enter');await delay(180);return;
  }
  await page.mouse.move(b.x+b.width/2,b.y+b.height/2,{steps:12});await delay(140);await page.mouse.click(b.x+b.width/2,b.y+b.height/2);await delay(180);
}
async function nav(label){assert.ok(classificationPresented,'Do not leave classification before displaying its real result');await scrollTo(180);await click(page.locator('.rp-nav').getByRole('link',{name:label,exact:true}));}
async function step(sec,label,action){await until(sec+timelineOffset);const t=elapsed();await action();timeline.push({label,seconds:t,output_seconds:t-timelineOffset,end:elapsed(),output_end:elapsed()-timelineOffset,route:new URL(page.url()).hash});await fs.writeFile(path.join(work,'captures',String(timeline.length).padStart(2,'0')+'.png'),await screenshot('png'));console.log(label+' @ '+elapsed().toFixed(1)+'s');}


async function verifyVisibleRows(selector,expected,label){
  const rows=await page.locator(selector).evaluateAll(ns=>ns.map(n=>{const b=n.getBoundingClientRect();return {text:n.textContent,top:b.top,bottom:b.bottom,left:b.left,right:b.right};}));
  assert.equal(rows.length,expected,label+' count');
  assert.ok(rows.every(r=>r.top>=75&&r.bottom<=1080&&r.left>=0&&r.right<=1920),label+' must all be in view: '+JSON.stringify(rows));
  coverage.push({label,seconds:elapsed()-timelineOffset,rows});
}


async function rememberImage(key,locator){
  await locator.waitFor({state:'visible'});
  imageBoxes[key]=await locator.evaluate(async el=>{
    await el.decode(); const b=el.getBoundingClientRect();
    if(b.top<0 || b.left<0 || b.bottom>innerHeight || b.right>innerWidth)throw Error('Upload image not fully in view');
    if(devicePixelRatio!==1.5 || innerWidth!==1280)throw Error('Lost projection zoom');
    return {x:b.x,y:b.y,width:b.width,height:b.height,dpr:devicePixelRatio};
  });
}
async function recordSeen(label,locator){
  const text=await locator.innerText();
  coverage.push({label,seconds:elapsed()-timelineOffset,text});
}
async function expand(locator){if(!await locator.evaluate(el=>el.open))await click(locator.locator('summary'));}
async function exportFile(locator,label){
  const pending=page.waitForEvent('download');await click(locator);const download=await pending;
  const output=path.join(work,'exports',download.suggestedFilename());await fs.mkdir(path.dirname(output),{recursive:true});await download.saveAs(output);
  const value=JSON.parse(await fs.readFile(output,'utf8'));exports.push({label,file:output,keys:Object.keys(value)});return value;
}
async function showInfoHeading(title,offset=95){await show(page.getByRole('heading',{name:title,exact:true}).locator('..'),offset);}
async function scrollLast(locator,offset=1020){const y=await locator.evaluate((el,off)=>scrollY+el.getBoundingClientRect().bottom-off,offset);await scrollTo(y);}

async function trimWaiting(outputStart,expectedRuns,label){
  await until(outputStart+timelineOffset);
  const cutStart=Math.round((outputStart+timelineOffset)*fps);
  const deadline=performance.now()+300000;
  while(runs.length<expectedRuns){
    if(recordingFailure)throw recordingFailure;
    if(performance.now()>deadline)throw Error('Actual CPU inference timed out');
    assert.ok(new URL(page.url()).hash.includes('lab04')&&!/method|evaluation/.test(new URL(page.url()).hash),'Keep classification visible while waiting');
    await delay(150);
  }
  await Promise.all(responseJobs);
  await page.getByRole('heading',{name:'识别完成',exact:true}).waitFor({timeout:10000});
  await page.waitForFunction(()=>document.querySelector('.rp-results')?.getAttribute('aria-busy')==='false',null,{timeout:10000});
  const cutEnd=Math.max(cutStart,Math.floor(elapsed()*fps)-6);
  const cut={label,start_frame:cutStart,end_frame:cutEnd,fps,kept_tail_seconds:.4,output_start_seconds:outputStart};
  waitCuts.push(cut);timelineOffset+=(cutEnd-cutStart)/fps;
  console.log('Trim '+label+': '+((cutEnd-cutStart)/fps).toFixed(2)+'s; actual results now ready.');
}


const uploadRuns=[];
page.on('response',res=>{
  if(/\/product\/(run|upload)$/.test(res.url())&&res.request().method()==='POST'){
    responseJobs.push((async()=>{assert.equal(res.status(),200,await res.text());const r=await res.json();assert.equal(r.compute,'live');const rows=r.source==='upload'?uploadRuns:runs;rows.push(r);await fs.writeFile(path.join(work,(r.source==='upload'?'upload-':'builtin-')+r.method+'.json'),JSON.stringify(r));console.log(r.method+' complete '+r.correct+'/'+r.total);})());
  }
});
try {
 const snap=await (await page.request.get(base+'/api/labs/lab04/product/catalog')).json();assert.equal(snap.models.length,13);
 const inputDir=path.join(work,'../demo-input');const fixture=JSON.parse(await fs.readFile(path.join(inputDir,'inputs.json'),'utf8'));for(const file of [...fixture.support,...fixture.queries])file.path=path.join(inputDir,file.path);
 const meta=JSON.parse(await fs.readFile(path.join(root,'制作资料/实验四/demo-assets/query-source.json'),'utf8'));
 assert.equal(fixture.queries.length,1);assert.equal(path.basename(fixture.queries[0].path),meta.file);
 const sourceFile=await fs.readFile(fixture.queries[0].path);assert.equal(createHash('sha256').update(sourceFile).digest('hex'),meta.sha256);
 await page.goto(base+'/#/labs/lab04');await page.locator('.rp-setup:visible').waitFor();assert.match(await page.locator('.rp-setup + .rp-results .rp-empty').innerText(),/尚未运行/);
 await page.locator('.input-preview img').nth(4).waitFor();
 // Independently identify the source frame after the same browser resize used by the real upload route.
 const framePixels=await page.evaluate(async b64=>{
   const bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));const im=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
   try{const canvas=document.createElement('canvas');canvas.width=canvas.height=84;const ctx=canvas.getContext('2d',{alpha:false});ctx.drawImage(im,0,0,84,84);
     const rgba=ctx.getImageData(0,0,84,84).data,rgb=new Uint8Array(84*84*3);
     for(let i=0;i<84*84;i++)rgb.set(rgba.subarray(i*4,i*4+3),i*3);
     return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',rgb)),b=>b.toString(16).padStart(2,'0')).join('');}finally{im.close()}
 },sourceFile.toString('base64'));
 await page.evaluate(()=>{const ptr=document.createElement('div');ptr.style.cssText='position:fixed;left:1500px;top:80px;width:18px;height:24px;z-index:2147483647;pointer-events:none;filter:drop-shadow(0 1px 2px #0008)';ptr.innerHTML='<svg viewBox="0 0 20 26" width="18" height="24"><path d="M2 1 L2 22 L7.5 16.8 L11.5 25 L15 23.3 L11 15 L19 15 Z" fill="#172e40" stroke="white" stroke-width="1.4"/></svg>';document.body.append(ptr);document.addEventListener('pointermove',e=>{ptr.style.left=e.clientX+'px';ptr.style.top=e.clientY+'px';});});
 const raw=path.join(work,'recording-raw.mp4');
 recorder=spawn(ffmpeg,['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-vcodec','mjpeg','-i','pipe:0','-an','-sn','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-r','30','-movflags','+faststart',raw],{windowsHide:true,stdio:['pipe','ignore','pipe']});
 const exit=new Promise((resolve,reject)=>{recorder.once('error',reject);recorder.once('close',code=>code===0?resolve():reject(Error(encoderLog)));});recorder.stderr.on('data',d=>encoderLog+=d.toString());recorder.stdin.on('error',e=>recordingFailure=e);
 started=performance.now();recording=true;recordTask=captureFrames().catch(e=>recordingFailure=e);
 await step(0,'实时分类初始状态',async()=>{await show(page.locator('.input-preview'),380);await recordSeen('无预测的输入预览',page.locator('.input-preview'));await page.mouse.move(1650,350,{steps:10});});
 await step(2,'全选13个方案',async()=>{await click(page.locator('.rp-setup .rp-comparison-picker summary'));await click(page.locator('.rp-setup').getByRole('button',{name:'全选',exact:true}));await show(page.locator('.rp-setup .rp-comparison-picker'),90);assert.equal(await page.locator('.rp-setup .rp-comparison-picker input:checked').count(),13);});
 await step(6,'查看全部方案和参照',async()=>{await scrollLast(page.locator('.rp-setup .rp-comparison-picker'),1030);await recordSeen('13个方案全选',page.locator('.rp-setup .rp-comparison-picker'));});
 await step(8,'启动真实CPU推理',async()=>{await click(page.locator('.rp-setup .rp-comparison-picker summary'));await click(page.getByRole('button',{name:'同任务对比已选13个方案',exact:true}));await show(page.locator('.rp-results .rp-empty'),140);});
 await trimWaiting(13,13,'13项CPU计算等待');
 await step(14,'先显示分类结果',async()=>{await show(page.getByRole('heading',{name:'识别完成',exact:true}).locator('..').locator('..'),95);classificationPresented=true;await recordSeen('分类结果',page.locator('.rp-metrics'));});
 await step(18,'类别召回率和混淆矩阵',async()=>{await show(page.locator('.rv-episode'),95);await recordSeen('混淆矩阵',page.locator('.rv-episode'));});
 await step(21,'查看五类参考图片',async()=>{await show(page.locator('.rp-support-grid'),110);assert.equal(await page.locator('.rp-support-grid img').count(),25);});
 await step(24,'逐张查看误判',async()=>{await show(page.locator('.rp-samples').nth(1),95);await page.getByRole('checkbox',{name:/只看误判/}).check();});
 await step(27,'类别分数',async()=>{await click(page.getByRole('button',{name:'类别分数',exact:true}).first());await recordSeen('误判与类别分数',page.locator('.rp-samples').nth(1));});
 await step(31,'全部13项实时模型对比',async()=>{await nav('模型对比');await show(page.locator('.rv-live'),95);});
 await step(36,'方案之间的预测差异',async()=>{await show(page.locator('.rv-paired-live'),95);});
 await step(40,'13项类别热力图',async()=>{await show(page.locator('.td-section'),95);});
 await step(44,'图像级方案对比',async()=>{await click(page.getByRole('button',{name:'逐图对照',exact:true}));await show(page.locator('.td-image-layout'),110);});
 await step(48,'准确率与耗时散点图',async()=>{await click(page.getByRole('button',{name:'准确率与耗时',exact:true}));await show(page.locator('.td-tradeoff-chart'),110);});
 await step(50,'五类原型与特征差异',async()=>{await expand(page.locator('.trace-details:visible'));await show(page.locator('.calibration-panel:visible'),110);await recordSeen('校准实测',page.locator('.calibration-panel:visible'));});
 await step(54,'实时校准和组合消融',async()=>{await show(page.locator('.live-ablations'),95);await recordSeen('11项实时消融',page.locator('.live-ablations'));});
 await step(57,'消融配置与MAML对照',async()=>{await scrollLast(page.locator('.live-ablations table').first(),900);await expand(page.locator('.rv-module-details'));await show(page.locator('.rv-module-details'),100);});
 await step(60,'完整数值表',async()=>{await expand(page.locator('.rp-task-data'));await show(page.locator('.rp-task-table'),95);await recordSeen('13项数值表',page.locator('.rp-task-table'));assert.equal(await page.locator('.rp-task-table tbody tr').count(),13);});
 await step(64,'导出全部13项的对比结果',async()=>{const data=await exportFile(page.locator('.rp-task-comparison').getByRole('button',{name:'导出对比',exact:true}),'13项对比导出');assert.equal(data.runs.length,13);});
 await step(67,'模型原理与损失',async()=>{await nav('模型说明');await page.locator('.mg-details').evaluateAll(ns=>ns.forEach(n=>n.open=true));await show(page.getByRole('heading',{name:'从少量标注到新类别识别',exact:true}),90);});
 await step(72,'特征校准与MAML',async()=>{await show(page.getByText('均值、方差与原型如何校准',{exact:true}).locator('..'),95);});
 await step(77,'部署与研究边界',async()=>{await show(page.getByText('方法优劣、局限与后续方向',{exact:true}).locator('..'),95);});
 await step(82,'打开上传图片入口',async()=>{await nav('图像分类');await click(page.getByRole('button',{name:'上传图片实时推理',exact:true}));await show(page.locator('.upload-input'),95);});
 await step(85,'设置5类并上传参考图片',async()=>{for(let i=0;i<5;i++){await page.locator('#upload-class-'+i).fill(fixture.classes[i].name);await page.getByLabel('类别'+(i+1)+'参考图片',{exact:true}).setInputFiles(fixture.support.find(s=>s.target===i).path);await delay(160);}await show(page.locator('.upload-classes'),180);});
 await step(92,'上传单张待分类图片',async()=>{
   // Same 1920x1080 recording, larger native browser text and thumbnail for projection. No DOM content is replaced.
   await cdp.send('Emulation.setDeviceMetricsOverride',{width:1280,height:720,deviceScaleFactor:1.5,mobile:false});
   await page.getByLabel('待分类图片',{exact:true}).setInputFiles(fixture.queries[0].path);
   await show(page.locator('.upload-query-head'),90);await rememberImage('preview',page.locator('.upload-queries').getByRole('img',{name:meta.file,exact:true}));
   await recordSeen('可选标签与均衡设置',page.locator('.upload-input'));
 });
 await step(97,'运行上传图片实时推理',async()=>{await Promise.all([page.waitForRequest(r=>r.url().endsWith('/product/upload')&&r.method()==='POST',{timeout:7000}),click(page.getByRole('button',{name:'开始上传图片分类',exact:true}))]);});
 await step(101,'展示单张图片真实预测',async()=>{await page.getByRole('heading',{name:'上传图片分类结果',exact:true}).waitFor({timeout:15000});await show(page.locator('.upload-results'),95);const up=uploadRuns[0],q=up.queries[0];assert.equal(up.accuracy,null);assert.equal(q.target_id,null);assert.equal(q.name,meta.file);assert.equal(q.id,framePixels);
   const card=page.locator('.upload-predictions article');assert.equal(await card.locator('h3').innerText(),up.classes.find(c=>c.id===q.predicted_id).name);
   await rememberImage('prediction',card.getByRole('img',{name:meta.file,exact:true}));await recordSeen('无标签图片不计算准确率',page.locator('.upload-results'));});
 await step(106,'展开上传图片类别分数',async()=>{await expand(page.locator('.upload-predictions details').first());await show(page.locator('.upload-results'),95);await rememberImage('scores',page.locator('.upload-predictions').getByRole('img',{name:meta.file,exact:true}));});
 await step(111,'本次耗时和导出结果',async()=>{await exportFile(page.locator('.upload-results').getByRole('button',{name:'导出结果',exact:true}),'上传预测导出');await show(page.locator('.upload-results'),100);});
 await step(116,'保留操作完成后的结果画面',async()=>{await page.mouse.move(1150,610,{steps:12});});
 targetFrames=120*fps+waitCuts.reduce((n,c)=>n+c.end_frame-c.start_frame,0);await until(120+timelineOffset);await recordTask;recording=false;if(recordingFailure)throw recordingFailure;recorder.stdin.end();await exit;await Promise.all(responseJobs);
 assert.equal(frames,targetFrames);assert.equal(new Set(runs.map(r=>r.method)).size,13);assert.equal(runs.length,13);assert.equal(uploadRuns.length,1);assert.deepEqual(errors,[]);
 const upload_example={source:meta,input_pixels_sha256:framePixels,query_name:uploadRuns[0].queries[0].name,predicted:uploadRuns[0].classes.find(c=>c.id===uploadRuns[0].queries[0].predicted_id).name,image_boxes:imageBoxes};
 const evidence={upload_example,duration_seconds:120,frames:frames,capture_fps:fps,raw_duration_seconds:targetFrames/fps,wait_cuts:waitCuts,classification_result_before_navigation:true,all_13_selected_and_run:true,upload_single_real_inference:true,coverage,exports,timeline,runs:runs.map(r=>({method:r.method,correct:r.correct,total:r.total,latency_ms:r.latency_ms})),upload:uploadRuns.map(r=>({method:r.method,total:r.total,accuracy:r.accuracy})),audio:false,subtitles:false,errors};
 await fs.writeFile(path.join(work,'recording-evidence.json'),JSON.stringify(evidence,null,2));await fs.rm(path.join(work,'recording-error.json'),{force:true});console.log('COMPLETE '+raw);
}catch(e){await fs.writeFile(path.join(work,'recording-error.json'),JSON.stringify({message:e.message,stack:e.stack,timeline,errors},null,2));throw e;}
finally{recording=false;if(recordTask)await recordTask.catch(()=>{});if(recorder&&!recorder.stdin.destroyed)recorder.stdin.end();await context.close();await browser.close();}
