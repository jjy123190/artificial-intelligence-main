/** Two-minute comprehensive real browser demonstration. No subtitles, narration or mock results. */
import fs from 'node:fs/promises';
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
const work=path.join(root,'源码/.local/demo-complete120-20261129');
const ffmpeg='D:/miniconda/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe';
const base='http://127.0.0.1:8765';
await fs.mkdir(path.join(work,'captures'),{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
const context=await browser.newContext({viewport:{width:1920,height:1080},deviceScaleFactor:1});
const page=await context.newPage();page.setDefaultTimeout(12000);
const errors=[],runs=[],responseJobs=[],timeline=[],coverage=[],exports=[];
page.on('pageerror',e=>errors.push(e.message));
let recorder,recordTask,recording=false,frames=0,started=0,encoderLog='',recordingFailure=null;
const fps=15;let targetFrames=Number.MAX_SAFE_INTEGER,timelineOffset=0;const waitCuts=[];let classificationPresented=false;
function elapsed(){return (performance.now()-started)/1000;}
function delay(ms){return new Promise(resolve=>setTimeout(resolve,ms));}
async function until(sec){while(elapsed()<sec){if(recordingFailure)throw recordingFailure;await delay(Math.min(200,Math.max(1,(sec-elapsed())*1000)));}}
async function frameWrite(frame){if(!recorder.stdin.write(frame))await once(recorder.stdin,'drain');frames++;}
async function captureFrames(){
  while(recording&&frames<targetFrames){
    const frame=await page.screenshot({type:'jpeg',quality:88});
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
  await locator.waitFor({state:'visible'});let b=await locator.boundingBox();if(!b||b.y<85||b.y+b.height>1065){await show(locator,180);b=await locator.boundingBox();}
  assert.ok(b,'Click target missing');await page.mouse.move(b.x+b.width/2,b.y+b.height/2,{steps:12});await delay(140);await page.mouse.click(b.x+b.width/2,b.y+b.height/2);await delay(180);
}
async function nav(label){assert.ok(classificationPresented,'Do not leave classification before displaying its real result');await scrollTo(180);await click(page.locator('.rp-nav').getByRole('link',{name:label,exact:true}));}
async function step(sec,label,action){await until(sec+timelineOffset);const t=elapsed();await action();timeline.push({label,seconds:t,output_seconds:t-timelineOffset,end:elapsed(),output_end:elapsed()-timelineOffset,route:new URL(page.url()).hash});await page.screenshot({path:path.join(work,'captures',String(timeline.length).padStart(2,'0')+'.png')});console.log(label+' @ '+elapsed().toFixed(1)+'s');}


async function verifyVisibleRows(selector,expected,label){
  const rows=await page.locator(selector).evaluateAll(ns=>ns.map(n=>{const b=n.getBoundingClientRect();return {text:n.textContent,top:b.top,bottom:b.bottom,left:b.left,right:b.right};}));
  assert.equal(rows.length,expected,label+' count');
  assert.ok(rows.every(r=>r.top>=75&&r.bottom<=1080&&r.left>=0&&r.right<=1920),label+' must all be in view: '+JSON.stringify(rows));
  coverage.push({label,seconds:elapsed()-timelineOffset,rows});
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

page.on('response',res=>{
  if(res.url().endsWith('/api/labs/lab04/product/run')&&res.request().method()==='POST'){
    responseJobs.push((async()=>{assert.equal(res.status(),200,await res.text());const r=await res.json();assert.equal(r.compute,'live');assert.equal(r.total,75);assert.equal(r.seed,20261124);assert.equal(r.shots,5);assert.equal(r.correct,r.queries.filter(q=>q.correct).length);runs.push(r);await fs.writeFile(path.join(work,r.method+'-live.json'),JSON.stringify(r));await fs.writeFile(path.join(work,'run-'+String(runs.length).padStart(2,'0')+'-'+r.method+'.json'),JSON.stringify(r));console.log('Actual inference complete: '+r.method+' '+r.correct+'/75 @ '+elapsed().toFixed(1)+'s');})());
  }
});
try{
  const snapRes=await page.request.get(base+'/api/labs/lab04/product/snapshot');assert.equal(snapRes.status(),200);const snap=await snapRes.json();assert.equal(snap.available,true);assert.equal(snap.metrics['5'].correct,37189);
  await fs.writeFile(path.join(work,'snapshot.json'),JSON.stringify(snap,null,2));
  await page.goto(base+'/#/labs/lab04');await page.locator('.rp-setup:visible').waitFor();assert.match(await page.locator('.rp-empty').innerText(),/尚未运行/);assert.equal(await page.locator('.rp-query').count(),0);
  // A small visible mouse pointer, confined to this recording context. No page copy or scores are changed.
  await page.evaluate(()=>{
    const ptr=document.createElement('div');ptr.id='demo-recording-pointer';ptr.style.cssText='position:fixed;left:1520px;top:72px;width:18px;height:24px;z-index:2147483647;pointer-events:none;filter:drop-shadow(0 1px 2px #0008)';
    ptr.innerHTML='<svg viewBox="0 0 20 26" width="18" height="24"><path d="M2 1 L2 22 L7.5 16.8 L11.5 25 L15 23.3 L11 15 L19 15 Z" fill="#172e40" stroke="white" stroke-width="1.4"/></svg>';
    document.body.append(ptr);document.addEventListener('pointermove',e=>{ptr.style.left=e.clientX+'px';ptr.style.top=e.clientY+'px';});
  });
  const raw=path.join(work,'recording-raw.mp4');
  recorder=spawn(ffmpeg,['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-vcodec','mjpeg','-i','pipe:0','-an','-sn','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-r','30','-movflags','+faststart',raw],{windowsHide:true,stdio:['pipe','ignore','pipe']});
  const exit=new Promise((resolve,reject)=>{recorder.once('error',reject);recorder.once('close',code=>code===0?resolve():reject(Error(encoderLog||'Encoder failed '+code)));});
  recorder.stderr.on('data',d=>encoderLog+=d.toString());recorder.stdin.on('error',e=>recordingFailure=e);
  started=performance.now();recording=true;recordTask=captureFrames().catch(e=>{recordingFailure=e;});
  await step(0,'设置任务：图像分类尚未运行',async()=>{await page.mouse.move(1640,330,{steps:10});assert.equal(await page.getByRole('textbox',{name:'任务编号',exact:true}).inputValue(),'20261124');});
  await step(2,'展开方案并全选十二项',async()=>{await click(page.locator('.rp-comparison-picker summary'));await click(page.getByRole('button',{name:'全选',exact:true}));await show(page.locator('.rp-comparison-picker'),95);assert.equal(await page.locator('.rp-comparison-picker input:checked').count(),12);});
  await step(6,'检查全部十二项及运行按钮',async()=>{await verifyVisibleRows('.rp-comparison-picker label',12,'12项全选清单');assert.match(await page.locator('.rp-compare-button').innerText(),/已选12个方案/);});
  await step(8,'开始十二项同任务推理并等待',async()=>{await click(page.locator('.rp-comparison-picker summary'));await click(page.getByRole('button',{name:'同任务对比已选12个方案',exact:true}));assert.equal(await page.locator('.rp-results').getAttribute('aria-busy'),'true');await show(page.locator('.rp-empty'),140);});
  await trimWaiting(13,12,'十二项CPU推理等待');
  targetFrames=120*fps+waitCuts.reduce((n,c)=>n+c.end_frame-c.start_frame,0);
  await step(14,'分类完成：本次准确率、正确数及耗时',async()=>{assert.equal(runs.length,12);await page.getByText('12个方案已在同一组图片上完成分类。',{exact:true}).waitFor();await show(page.getByRole('heading',{name:'识别完成',exact:true}).locator('..').locator('..'),95);assert.ok((await page.locator('.rp-metrics').innerText()).includes('85.33%'));classificationPresented=true;await recordSeen('真实分类结果',page.locator('.rp-metrics'));});
  await step(18,'类别召回率与混淆矩阵',async()=>{await show(page.locator('.rv-episode'),95);assert.equal(await page.locator('.rv-matrix tbody td button').count(),25);await recordSeen('混淆矩阵',page.locator('.rv-episode'));});
  await step(21,'支持样本与查询图片',async()=>{await show(page.locator('.rp-samples').first(),95);assert.equal(await page.locator('.rp-support-grid img').count(),25);await until(23+timelineOffset);await show(page.locator('.rp-samples').nth(1),95);assert.equal(await page.locator('.rp-query:visible').count(),15);});
  await step(25,'筛选误判并查看类别分数',async()=>{await click(page.getByRole('checkbox',{name:/只看误判/}));await show(page.locator('.rp-samples').nth(1),95);await click(page.getByRole('button',{name:'类别分数',exact:true}).first());assert.equal(await page.locator('.rp-query:visible').count(),11);await recordSeen('误判图片与分类分数',page.locator('.rp-query').first());});
  await step(29,'全部十二项实际准确率排名',async()=>{await show(page.locator('.rp-comparison'),85);await verifyVisibleRows('.rp-comparison .rv-live-row',12,'12项实际成绩全部可见');});
  await step(35,'模型对比：共同正确、分歧和误判',async()=>{await nav('模型对比');await click(page.getByRole('button',{name:'本次任务',exact:true}));await show(page.locator('.rp-task-comparison .rv-paired-live'),100);await expand(page.locator('.rp-task-comparison .rv-disagreement'));await recordSeen('共同正确与预测分歧',page.locator('.rp-task-comparison .rv-paired-live'));});
  await step(39,'十二项五类别召回率矩阵',async()=>{await show(page.locator('.td-class-table'),95);await verifyVisibleRows('.td-class-table tbody tr',12,'12项类别矩阵全部可见');assert.equal(await page.locator('.td-heat').count(),60);});
  await step(43,'逐图对照：十二项对同一图像的预测',async()=>{await show(page.locator('.td-section'),95);await click(page.getByRole('button',{name:'逐图对照',exact:true}));await page.getByRole('combobox',{name:'识别情况',exact:true}).selectOption('mixed');await show(page.locator('.td-image-layout'),95);await click(page.locator('.td-image').nth(1));assert.equal(await page.locator('.td-image-detail li').count(),12);await until(46+timelineOffset);await scrollLast(page.locator('.td-image-detail'),1030);await recordSeen('逐图12项预测详情',page.locator('.td-image-detail'));});
  await step(48,'十二项准确率与推理耗时',async()=>{await show(page.locator('.td-section'),95);await click(page.getByRole('button',{name:'准确率与耗时',exact:true}));await show(page.locator('.td-section'),95);assert.equal(await page.locator('.td-tradeoff-svg circle').count(),12);await recordSeen('12点准确率耗时',page.locator('.td-section'));});
  await step(52,'完整本次数值表与结果导出',async()=>{await expand(page.locator('.rp-task-data'));await show(page.locator('.rp-task-table'),95);assert.equal(await page.locator('.rp-task-table tbody tr').count(),12);await recordSeen('本次完整数值表',page.locator('.rp-task-table'));await until(54+timelineOffset);const data=await exportFile(page.locator('.rp-task-comparison').getByRole('button',{name:'导出对比',exact:true}),'12项本次结果导出');assert.equal(data.runs.length,12);});
  await step(56,'模型说明：学习范式、特征漂移和训练目标',async()=>{await nav('模型说明');await show(page.locator('.method-guide'),95);await page.locator('.mg-details:not([open]) summary').evaluateAll(nodes=>nodes.forEach(n=>n.click()));await recordSeen('范式与特征漂移',page.locator('.method-guide'));});
  await step(61,'交叉熵与对齐、均值方差校准、原型更新',async()=>{await show(page.locator('.mg-details').nth(1),95);assert.equal(await page.locator('.mg-details[open]').count(),6);await recordSeen('训练目标与校准原理',page.locator('.mg-details').nth(1));await recordSeen('均值方差原型更新',page.locator('.mg-details').nth(2));});
  await step(66,'MAML适应、方法局限和Windows部署',async()=>{await show(page.locator('.mg-details').nth(3),95);for(const i of [3,4,5])await recordSeen(['MAML训练适应','优劣与后续方向','Windows终端部署'][i-3],page.locator('.mg-details').nth(i));});
  await step(70,'十二项分类方案与各自原理',async()=>{await showInfoHeading('分类方案与原理');await verifyVisibleRows('.rp-model-descriptions article',12,'12项模型原理全部可见');});
  await step(73,'局部匹配流程、模型输入和使用方式',async()=>{await showInfoHeading('局部匹配模型如何识别图像');await recordSeen('识别流程与模型输入',page.getByRole('heading',{name:'局部匹配模型如何识别图像',exact:true}).locator('..'));await recordSeen('模型与输入',page.getByRole('heading',{name:'模型与输入',exact:true}).locator('..'));await recordSeen('使用方式',page.getByRole('heading',{name:'使用方式',exact:true}).locator('..'));});
  await step(76,'固定评测：三方法1-shot与5-shot',async()=>{await nav('模型对比');await click(page.getByRole('button',{name:'固定任务评测',exact:true}));await show(page.locator('.rv-course-comparison'),95);assert.equal(await page.locator('.rv-study-row').count(),6);await recordSeen('课程三方法两种shot',page.locator('.rv-course-comparison'));});
  await step(80,'全部十二项5-shot均值与置信区间',async()=>{const chart=page.getByRole('region',{name:'准确率可视化',exact:true});await chart.locator('select').selectOption('全部方案');await show(chart,85);coverage.push({label:'12项固定5-shot',seconds:elapsed()-timelineOffset,models:snap.models.map(m=>({id:m.id,accuracy:m.metrics['5'].accuracy}))});});
  await step(84,'全部十二项1-shot均值与置信区间',async()=>{await click(page.getByRole('group',{name:'评测示例数量',exact:true}).getByRole('button',{name:'1-shot',exact:true}));coverage.push({label:'12项固定1-shot',seconds:elapsed()-timelineOffset,models:snap.models.map(m=>({id:m.id,accuracy:m.metrics['1'].accuracy}))});});
  await step(87,'任务得分分布、分位数及区间交互',async()=>{await page.locator('.bd-controls select').nth(1).selectOption('5');await show(page.locator('.bd-controls'),95);await click(page.locator('.bd-bin').nth(8));await recordSeen('固定600任务分布',page.locator('.bd-section'));assert.match(await page.locator('.bd-summary').innerText(),/82.64%/);});
  await step(91,'五项校准消融与配对置信区间',async()=>{await show(page.locator('.rv-ablation'),95);assert.equal(await page.locator('.rv-group-tabs').getByRole('button',{name:'校准消融',exact:true}).getAttribute('aria-pressed'),'true');await recordSeen('五项校准消融',page.locator('.rv-ablation'));});
  await step(96,'双视图与局部匹配扩展对照',async()=>{await click(page.locator('.rv-group-tabs').getByRole('button',{name:'多视图与匹配',exact:true}));await show(page.locator('.rv-ablation'),95);await recordSeen('多视图与匹配',page.locator('.rv-ablation'));});
  await step(99,'组合模型的逐项增益',async()=>{await click(page.locator('.rv-group-tabs').getByRole('button',{name:'逐项增益',exact:true}));await show(page.locator('.rv-ablation'),95);await recordSeen('逐项增益',page.locator('.rv-ablation'));});
  await step(102,'MAML任务适应消融',async()=>{await click(page.locator('.rv-group-tabs').getByRole('button',{name:'元学习对照',exact:true}));await show(page.locator('.rv-ablation'),95);await recordSeen('元学习对照',page.locator('.rv-ablation'));});
  await step(105,'模块开关矩阵及所有校准配置',async()=>{await expand(page.locator('.rv-module-details'));await show(page.locator('.rv-module-details'),95);assert.equal(await page.locator('.rv-module-table tbody tr').count(),9);await recordSeen('模块开关矩阵',page.locator('.rv-module-details'));});
  await step(109,'双视图与局部匹配四种组合',async()=>{await show(page.getByRole('region',{name:'双视图和局部匹配组合',exact:true}),95);assert.equal(await page.locator('.rv-factorial tbody td strong').count(),4);await recordSeen('2×2四种组合',page.locator('.rv-factorial'));});
  await step(112,'全部方案的完整固定评测数值表',async()=>{await expand(page.locator('.rp-benchmark > .rv-data-table'));await show(page.locator('.rp-benchmark .rp-model-table'),90);assert.equal(await page.locator('.rp-benchmark .rp-model-table tbody tr').count(),12);await recordSeen('全部方案固定数值表',page.locator('.rp-benchmark .rp-model-table'));await until(114+timelineOffset);await scrollLast(page.locator('.rp-benchmark .rp-model-table'),1025);});
  await step(116,'评估条件、结果解释和实验边界',async()=>{await showInfoHeading('评估条件');await recordSeen('评估条件',page.getByRole('heading',{name:'评估条件',exact:true}).locator('..'));await recordSeen('如何理解结果',page.getByRole('heading',{name:'如何理解结果',exact:true}).locator('..'));await page.mouse.move(1720,985,{steps:12});});
  await until(120+timelineOffset);await recordTask;recording=false;if(recordingFailure)throw recordingFailure;assert.equal(frames,targetFrames);recorder.stdin.end();await exit;
  await Promise.all(responseJobs);assert.equal(runs.length,12);assert.deepEqual(errors,[]);
  for(const r of runs){assert.deepEqual(r.support.map(q=>q.id),runs[0].support.map(q=>q.id));assert.deepEqual(r.queries.map(q=>q.id),runs[0].queries.map(q=>q.id));}
  assert.ok(timeline.find(t=>t.label.startsWith('分类完成')).output_end < timeline.find(t=>t.label.startsWith('模型对比：')).output_seconds);
  assert.deepEqual(runs.map(r=>r.method),snap.models.map(m=>m.id));
  const evidence={classification_result_before_navigation:true,all_12_selected_and_run:true,comparison_count:12,coverage,exports,date:new Date().toISOString(),duration_seconds:120,raw_duration_seconds:targetFrames/fps,wait_cuts:waitCuts,capture_fps:fps,encoded_fps:30,frames:targetFrames,viewport:{width:1920,height:1080},audio:false,subtitles:false,kind:'complete two-minute lab4 demonstration; all12 actual inference; classification before navigation; all methodology and result sections; only waiting trimmed',timeline,runs:runs.map(r=>({method:r.method,seed:r.seed,shots:r.shots,correct:r.correct,total:r.total,accuracy:r.accuracy,latency_ms:r.latency_ms,compute:r.compute,revision:r.revision})),errors};
  await fs.writeFile(path.join(work,'recording-evidence.json'),JSON.stringify(evidence,null,2));console.log(JSON.stringify({finished:true,seconds:120,raw_seconds:targetFrames/fps,frames,raw,runs:evidence.runs}));
}catch(e){await fs.writeFile(path.join(work,'recording-error.json'),JSON.stringify({message:e.message,stack:e.stack,elapsed:started?elapsed():0,timeline,errors,waitCuts,runs:runs.map(r=>({method:r.method,seed:r.seed,shots:r.shots,correct:r.correct,total:r.total,accuracy:r.accuracy,latency_ms:r.latency_ms,compute:r.compute,revision:r.revision}))},null,2));throw e;}
finally{recording=false;if(recordTask)await recordTask.catch(()=>{});if(recorder&&!recorder.stdin.destroyed)recorder.stdin.end();await context.close();await browser.close();}
