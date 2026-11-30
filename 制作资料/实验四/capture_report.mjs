import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../源码/web/package.json',import.meta.url));
const {chromium}=require('playwright');
const base='http://127.0.0.1:8765';
const output=new URL('../../源码/.local/report-regional-20261127/',import.meta.url);
await mkdir(output,{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
const context=await browser.newContext({viewport:{width:1440,height:1080},deviceScaleFactor:1.5});
const page=await context.newPage();const errors=[],runs=[];
page.on('pageerror',e=>errors.push(e.message));
page.on('response',async r=>{if(r.url().endsWith('/api/labs/lab04/run')&&r.ok())runs.push(await r.json());});
try{
 await page.goto(base+'/#/labs/lab04/inference');await page.locator('.lab4-setup').waitFor({timeout:45000});
 await page.getByRole('textbox',{name:'任务种子',exact:true}).fill('20261124');
 await page.getByRole('combobox',{name:'分类方案',exact:true}).selectOption('regional');
 await page.locator('.lab4-shot-cards button').nth(1).click();
 await page.getByRole('button',{name:'同任务对比三种方法',exact:true}).click();
 await page.locator('.lab4-run-tabs button').nth(2).waitFor({timeout:240000});
 await page.waitForFunction(()=>!document.querySelector('.lab4-run').disabled,null,{timeout:240000});
 assert.equal(runs.length,3);
 const local=runs.find(r=>r.calibration==='regional');assert.equal(local.correct,64);
 for(const r of runs){assert.deepEqual(r.support.map(q=>q.id),local.support.map(q=>q.id));assert.deepEqual(r.queries.map(q=>q.id),local.queries.map(q=>q.id));}
 await page.locator('.lab4-run-tabs button').filter({hasText:'ResNet12＋局部匹配'}).click();
 await page.locator('.lab4-result-summary').scrollIntoViewIfNeeded();
 await page.screenshot({path:fileURLToPath(new URL('live-website.png',output))});
 await page.locator('.lab4-run-tabs').screenshot({path:fileURLToPath(new URL('live-method-comparison.png',output))});
 await page.locator('.lab4-result-summary').screenshot({path:fileURLToPath(new URL('live-result.png',output))});
 assert.deepEqual(errors,[]);
 await writeFile(new URL('live-evidence.json',output),JSON.stringify({captured_at:new Date().toISOString(),kind:'real HTTP inference, not replay',shots:5,seed:20261124,runs,errors},null,2));
 console.log(JSON.stringify(runs.map(r=>({method:r.method,calibration:r.calibration,correct:r.correct,total:r.total,latency_ms:r.latency_ms}))));
}finally{await browser.close();}
