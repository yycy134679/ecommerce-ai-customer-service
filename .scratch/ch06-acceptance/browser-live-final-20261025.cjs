const { chromium } = require('playwright');
const fs = require('node:fs/promises');
const assert = require('node:assert/strict');
const dir = '.scratch/ch06-acceptance/browser';
(async () => {
 const browser = await chromium.launch({headless:true,channel:'chrome'});
 const page = await browser.newPage({viewport:{width:1280,height:1000},reducedMotion:'reduce'});
 const evidence={started_at:new Date().toISOString(),responses:[],errors:[]}; const jobs=[];
 page.on('pageerror',e=>evidence.errors.push(e.message));
 page.on('response',r=>{if(['/chat/stream','/api/actions/resume','/api/actions/create-refund'].some(p=>r.url().endsWith(p)))jobs.push((async()=>{evidence.responses.push({path:new URL(r.url()).pathname,status:r.status(),body:await r.text()});})());});
 try {
  await page.goto('http://127.0.0.1:8000');
  await page.locator('#message').fill('我要退款'); await page.locator('#send').click();
  await page.locator('.order-card').first().waitFor({timeout:45000});
  assert.equal(await page.locator('.order-card').count(),5);
  await page.waitForFunction(()=>!document.querySelector('#send').disabled);
  await page.screenshot({path:dir+'/live-final-desktop-orders.png',fullPage:true});
  const card=page.locator('.order-card').filter({hasText:'待发货'}).first();
  evidence.order_id=await card.getAttribute('data-order-id');
  await card.focus(); await page.keyboard.press('Enter');
  await page.waitForFunction(()=>!document.querySelector('#send').disabled,{},{timeout:180000});
  evidence.answer=await page.locator('.message--assistant').innerText();
  await page.screenshot({path:dir+'/live-final-policy-answer.png',fullPage:true});
  assert.equal(await page.locator('.message--assistant').count(),1);
  assert.equal(await page.locator('.order-card:disabled').count(),5);
  assert.ok(await page.locator('.citation').count()>0,'退款回答须有政策引用');
  await page.getByRole('button',{name:'申请退款',exact:true}).click({timeout:3000});
  assert.equal(await page.locator('#refund-order').inputValue(),evidence.order_id);
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.screenshot({path:dir+'/live-final-mobile-refund-form.png',fullPage:false});
  await page.locator('#refund-reason').selectOption({label:'不想要了（七天无理由）'});
  await page.locator('#ticket-description').fill('第六章真实模型端到端验收');
  await page.getByRole('button',{name:'提交退款申请'}).click();
  await page.getByRole('dialog').waitFor({state:'hidden'});
  evidence.ticket_message=await page.locator('.message-action-status--ticket').innerText();
  assert.match(evidence.ticket_message,/TK\d+/);
  await page.setViewportSize({width:1280,height:1000});
  await page.screenshot({path:dir+'/live-final-refund-success.png',fullPage:true});
  assert.deepEqual(evidence.errors,[]);evidence.passed=true;
 } catch (e) {evidence.failure=e.stack;process.exitCode=1;await page.screenshot({path:dir+'/live-final-failure.png',fullPage:true});}
 finally {await Promise.allSettled(jobs);await fs.writeFile('.scratch/ch06-acceptance/browser-live-final-20261025.json',JSON.stringify(evidence,null,2)); console.log(JSON.stringify(evidence,null,2));await browser.close();}
})();
