// NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/refund-flow.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../..');
const cards = [
  { order_id: '1003', product_name: '轻量冲锋衣', sku: '雾灰 / L', status: '待发货', amount: 459 },
  { order_id: '1001', product_name: '棉感针织衫', sku: '燕麦色 / S', status: '已发货', amount: 239 },
  { order_id: '1002', product_name: '直筒牛仔裤', sku: '深蓝 / 30', status: '已签收', amount: 299 },
  { order_id: '1004', product_name: '羊毛围巾', sku: '驼色 / 均码', status: '已取消', amount: 129 },
  { order_id: '1008', product_name: '帆布托特包', sku: '米白 / 均码', status: '待发货', amount: 89 },
];
const readBody = async (req) => {
  let body = '';
  for await (const chunk of req) body += chunk;
  return JSON.parse(body);
};
const sendEvents = (res, events) => {
  res.writeHead(200, { 'Content-Type': 'text/event-stream' });
  for (const [event, data] of events) res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  res.end();
};

test('退款：选单续流、退款表单、失败重试、键盘与窄屏', async (t) => {
  const resumes = [];
  const refunds = [];
  let failRefund = true;
  let rejectResume = false;
  const server = http.createServer(async (req, res) => {
    if (req.method === 'POST' && req.url === '/chat/stream') {
      const data = await readBody(req);
      const events = [['session', { session_id: 'refund-browser' }]];
      if (data.message.includes('退款')) events.push(['interrupt', { kind: 'select_order', orders: cards }]);
      else events.push(['token', { content: '你好，可以继续查询订单和售后。' }], ['done', {}]);
      sendEvents(res, events);
      return;
    }
    if (req.method === 'POST' && req.url === '/api/actions/resume') {
      const data = await readBody(req);
      resumes.push(data);
      await new Promise(resolve => setTimeout(resolve, 100));
      if (rejectResume) {
        res.writeHead(409, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ detail: '当前会话没有等待选择的订单' }));
        return;
      }
      sendEvents(res, [
        ['session', { session_id: data.session_id }],
        ['tool_start', { id: 'order', name: 'query_order', label: '查订单', args: { order_id: data.order_id } }],
        ['tool_end', { id: 'order', name: 'query_order', ok: true, attempts: 1 }],
        ['sources', { sources: [{ id: 11, citation: 1, question: '如何退款？', answer: '未发货可申请退款。', section_path: '退款政策' }] }],
        ['token', { content: '这单尚未发货，可以申请退款。[1]' }],
        ['actions', { items: [{ type: 'create_ticket' }, { type: 'refund_form', order_id: data.order_id }, { type: 'transfer_human' }] }],
        ['done', {}],
      ]);
      return;
    }
    if (req.method === 'POST' && req.url === '/api/actions/create-refund') {
      refunds.push(await readBody(req));
      await new Promise(resolve => setTimeout(resolve, 100));
      res.writeHead(failRefund ? 503 : 200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(failRefund ? { detail: '暂时不可用，请重试' } : { ticket_no: 'TK20261025000001' }));
      failRefund = false;
      return;
    }
    const file = req.url === '/' ? 'index.html' : req.url.slice(1);
    if (!['index.html', 'styles.css', 'app.js', 'favicon.svg'].includes(file)) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Content-Type': { html: 'text/html', css: 'text/css', js: 'text/javascript', svg: 'image/svg+xml' }[file.split('.').pop()] });
    res.end(await fs.readFile(path.join(root, 'app/web', file)));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 1000 }, reducedMotion: 'reduce' });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const screenshots = path.join(root, '.tmp/browser-screenshots/browser');
  await fs.mkdir(screenshots, { recursive: true });
  await page.goto(`http://127.0.0.1:${server.address().port}`);
  const send = async (text) => {
    await page.locator('#message').fill(text);
    await page.locator('#send').click();
    await page.waitForFunction(() => !document.querySelector('#send').disabled);
  };
  const newChat = async () => { await page.locator('#new-chat').click(); };
  await send('我要退款');
  assert.equal(await page.locator('.order-card').count(), 5);
  assert.equal(await page.locator('.message-error').count(), 0);
  await page.screenshot({ path: path.join(screenshots, 'desktop-orders.png'), fullPage: true });
  const selected = page.locator('[data-order-id="1003"]');
  await selected.focus();
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(resumes.length, 1);
  assert.equal(resumes[0].order_id, '1003');
  assert.equal(await page.locator('.message--assistant').count(), 1);
  assert.equal(await selected.getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('.order-card:disabled').count(), 5);
  assert.deepEqual(await page.locator('[data-action]').allTextContents(), ['申请退款', '转人工演示', '建工单']);
  assert.match(await page.locator('.message--assistant').innerText(), /这单尚未发货/);
  const dialog = page.getByRole('dialog', { name: '申请退款', exact: true });
  await page.getByRole('button', { name: '申请退款', exact: true }).click();
  await dialog.waitFor();
  assert.equal(await page.locator('#refund-order').inputValue(), '1003');
  assert.equal(await page.locator('#refund-order').getAttribute('readonly'), '');
  const submit = dialog.getByRole('button', { name: '提交退款申请' });
  await submit.click();
  assert.match(await page.locator('#ticket-form-error').innerText(), /请选择退款原因/);
  assert.equal(refunds.length, 0);
  await page.locator('#refund-reason').selectOption({ label: '质量问题' });
  await page.locator('#ticket-description').fill('补充说明测试');
  await submit.click();
  await page.locator('#ticket-form-error').filter({ hasText: '暂时不可用' }).waitFor();
  assert.equal(await dialog.isVisible(), true);
  await submit.click();
  await dialog.waitFor({ state: 'hidden' });
  assert.deepEqual(refunds[1], { session_id: 'refund-browser', order_id: '1003', reason: '质量问题', description: '补充说明测试' });
  assert.match(await page.locator('.message-action-status--ticket').innerText(), /TK20261025000001/);
  await page.screenshot({ path: path.join(screenshots, 'desktop-refund-success.png'), fullPage: true });

  await newChat();
  await send('我要退款');
  await send('你好');
  assert.equal(await page.locator('.order-card:disabled').count(), 5);
  assert.equal(resumes.length, 1);

  await newChat();
  await page.setViewportSize({ width: 390, height: 844 });
  await send('我要退款');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await page.screenshot({ path: path.join(screenshots, 'mobile-orders.png'), fullPage: true });
  await page.locator('[data-order-id="1003"]').click();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  await page.getByRole('button', { name: '申请退款', exact: true }).click();
  await dialog.waitFor();
  await page.screenshot({ path: path.join(screenshots, 'mobile-refund-form.png'), fullPage: true });
  await page.keyboard.press('Escape');
  await dialog.waitFor({ state: 'hidden' });

  await newChat();
  rejectResume = true;
  await send('我要退款');
  await page.locator('[data-order-id="1003"]').click();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.match(await page.locator('.message-error').innerText(), /选单已结束/);
  assert.deepEqual(errors, []);
});

test('退款端到端：真实 SSE 接口、LangGraph 暂停恢复和工单落库', async (t) => {
  const { spawn } = require('node:child_process');
  const child = spawn('uv', ['run', 'python', '-m', 'tests.browser.refund_fixture'], { cwd: root });
  let logs = '';
  child.stderr.on('data', chunk => { logs += chunk; });
  t.after(async () => {
    child.kill('SIGTERM');
    if (child.exitCode === null) await new Promise(resolve => child.once('exit', resolve));
  });
  const base = await new Promise((resolve, reject) => {
    let output = '';
    child.stdout.on('data', chunk => {
      output += chunk;
      const match = output.match(/REFUND_URL=(http:\/\/127\.0\.0\.1:\d+)/);
      if (match) resolve(match[1]);
    });
    child.once('error', reject);
    child.once('exit', code => reject(new Error(`隔离应用退出 ${code}: ${logs}`)));
  });
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(base + '/health')).ok) break; } catch {}
    if (i === 99) throw new Error('隔离应用未就绪：' + logs);
    await new Promise(resolve => setTimeout(resolve, 30));
  }
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 960 }, reducedMotion: 'reduce' });
  await page.goto(base);
  await page.locator('#message').fill(
    '订单9995昨天收到，商品完好，不影响二次销售，普通商品，不是猫砂，也不是消耗品，页面没有标注不支持无理由退货，我要退款',
  );
  await page.locator('#send').click();
  await page.locator('.order-card').first().waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  const count = await page.locator('.order-card').count();
  assert.ok(count >= 4 && count <= 6);
  const card = page.locator('[data-order-id="9995"]');
  assert.match(await card.innerText(), /已签收/);
  const orderId = await card.getAttribute('data-order-id');
  await card.click();
  const apply = page.getByRole('button', { name: '申请退款', exact: true });
  await apply.waitFor();
  assert.equal(await page.locator('.message--assistant').count(), 1);
  assert.equal(await page.locator('.citation').count(), 1);
  await apply.click();
  assert.equal(await page.locator('#refund-order').inputValue(), orderId);
  await page.locator('#refund-reason').selectOption({ label: '不想要了（七天无理由）' });
  await page.getByRole('button', { name: '提交退款申请' }).click();
  await page.getByRole('dialog').waitFor({ state: 'hidden' });
  const rows = await (await page.request.get(base + '/__test__/tickets')).json();
  assert.equal(rows.length, 1);
  assert.equal(rows[0].order_id, orderId);
  assert.equal(rows[0].ticket_type, '退货退款');
  assert.match(rows[0].description, /不想要了（七天无理由）/);
  assert.match(await page.locator('.message-action-status--ticket').innerText(), new RegExp(rows[0].ticket_no));
  await fs.mkdir(path.join(root, '.tmp/browser-screenshots/browser'), { recursive: true });
  await page.screenshot({ path: path.join(root, '.tmp/browser-screenshots/browser/full-stack-refund-success.png'), fullPage: true });
});
