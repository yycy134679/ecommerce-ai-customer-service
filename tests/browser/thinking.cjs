// NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/thinking.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

test('等待、并行工具、确认恢复和失败时的思考状态', async (t) => {
  const root = path.resolve(__dirname, '../../app/web');
  const streams = [];
  const server = http.createServer(async (req, res) => {
    if (req.method === 'POST' && ['/chat/stream', '/api/actions/resume'].includes(req.url)) {
      for await (const _ of req) { /* 读取请求后再交给测试控制回复 */ }
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.flushHeaders();
      streams.push(res);
      return;
    }
    const file = req.url === '/' ? 'index.html' : req.url.slice(1);
    if (!['index.html', 'theme.css', 'theme.js', 'styles.css', 'app.js', 'favicon.svg'].includes(file)) {
      res.writeHead(404); res.end(); return;
    }
    res.setHeader('Content-Type', { html: 'text/html', css: 'text/css', js: 'text/javascript', svg: 'image/svg+xml' }[file.split('.').pop()]);
    res.end(await fs.readFile(path.join(root, file)));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    for (const stream of streams) stream.end();
    return new Promise(resolve => server.close(resolve));
  });
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, reducedMotion: 'reduce' });
  const emit = (res, event, data) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  const waitStream = async (count) => {
    await assertEventually(() => streams.length >= count);
    return streams[count - 1];
  };
  const send = async (message) => {
    await page.locator('#message').fill(message);
    await page.locator('#send').click();
  };
  const thinking = () => page.locator('.message--assistant').last().locator('.typing');
  await page.goto(`http://127.0.0.1:${server.address().port}`);
  await send('查订单');
  const first = await waitStream(1);
  assert.equal(await thinking().isVisible(), true);
  assert.equal(await thinking().innerText(), '思考中');
  assert.equal(await thinking().getAttribute('role'), 'status');
  await page.screenshot({ path: '.tmp/browser-screenshots/customer-service-thinking-desktop.png', animations: 'disabled' });
  emit(first, 'session', { session_id: 'thinking' });
  emit(first, 'tool_start', { id: 'a', label: '查订单', name: 'query_order' });
  emit(first, 'tool_start', { id: 'b', label: '查物流', name: 'query_logistics' });
  await page.getByText('正在处理查物流请求…').waitFor();
  assert.equal(await thinking().isVisible(), false);
  emit(first, 'tool_end', { id: 'a', ok: true });
  await page.locator('.tool-badge').getByText('查订单', { exact: true }).waitFor();
  assert.equal(await thinking().isVisible(), false);
  emit(first, 'tool_end', { id: 'b', ok: true });
  await thinking().waitFor({ state: 'visible' });
  emit(first, 'token', { content: '查询完成。' });
  await thinking().waitFor({ state: 'hidden' });
  emit(first, 'done', {}); first.end();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);

  await page.setViewportSize({ width: 390, height: 844 });
  await send('我要退款');
  const second = await waitStream(2);
  assert.equal(await thinking().isVisible(), true);
  await page.screenshot({ path: '.tmp/browser-screenshots/customer-service-thinking-mobile.png', animations: 'disabled' });
  emit(second, 'session', { session_id: 'thinking' });
  emit(second, 'interrupt', { kind: 'select_order', orders: [{ order_id: '1', status: '待发货', product_name: '商品', sku: '标准', amount: 10 }] });
  second.end();
  await page.locator('.order-card').waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(await thinking().isVisible(), false);
  await page.locator('.order-card').click();
  const third = await waitStream(3);
  assert.equal(await thinking().isVisible(), true);
  emit(third, 'interrupt', { kind: 'confirm_ticket', confirmation_id: 'c', preview: { ticket_type: '咨询', description: '测试' } });
  third.end();
  await page.getByRole('button', { name: '确认提交' }).waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(await thinking().isVisible(), false);
  await page.getByRole('button', { name: '确认提交' }).click();
  const fourth = await waitStream(4);
  assert.equal(await thinking().isVisible(), true);
  emit(fourth, 'error', { message: '服务不可用' }); fourth.end();
  await page.getByText('服务不可用').waitFor();
  assert.equal(await thinking().isVisible(), false);
  await page.waitForFunction(() => !document.querySelector('#send').disabled);

  await send('再次查询');
  const fifth = await waitStream(5);
  assert.equal(await thinking().isVisible(), true);
  fifth.end();
  await page.getByText('连接提前结束，请再发一次或重试。').waitFor();
  assert.equal(await thinking().isVisible(), false);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
});

async function assertEventually(predicate) {
  for (let i = 0; i < 100; i++) {
    if (predicate()) return;
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  throw new Error('未收到聊天请求');
}
