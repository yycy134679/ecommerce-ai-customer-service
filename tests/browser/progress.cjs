// NODE_PATH=data/browser-tools/node_modules node --test tests/browser/progress.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

test('聊天步骤随真实事件更新，并显示失败', async (t) => {
  let stream;
  let streamReceived;
  const streamReady = new Promise(resolve => { streamReceived = resolve; });
  const root = path.resolve(__dirname, '../../app/web');
  const server = http.createServer(async (req, res) => {
    if (req.url === '/chat/stream') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      stream = res;
      streamReceived();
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
  t.after(() => new Promise(resolve => server.close(resolve)));
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce' });
  await page.goto(`http://127.0.0.1:${server.address().port}`);
  await page.locator('#message').fill('退款多久到账？');
  await page.locator('#send').click();
  await streamReady;
  const emit = (event, data) => stream.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  emit('session', { session_id: 'fixture' });
  emit('progress_start', { id: 'knowledge', label: '查找相关知识' });
  await page.getByText('正在查找相关知识…').waitFor();
  emit('progress_end', { id: 'knowledge', ok: true });
  emit('progress_start', { id: 'agent-1', label: '分析并决定下一步' });
  emit('progress_end', { id: 'agent-1', ok: true });
  emit('tool_start', { id: 'order', name: 'query_order', label: '查订单', args: {} });
  emit('tool_end', { id: 'order', ok: false, status: '超时' });
  emit('token', { content: '暂时无法查询订单。' });
  emit('done', {});
  stream.end();
  await page.getByText('查订单 · 执行超时').waitFor();
  await page.getByText('暂时无法查询订单。').waitFor();
  assert.deepEqual(await page.locator('.tool-badge').allTextContents(), [
    '已完成查找相关知识', '已完成分析并决定下一步', '查订单 · 执行超时',
  ]);
  await page.screenshot({ path: '.tmp/browser-screenshots/customer-service-progress.png' });
});
