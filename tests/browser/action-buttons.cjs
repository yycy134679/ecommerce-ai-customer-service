// 运行：NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/action-buttons.cjs
// 需要更新验收截图时追加 ACTION_SCREENSHOTS=1。
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const projectRoot = path.resolve(__dirname, '../..');
const webRoot = path.join(projectRoot, 'app/web');
const screenshots = path.join(projectRoot, '.tmp/browser-screenshots/actions');

function readBody(request) {
  return new Promise((resolve, reject) => {
    let body = '';
    request.setEncoding('utf8');
    request.on('data', chunk => { body += chunk; });
    request.on('end', () => resolve(body));
    request.on('error', reject);
  });
}

test('动作按钮：本地转人工、工单弹窗、提交恢复、移动端与回归', async (t) => {
  const chatRequests = [];
  const ticketRequests = [];
  let ticketFailures = 0;
  let ticketSequence = 0;

  const server = http.createServer(async (req, res) => {
    if (req.method === 'POST' && req.url === '/chat/stream') {
      chatRequests.push(JSON.parse(await readBody(req)));
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
      const events = [
        ['session', { session_id: 'actions-fixture-session' }],
        ['token', { content: `第${chatRequests.length}轮：先别着急，具体情况告诉我。` }],
        // 故意倒序发事件，页面仍须按“转人工演示、建工单”的固定顺序展示。
        ['actions', { items: [{ type: 'create_ticket' }, { type: 'transfer_human' }] }],
        ['done', {}],
      ];
      for (const [event, data] of events) {
        res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      }
      res.end();
      return;
    }

    if (req.method === 'POST' && req.url === '/api/actions/create-ticket') {
      const data = JSON.parse(await readBody(req));
      ticketRequests.push(data);
      await new Promise(resolve => setTimeout(resolve, 250));
      if (ticketFailures > 0) {
        ticketFailures--;
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ detail: '工单服务暂时不可用，请稍后重试。' }));
        return;
      }
      ticketSequence++;
      res.writeHead(201, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ticket_no: `TK20261024${String(ticketSequence).padStart(4, '0')}` }));
      return;
    }

    const file = req.url === '/' ? 'index.html' : req.url.slice(1);
    if (!['index.html', 'styles.css', 'app.js', 'favicon.svg'].includes(file)) {
      res.writeHead(404);
      res.end();
      return;
    }
    const type = { html: 'text/html', css: 'text/css', js: 'text/javascript', svg: 'image/svg+xml' }[file.split('.').pop()];
    res.writeHead(200, { 'Content-Type': type });
    res.end(await fs.readFile(path.join(webRoot, file)));
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  const captureScreenshots = process.env.ACTION_SCREENSHOTS === '1';
  if (captureScreenshots) await fs.mkdir(screenshots, { recursive: true });

  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, reducedMotion: 'reduce' });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  const assistant = page.locator('.message--assistant:not(.message--human)');
  const dialog = page.getByRole('dialog', { name: '创建售后工单' });
  const category = page.getByLabel(/反馈类别/);
  const description = page.getByLabel(/反馈描述/);
  const submit = dialog.getByRole('button', { name: '提交工单' });

  const send = async (text) => {
    const before = await assistant.count();
    await page.locator('#message').fill(text);
    await page.locator('#send').click();
    await page.waitForFunction((count) => {
      const replies = document.querySelectorAll('.message--assistant');
      return replies.length > count && !document.querySelector('#send').disabled;
    }, before);
  };

  const openDialog = async (button) => {
    await button.focus();
    await page.keyboard.press('Enter');
    await dialog.waitFor({ state: 'visible' });
    await page.waitForFunction(() => document.activeElement?.getAttribute('name') === 'ticket_type');
  };

  const assertFocusOn = async (locator) => {
    assert.ok(await locator.evaluate(node => document.activeElement === node));
  };

  const screenshot = async (name) => {
    if (!captureScreenshots) return;
    await page.screenshot({ path: path.join(screenshots, name) });
  };

  try {
    await page.goto(`http://127.0.0.1:${server.address().port}`);
    await send('我要投诉');
    const firstActions = page.locator('.message--assistant .message-actions').nth(0);
    await firstActions.waitFor({ state: 'visible' });

    const firstButtons = firstActions.getByRole('button');
    assert.deepEqual(await firstButtons.allTextContents(), ['转人工演示', '建工单']);
    assert.deepEqual(await firstButtons.evaluateAll(nodes => nodes.map(node => node.tagName)), ['BUTTON', 'BUTTON']);
    assert.equal(await category.inputValue(), '');
    await screenshot('actions-desktop.png');

    const transfer = firstActions.getByRole('button', { name: '转人工演示', exact: true });
    const create = firstActions.getByRole('button', { name: '建工单', exact: true });
    await transfer.focus();
    await page.keyboard.press('Tab');
    await assertFocusOn(create);
    await page.keyboard.press('Shift+Tab');
    await assertFocusOn(transfer);

    const chatCallsBeforeTransfer = chatRequests.length;
    const sessionBeforeTransfer = await page.locator('#session-label').getAttribute('title');
    await transfer.click();
    await page.getByText('已进入人工客服演示，未连接真实客服。', { exact: true }).waitFor();
    assert.equal(await page.locator('.message--human').count(), 1);
    assert.equal(await page.locator('.message--human .author').textContent(), '客服小猫 · 演示');
    assert.match(await page.locator('.message--human .bubble-text').textContent(), /当前是人工客服演示/);
    assert.equal(ticketRequests.length, 0);
    assert.equal(chatRequests.length, chatCallsBeforeTransfer);
    assert.equal(await page.locator('#session-label').getAttribute('title'), sessionBeforeTransfer);
    await transfer.click();
    await page.waitForTimeout(50);
    assert.equal(await page.locator('.message--human').count(), 1);
    assert.equal(await page.getByText('已进入人工客服演示，未连接真实客服。', { exact: true }).count(), 1);
    assert.equal(await create.isEnabled(), true);
    await screenshot('transfer-desktop.png');

    await openDialog(create);
    assert.equal(await category.inputValue(), '');
    assert.equal(await description.inputValue(), '');
    assert.equal(await category.evaluate(node => node.required), true);
    assert.equal(await description.evaluate(node => node.required), true);
    assert.match(await dialog.textContent(), /反馈类别\s*必填/);
    assert.match(await dialog.textContent(), /反馈描述\s*必填/);
    await screenshot('ticket-required-desktop.png');
    await submit.click();
    await page.getByRole('alert').waitFor({ state: 'visible' });
    assert.equal(await dialog.isVisible(), true);
    assert.equal(ticketRequests.length, 0);

    await dialog.getByRole('button', { name: '取消' }).click();
    await dialog.waitFor({ state: 'hidden' });
    await assertFocusOn(create);
    assert.equal(ticketRequests.length, 0);

    await openDialog(create);
    await page.mouse.click(8, 120);
    await dialog.waitFor({ state: 'hidden' });
    await assertFocusOn(create);
    assert.equal(ticketRequests.length, 0);

    await openDialog(create);
    await page.keyboard.press('Escape');
    await dialog.waitFor({ state: 'hidden' });
    await assertFocusOn(create);
    assert.equal(ticketRequests.length, 0);

    await openDialog(create);
    assert.equal(await category.inputValue(), '');
    assert.equal(await description.inputValue(), '');
    await category.selectOption({ label: '投诉' });
    await description.fill('订单一直未处理，希望人工跟进。');
    await submit.click();
    assert.equal(await dialog.locator('.ticket-submit').isDisabled(), true);
    await dialog.waitFor({ state: 'hidden' });
    await page.getByText('工单已创建 TK202610240001', { exact: true }).waitFor();
    assert.equal(ticketRequests.length, 1);
    assert.deepEqual(ticketRequests[0], {
      session_id: 'actions-fixture-session',
      ticket_type: '投诉',
      description: '订单一直未处理，希望人工跟进。',
    });
    assert.equal(await create.isDisabled(), true);
    assert.equal(await transfer.isEnabled(), true);

    await page.locator('#new-chat').click();
    assert.equal(await assistant.count(), 0);
    assert.equal(await page.locator('.message--human').count(), 0);
    await send('我要投诉');
    const failActions = page.locator('.message--assistant .message-actions').nth(0);
    const failCreate = failActions.getByRole('button', { name: '建工单', exact: true });
    ticketFailures = 1;
    await openDialog(failCreate);
    await category.selectOption({ label: '仅退款' });
    await description.fill('退款申请一直没有结果。');
    await submit.click();
    await page.getByRole('alert').waitFor({ state: 'visible' });
    assert.equal(await dialog.isVisible(), true);
    assert.equal(await category.inputValue(), '仅退款');
    assert.equal(await description.inputValue(), '退款申请一直没有结果。');
    assert.equal(await submit.isEnabled(), true);
    assert.match(await page.getByRole('alert').textContent(), /稍后重试/);
    assert.equal(ticketRequests.length, 2);

    await submit.click();
    await dialog.waitFor({ state: 'hidden' });
    await page.getByText('工单已创建 TK202610240002', { exact: true }).waitFor();
    assert.equal(ticketRequests.length, 3);
    assert.equal(await page.getByText('已进入人工客服演示，未连接真实客服。', { exact: true }).count(), 0);
    await screenshot('ticket-success-desktop.png');
    const failTransfer = failActions.getByRole('button', { name: '转人工演示', exact: true });
    assert.equal(await failTransfer.isEnabled(), true);
    await failTransfer.click();
    assert.equal(await page.locator('.message--human').count(), 1);
    assert.equal(ticketRequests.length, 3);

    await send('那接下来怎么办？');
    assert.equal(await assistant.count(), 2);
    assert.equal(ticketRequests.length, 3);

    await page.setViewportSize({ width: 390, height: 844 });
    await send('我要投诉');
    const mobileActions = page.locator('.message--assistant .message-actions').last();
    await mobileActions.scrollIntoViewIfNeeded();
    const mobileTransfer = mobileActions.getByRole('button', { name: '转人工演示', exact: true });
    const mobileCreate = mobileActions.getByRole('button', { name: '建工单', exact: true });
    const transferBox = await mobileTransfer.boundingBox();
    const createBox = await mobileCreate.boundingBox();
    assert.ok(createBox.y >= transferBox.y + transferBox.height);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    await screenshot('actions-mobile-390.png');

    await page.setViewportSize({ width: 320, height: 640 });
    await mobileActions.scrollIntoViewIfNeeded();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    await screenshot('actions-mobile-320.png');

    await openDialog(mobileCreate);
    const box = await dialog.boundingBox();
    assert.ok(box.x >= 10 && box.x + box.width <= 310);
    await screenshot('ticket-required-mobile.png');
    await page.locator('#new-chat').evaluate(node => node.click());
    await dialog.waitFor({ state: 'hidden' });
    assert.equal(await assistant.count(), 0);
    assert.equal(ticketRequests.length, 3);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
