// 运行：NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/conversation-sidebar.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const projectRoot = path.resolve(__dirname, '../..');
const webRoot = path.join(projectRoot, 'app/web');
const screenshots = {
  desktop: '.tmp/browser-screenshots/customer-service-ch07-conversations-desktop.png',
  mobile: '.tmp/browser-screenshots/customer-service-ch07-conversations-mobile.png',
};

function readBody(request) {
  return new Promise((resolve, reject) => {
    let body = '';
    request.setEncoding('utf8');
    request.on('data', chunk => { body += chunk; });
    request.on('end', () => resolve(body));
    request.on('error', reject);
  });
}

function delay(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function createFixture() {
  const state = {
    listRequests: 0,
    historyRequests: [],
    chatPayloads: [],
    failList: false,
    failHistoryId: '',
    conversations: [
      {
        id: 'conversation-old',
        created_at: '2026-10-24T08:30:00Z',
        preview: '退款订单 1001 到哪一步了？',
        has_summary: false,
      },
      {
        id: 'conversation-logistics',
        created_at: '2026-10-25T02:00:00Z',
        preview: '订单 1002 的物流到哪了？',
        has_summary: true,
      },
    ],
    histories: {
      'conversation-old': [
        { role: 'user', content: '退款订单 1001 到哪一步了？' },
        { role: 'assistant', content: '   ' },
        { role: 'assistant', content: '订单 1001 正在退款。' },
      ],
      'conversation-logistics': [
        { role: 'user', content: '订单 1002 的物流到哪了？' },
        { role: 'assistant', content: '包裹已在配送中。' },
      ],
    },
  };

  const server = http.createServer(async (request, response) => {
    const url = new URL(request.url, 'http://127.0.0.1');

    if (request.method === 'GET' && url.pathname === '/api/conversations') {
      state.listRequests++;
      if (state.failList) {
        response.writeHead(503, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({ detail: '暂时不可用' }));
        return;
      }
      response.writeHead(200, { 'Content-Type': 'application/json' });
      response.end(JSON.stringify(state.conversations));
      return;
    }

    const historyMatch = url.pathname.match(/^\/api\/conversations\/([^/]+)\/messages$/);
    if (request.method === 'GET' && historyMatch) {
      const id = decodeURIComponent(historyMatch[1]);
      state.historyRequests.push(id);
      if (state.failHistoryId === id) {
        response.writeHead(503, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({ detail: '暂时不可用' }));
        return;
      }
      await delay(id === 'conversation-old' ? 260 : 30);
      response.writeHead(200, { 'Content-Type': 'application/json' });
      response.end(JSON.stringify(state.histories[id] || []));
      return;
    }

    if (request.method === 'POST' && url.pathname === '/chat/stream') {
      const payload = JSON.parse(await readBody(request));
      state.chatPayloads.push(payload);
      response.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      });
      await delay(180);
      const sessionId = payload.session_id || 'conversation-new';
      response.write(`event: session\ndata: ${JSON.stringify({ session_id: sessionId })}\n\n`);
      response.write(`event: token\ndata: ${JSON.stringify({ content: '我会接着这单处理。' })}\n\n`);
      response.write('event: done\ndata: {}\n\n');
      response.end();
      return;
    }

    let file = url.pathname === '/' ? 'index.html' : url.pathname.slice(1);
    if (!file || file.includes('..')) {
      response.writeHead(404);
      response.end();
      return;
    }
    try {
      const body = await fs.readFile(path.join(webRoot, file));
      const extension = path.extname(file).slice(1);
      const types = {
        html: 'text/html; charset=utf-8',
        css: 'text/css; charset=utf-8',
        js: 'text/javascript; charset=utf-8',
        svg: 'image/svg+xml',
        woff2: 'font/woff2',
      };
      response.writeHead(200, { 'Content-Type': types[extension] || 'application/octet-stream' });
      response.end(body);
    } catch {
      response.writeHead(404);
      response.end();
    }
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  return {
    state,
    url: `http://127.0.0.1:${server.address().port}`,
    close: () => new Promise(resolve => server.close(resolve)),
  };
}

test('会话侧栏：回载旧会话并接着聊', async (t) => {
  const fixture = await createFixture();
  t.after(fixture.close);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
    reducedMotion: 'reduce',
  });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  try {
    await page.goto(fixture.url);
    const items = page.locator('.conversation-item');
    await items.first().waitFor();
    assert.equal(fixture.state.listRequests, 1);
    assert.equal(await items.count(), 2);
    assert.deepEqual(await page.locator('.conversation-preview').allTextContents(), [
      '订单 1002 的物流到哪了？',
      '退款订单 1001 到哪一步了？',
    ]);
    assert.deepEqual(await page.locator('.conversation-summary').allTextContents(), ['已摘要']);
    assert.deepEqual(await page.locator('.conversation-meta time').allTextContents(), ['10/25', '10/24']);

    const oldConversation = page.getByRole('button', { name: /退款订单 1001/ });
    await oldConversation.focus();
    await page.keyboard.press('Enter');
    await page.getByText('订单 1001 正在退款。', { exact: true }).waitFor();
    assert.deepEqual(fixture.state.historyRequests, ['conversation-old']);
    assert.equal(await oldConversation.getAttribute('aria-current'), 'page');
    assert.equal(await page.locator('#session-label').getAttribute('title'), 'conversation-old');
    assert.deepEqual(await page.locator('.message .bubble-text').allTextContents(), [
      '退款订单 1001 到哪一步了？',
      '订单 1001 正在退款。',
    ]);

    await page.locator('#message').fill('现在还需要我做什么？');
    await page.locator('#send').click();
    await page.waitForFunction(() => document.querySelector('#send').disabled);
    assert.equal(await page.locator('#new-chat').isDisabled(), true);
    assert.equal(await items.evaluateAll(nodes => nodes.every(node => node.disabled)), true);
    await page.locator('.messages .bubble-text', { hasText: '我会接着这单处理。' }).waitFor();
    await page.waitForFunction(() => !document.querySelector('#send').disabled);
    await page.waitForFunction(() => document.querySelectorAll('.conversation-item').length === 2);
    assert.deepEqual(fixture.state.chatPayloads, [
      { message: '现在还需要我做什么？', session_id: 'conversation-old' },
    ]);
    assert.equal(fixture.state.listRequests >= 2, true);
    assert.equal(await oldConversation.getAttribute('aria-current'), 'page');
    assert.deepEqual(errors, []);
  } finally {
    await page.screenshot({ path: screenshots.desktop, fullPage: true });
    await browser.close();
  }
});

test('会话侧栏：请求竞态、失败静默和新对话保留下历史', async (t) => {
  const fixture = await createFixture();
  t.after(fixture.close);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({
    viewport: { width: 1280, height: 900 },
    reducedMotion: 'reduce',
  });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  try {
    await page.goto(fixture.url);
    const items = page.locator('.conversation-item');
    await items.first().waitFor();
    const oldConversation = page.getByRole('button', { name: /退款订单 1001/ });
    const logisticsConversation = page.getByRole('button', { name: /订单 1002/ });

    await oldConversation.click();
    await page.waitForFunction(() => document.querySelector('#conversation-nav').getAttribute('aria-busy') === 'true');
    assert.equal(await page.locator('#send').isDisabled(), true);
    await page.locator('#message').fill('这条不应发到上一条会话');
    await page.keyboard.press('Enter');
    await page.waitForTimeout(50);
    assert.equal(fixture.state.chatPayloads.length, 0);
    await logisticsConversation.click();
    await page.getByText('包裹已在配送中。', { exact: true }).waitFor();
    await page.waitForTimeout(350);
    assert.equal(await logisticsConversation.getAttribute('aria-current'), 'page');
    assert.equal(await oldConversation.getAttribute('aria-current'), null);
    assert.equal(await page.locator('#session-label').getAttribute('title'), 'conversation-logistics');
    assert.deepEqual(await page.locator('.message .bubble-text').allTextContents(), [
      '订单 1002 的物流到哪了？',
      '包裹已在配送中。',
    ]);

    fixture.state.failHistoryId = 'conversation-old';
    await oldConversation.click();
    await page.waitForTimeout(120);
    assert.equal(await logisticsConversation.getAttribute('aria-current'), 'page');
    assert.equal(await page.locator('#session-label').getAttribute('title'), 'conversation-logistics');
    assert.equal(await page.getByText('暂时不可用', { exact: true }).count(), 0);

    fixture.state.failList = true;
    const listRequestsBeforeChat = fixture.state.listRequests;
    await page.locator('#message').fill('继续查物流');
    await page.locator('#send').click();
    await page.locator('.messages .bubble-text', { hasText: '我会接着这单处理。' }).waitFor();
    await page.waitForTimeout(100);
    assert.equal(fixture.state.listRequests > listRequestsBeforeChat, true);
    assert.equal(await items.count(), 2);
    assert.equal(await page.locator('.message-error').count(), 0);
    assert.equal(await page.getByRole('alert').count(), 0);

    await page.locator('#new-chat').click();
    assert.equal(await page.locator('.message').count(), 0);
    assert.equal(await page.locator('.conversation-item[aria-current="page"]').count(), 0);
    assert.equal(await items.count(), 2);
    assert.equal(await page.locator('#session-label').getAttribute('title'), '尚未开始');
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test('会话侧栏：可见时定时刷新摘要徽标并响应页面恢复', async (t) => {
  const fixture = await createFixture();
  t.after(fixture.close);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({
    viewport: { width: 1280, height: 900 },
    reducedMotion: 'reduce',
  });

  try {
    await page.clock.install();
    await page.goto(fixture.url);
    await page.locator('.conversation-item').first().waitFor();
    assert.equal(fixture.state.listRequests, 1);
    assert.equal(fixture.state.chatPayloads.length, 0);

    fixture.state.conversations[0].has_summary = true;
    await page.clock.fastForward(15000);
    await page.getByRole('button', { name: /退款订单 1001.*已摘要/ }).waitFor();
    assert.equal(fixture.state.listRequests, 2);
    assert.equal(fixture.state.chatPayloads.length, 0);

    await page.evaluate(() => {
      Object.defineProperty(document, 'hidden', {
        configurable: true,
        get: () => true,
      });
    });
    fixture.state.conversations[1].has_summary = false;
    await page.clock.fastForward(15000);
    assert.equal(fixture.state.listRequests, 2);

    await page.evaluate(() => {
      Object.defineProperty(document, 'hidden', {
        configurable: true,
        get: () => false,
      });
      document.dispatchEvent(new Event('visibilitychange'));
    });
    await page.waitForTimeout(50);
    assert.equal(fixture.state.listRequests, 3);

    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await page.waitForTimeout(50);
    assert.equal(fixture.state.listRequests, 4);
  } finally {
    await browser.close();
  }
});

test('会话侧栏：780px 以下收进菜单', async (t) => {
  const fixture = await createFixture();
  t.after(fixture.close);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({
    viewport: { width: 779, height: 844 },
    reducedMotion: 'reduce',
  });

  try {
    await page.goto(fixture.url);
    await page.locator('.conversation-item').first().waitFor({ state: 'attached' });
    assert.equal(await page.locator('.nav-rail').evaluate(node => getComputedStyle(node).visibility), 'hidden');
    assert.equal(await page.locator('.menu-toggle').isVisible(), true);

    await page.locator('.menu-toggle').click();
    assert.equal(await page.locator('.nav-rail').evaluate(node => getComputedStyle(node).visibility), 'visible');

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(100);
    const newChatBox = await page.locator('#new-chat').boundingBox();
    const itemBox = await page.locator('.conversation-item').first().boundingBox();
    assert.ok(newChatBox.height >= 44);
    assert.ok(itemBox.height >= 44);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
    await page.screenshot({ path: screenshots.mobile, fullPage: true });

    await page.setViewportSize({ width: 780, height: 844 });
    await page.waitForTimeout(50);
    assert.equal(await page.locator('.nav-rail').evaluate(node => getComputedStyle(node).visibility), 'visible');
    assert.equal(await page.locator('.menu-toggle').isVisible(), false);
  } finally {
    await browser.close();
  }
});
