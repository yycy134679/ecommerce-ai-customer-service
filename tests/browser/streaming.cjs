// 运行：NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/streaming.cjs
// 本文件用人工 SSE 事件验证前端按帧合并、暂停恢复和终止规则，不作为真实模型流式生成的证据。
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../../app/web');

async function readBody(request) {
  let body = '';
  for await (const chunk of request) body += chunk;
  return body ? JSON.parse(body) : {};
}

async function startServer(state) {
  const server = http.createServer(async (req, res) => {
    if (req.method === 'POST' && req.url === '/chat/stream') {
      state.messages.push(await readBody(req));
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
      res.flushHeaders();
      state.streams.push(res);
      return;
    }
    if (req.method === 'POST' && req.url === '/api/actions/resume') {
      state.resumes.push(await readBody(req));
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
      res.flushHeaders();
      state.streams.push(res);
      return;
    }
    const file = req.url === '/' ? 'index.html' : req.url.slice(1);
    if (!['index.html', 'theme.css', 'theme.js', 'styles.css', 'app.js', 'favicon.svg'].includes(file)) {
      res.writeHead(404);
      res.end();
      return;
    }
    res.setHeader('Content-Type', {
      html: 'text/html',
      css: 'text/css',
      js: 'text/javascript',
      svg: 'image/svg+xml',
    }[file.split('.').pop()]);
    res.end(await fs.readFile(path.join(root, file)));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  return {
    url: `http://127.0.0.1:${server.address().port}`,
    close: () => new Promise(resolve => {
      // 断言失败时浏览器可能仍保持 SSE 连接；先断开连接再关闭，清理不会永久等待。
      server.closeAllConnections();
      server.close(resolve);
    }),
  };
}

const emit = (stream, event, data) =>
  stream.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);

// 一个响应块内连续多个事件，模拟同一批网络数据到达。
const emitBlock = (stream, events) =>
  stream.write(events.map(([event, data]) =>
    `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`).join(''));

const waitStream = async (state, count) => {
  for (let i = 0; i < 200; i++) {
    if (state.streams.length >= count) return state.streams[count - 1];
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  throw new Error(`未等到第 ${count} 个聊天流`);
};

// 记录当前 assistant 消息正文容器的 DOM 更新次数与实际文本。
// 每次正文重绘都会替换容器子节点，按调用次数记录，不依赖网络分片数量。
const observeBody = (page) => page.evaluate(() => {
  const nodes = document.querySelectorAll('.message--assistant .bubble-text.markdown');
  const target = nodes[nodes.length - 1];
  const state = { count: 0, texts: [], times: [] };
  window.__streamUpdates = state;
  const replaceChildren = target.replaceChildren.bind(target);
  target.replaceChildren = (...children) => {
    const result = replaceChildren(...children);
    state.count += 1;
    state.texts.push(target.textContent);
    state.times.push(performance.now());
    return result;
  };
});

const bodyUpdates = (page) => page.evaluate(() => ({
  count: window.__streamUpdates.count,
  texts: [...window.__streamUpdates.texts],
  times: [...window.__streamUpdates.times],
}));

// 等待实际动画帧结束，确保没有迟到的帧再写入。
const settleFrames = (page, frames = 2) => page.evaluate((count) => new Promise(resolve => {
  let left = count;
  const step = () => {
    left -= 1;
    if (left <= 0) resolve();
    else requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}), frames);

const bubbleText = (page) =>
  page.locator('.message--assistant .bubble-text').last().evaluate(node => node.textContent);

test('流式正文按帧合并，完成前禁用输入，完成后显示引用与动作', async (t) => {
  const state = { streams: [], messages: [], resumes: [] };
  const fixture = await startServer(state);
  t.after(fixture.close);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  await page.goto(fixture.url);
  await page.locator('#message').fill('测试流式合并');
  await page.locator('#send').click();
  const first = await waitStream(state, 1);
  await observeBody(page);
  // 模型生成未结束前，输入框保持禁用，反馈尚未出现。
  assert.equal(await page.locator('#send').isDisabled(), true);
  assert.equal(await page.locator('.answer-feedback').count(), 0);

  emit(first, 'session', { session_id: 'stream-fixture' });
  const batch = ['按帧', '合并', '收到', '的', '正文'];
  emitBlock(first, batch.map(content => ['token', { content }]));
  await page.waitForFunction(() =>
    document.querySelector('.message--assistant .bubble-text').textContent === '按帧合并收到的正文');
  await settleFrames(page);
  let updates = await bodyUpdates(page);
  // 同一响应块内的多个 token 只触发一次正文 DOM 更新。
  assert.equal(updates.count, 1, JSON.stringify({ tokens: batch.length, updates }));
  assert.equal(updates.texts[0], '按帧合并收到的正文');
  assert.equal(await page.locator('.answer-feedback').count(), 0);
  assert.equal(await page.locator('.message-actions').count(), 0);

  // 跨帧到达时按实际帧逐次更新，记录观测到的次数，不按分片数量推断。
  const mergedCount = updates.count;
  emit(first, 'token', { content: '，' });
  await page.waitForFunction(() =>
    document.querySelector('.message--assistant .bubble-text').textContent === '按帧合并收到的正文，');
  await settleFrames(page);
  updates = await bodyUpdates(page);
  assert.equal(updates.count, mergedCount + 1, JSON.stringify(updates));
  assert.equal(updates.texts.at(-1), '按帧合并收到的正文，');

  const separatorCount = updates.count;
  emit(first, 'token', { content: '继续追加。' });
  await page.waitForFunction(() =>
    document.querySelector('.message--assistant .bubble-text').textContent === '按帧合并收到的正文，继续追加。');
  await settleFrames(page);
  updates = await bodyUpdates(page);
  assert.equal(updates.count, separatorCount + 1, JSON.stringify(updates));

  emit(first, 'done', { turn_id: 'turn-merge' });
  first.end();
  await page.locator('.answer-feedback').waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);

  // 第二轮核对来源引用、动作与 done 之后的终止规则。
  await page.locator('#message').fill('测试引用与动作');
  await page.locator('#send').click();
  const second = await waitStream(state, 2);
  await page.waitForFunction(() => document.querySelectorAll('.message--assistant').length === 2);
  emit(second, 'session', { session_id: 'stream-fixture' });
  emit(second, 'sources', {
    sources: [{
      citation: 1,
      section_path: '退款政策 / 条件',
      answer: '未发货可申请退款。',
      url: '/knowledge/chunks/1/view',
    }],
  });
  emitBlock(second, [
    ['token', { content: '可以先核对订单状态[1]。' }],
    ['actions', { items: [{ type: 'create_ticket' }, { type: 'transfer_human' }] }],
  ]);
  await page.waitForFunction(() =>
    document.querySelectorAll('.message--assistant .bubble-text')[1].textContent === '可以先核对订单状态[1]。');
  await settleFrames(page);
  const last = page.locator('.message--assistant').last();
  assert.equal(await page.locator('#send').isDisabled(), true);
  assert.equal(await last.locator('.answer-feedback').count(), 0);
  assert.equal(await last.locator('.message-actions').count(), 0);

  emit(second, 'done', { turn_id: 'turn-actions' });
  await new Promise(resolve => setTimeout(resolve, 80));
  emit(second, 'token', { content: '完成后不应显示的正文' });
  await new Promise(resolve => setTimeout(resolve, 80));
  second.end();
  await last.locator('.answer-feedback').waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(await bubbleText(page), '可以先核对订单状态[1]。');
  assert.equal(await last.locator('.citation').count(), 1);
  assert.deepEqual(await last.locator('.message-actions .message-action').allTextContents(), [
    '转人工演示', '建工单',
  ]);
  await last.locator('.citation').click();
  await page.locator('.source-popover .source-path').waitFor();
  assert.equal(await page.locator('.source-popover .source-path').innerText(), '退款政策 / 条件');
  await page.keyboard.press('Escape');
  assert.deepEqual(errors, []);
});

test('暂停恢复保留正文与来源，终止后不再追加，减少动态效果可完成', async (t) => {
  const state = { streams: [], messages: [], resumes: [] };
  const fixture = await startServer(state);
  t.after(fixture.close);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({
    viewport: { width: 1280, height: 900 },
    reducedMotion: 'reduce',
  });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const prompt = page.locator('.message--assistant .message-prompt');

  await page.goto(fixture.url);

  // 选单暂停：提示单独显示，正文和来源保留，暂停后的 token 被忽略。
  await page.locator('#message').fill('我要退款');
  await page.locator('#send').click();
  const first = await waitStream(state, 1);
  emit(first, 'session', { session_id: 'stream-fixture' });
  emit(first, 'sources', {
    sources: [{
      citation: 1,
      section_path: '退款政策 / 条件',
      answer: '未发货可申请退款。',
      url: '/knowledge/chunks/1/view',
    }],
  });
  emit(first, 'token', { content: '暂停前的正文[1]' });
  emit(first, 'interrupt', {
    kind: 'select_order',
    orders: [
      { order_id: '1003', product_name: '轻量冲锋衣', sku: '雾灰 / L', status: '待发货', amount: 459 },
      { order_id: '1001', product_name: '棉感针织衫', sku: '燕麦色 / S', status: '已发货', amount: 239 },
    ],
  });
  emit(first, 'token', { content: '暂停后不应追加' });
  first.end();
  await page.locator('.order-card').first().waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(await prompt.isVisible(), true);
  assert.equal(await prompt.innerText(), '请选择要办理的订单');
  assert.equal(await page.locator('.message--assistant .bubble-text .message-prompt').count(), 0);
  assert.equal(await bubbleText(page), '暂停前的正文[1]');
  assert.equal(await page.locator('.message--assistant').count(), 1);
  assert.equal(await page.locator('.answer-feedback').count(), 0);
  assert.equal(await page.locator('.message-actions').count(), 0);

  // 恢复继续同一气泡；不再补发来源，验证暂停前的来源仍然保留。
  await page.locator('[data-order-id="1003"]').click();
  const resume = await waitStream(state, 2);
  assert.deepEqual(state.resumes[0], { session_id: 'stream-fixture', order_id: '1003' });
  assert.equal(await page.locator('#send').isDisabled(), true);
  emit(resume, 'session', { session_id: 'stream-fixture' });
  emit(resume, 'token', { content: '恢复后继续[1]' });
  emit(resume, 'done', { turn_id: 'turn-resume' });
  resume.end();
  await page.locator('.answer-feedback').waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(await page.locator('.message--assistant').count(), 1);
  assert.equal(await bubbleText(page), '暂停前的正文[1]恢复后继续[1]');
  assert.equal(await prompt.isVisible(), false);
  assert.equal(await page.locator('.citation').count(), 2);
  assert.equal(await page.locator('.answer-feedback').count(), 1);

  // 工单确认暂停与取消恢复。
  await page.locator('#new-chat').click();
  await page.locator('#message').fill('创建工单');
  await page.locator('#send').click();
  const ticketStream = await waitStream(state, 3);
  emit(ticketStream, 'session', { session_id: 'stream-fixture' });
  emit(ticketStream, 'token', { content: '工单前言' });
  emit(ticketStream, 'interrupt', {
    kind: 'confirm_ticket',
    confirmation_id: 'conf-1',
    preview: { ticket_type: '咨询', description: '测试确认流程' },
  });
  emit(ticketStream, 'token', { content: '暂停后不应追加' });
  ticketStream.end();
  await page.getByRole('button', { name: '确认提交' }).waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(await prompt.innerText(), '请核对工单内容，确认后才会提交');
  assert.match(await page.locator('.ticket-preview').innerText(), /测试确认流程/);
  assert.equal(await bubbleText(page), '工单前言');
  assert.equal(await page.locator('.answer-feedback').count(), 0);
  assert.equal(await page.locator('.message-actions').count(), 0);

  await page.getByRole('button', { name: '取消', exact: true }).click();
  const cancelStream = await waitStream(state, 4);
  assert.deepEqual(state.resumes[1], {
    session_id: 'stream-fixture',
    confirmation_id: 'conf-1',
    confirmed: false,
  });
  emit(cancelStream, 'session', { session_id: 'stream-fixture' });
  emit(cancelStream, 'token', { content: '取消后继续' });
  emit(cancelStream, 'done', { turn_id: 'turn-cancel' });
  cancelStream.end();
  await page.locator('.answer-feedback').waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.equal(await page.locator('.message--assistant').count(), 1);
  assert.equal(await bubbleText(page), '工单前言取消后继续');
  assert.equal(await prompt.isVisible(), false);
  assert.equal(await page.locator('.answer-feedback').count(), 1);

  // 错误是终止事件：保留错误前正文，错误后的 token 不再写入。
  await page.locator('#message').fill('服务出错');
  await page.locator('#send').click();
  const errorStream = await waitStream(state, 5);
  emit(errorStream, 'session', { session_id: 'stream-fixture' });
  emit(errorStream, 'token', { content: '错误前正文' });
  emit(errorStream, 'error', { message: '服务暂时不可用' });
  emit(errorStream, 'token', { content: '错误后不应追加' });
  errorStream.end();
  await page.locator('.message-error').waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  const failed = page.locator('.message--assistant').last();
  assert.equal(await bubbleText(page), '错误前正文');
  assert.equal(await page.locator('.message-error').innerText(), '服务暂时不可用');
  assert.equal(await failed.locator('.answer-feedback').count(), 0);
  assert.equal(await failed.locator('.message-actions').count(), 0);
  assert.deepEqual(errors, []);
});

test('流式正文按重绘后的高度跟随滚动', async (t) => {
  const state = { streams: [], messages: [], resumes: [] };
  const fixture = await startServer(state);
  t.after(fixture.close);
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));

  await page.goto(fixture.url);
  await page.locator('#message').fill('测试跟随滚动');
  await page.locator('#send').click();
  const stream = await waitStream(state, 1);
  // 等发送时的平滑滚动结束，后续断言只反映流式更新期间的跟随行为。
  await page.waitForTimeout(400);
  emit(stream, 'session', { session_id: 'stream-fixture' });
  const long = Array.from({ length: 40 }, (_, index) => `第 ${index + 1} 段正文。`).join('\n\n');
  emit(stream, 'token', { content: long });
  await page.waitForFunction(() =>
    document.querySelector('.message--assistant .bubble-text').textContent.includes('第 40 段正文。'));
  await settleFrames(page);

  const metrics = await page.evaluate(() => {
    const list = document.getElementById('messages');
    return {
      top: list.scrollTop,
      height: list.clientHeight,
      scroll: list.scrollHeight,
    };
  });
  // 容器确实溢出，最后一段渲染后已经滚动到底部（允许 2px 取整误差）。
  assert.ok(metrics.scroll > metrics.height + 100, JSON.stringify(metrics));
  assert.ok(
    metrics.top + metrics.height >= metrics.scroll - 2,
    JSON.stringify(metrics),
  );

  emit(stream, 'done', { turn_id: 'turn-scroll' });
  stream.end();
  await page.locator('.answer-feedback').waitFor();
  await page.waitForFunction(() => !document.querySelector('#send').disabled);
  assert.deepEqual(errors, []);
});
