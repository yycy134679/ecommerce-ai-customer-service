// 运行：NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/citation-popover.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../../app/web');

test('引用浮层：来源映射、关闭方式、键盘、边界与手机', async (t) => {
  let round = 0;
  let requests = [];
  const feedbackRequests = [];
  const server = http.createServer(async (req, res) => {
    requests.push(req.url);
    if (req.url === '/api/feedback' && req.method === 'POST') {
      let body = '';
      for await (const chunk of req) body += chunk;
      feedbackRequests.push(JSON.parse(body));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{}');
      return;
    }
    if (req.url === '/chat/stream') {
      round++;
      const sources = [1, 2].map(citation => ({
        citation, section_path: `第${round}轮 / 来源${citation}`,
        answer: citation === 1 ? `第${round}轮原文：保留知识块内容。` : '长原文内容与条款。\n'.repeat(100),
        url: `/knowledge/chunks/${citation}/view`,
      }));
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      for (const [event, data] of [
        ['session', { session_id: 'fixture-session' }],
        ['sources', { sources }],
        ['token', { content: '参考条款[1]，另见[2]，重复引用[1]，未知编号[9]。' }],
        ['done', { turn_id: `fixture-turn-${round}` }],
      ]) res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      res.end();
      return;
    }
    if (/^\/knowledge\/chunks\/\d+\/view$/.test(req.url)) {
      res.end('原文页面');
      return;
    }
    const file = req.url === '/' ? 'index.html' : req.url.slice(1);
    if (!['index.html', 'theme.css', 'theme.js', 'styles.css', 'app.js', 'favicon.svg'].includes(file)) {
      res.writeHead(404); res.end(); return;
    }
    res.setHeader('Content-Type', { 'html': 'text/html', 'css': 'text/css', 'js': 'text/javascript', 'svg': 'image/svg+xml' }[file.split('.').pop()]);
    res.end(await fs.readFile(path.join(root, file)));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  const browser = await chromium.launch({ headless: true, channel: 'chrome' });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, reducedMotion: 'reduce', hasTouch: true });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const panel = page.locator('.source-popover');
  const citations = page.locator('.citation');
  const send = async () => {
    await page.locator('#message').fill('测试来源');
    await page.locator('#send').click();
    await page.locator('#send').waitFor({ state: 'visible' });
    await page.waitForFunction(() => !document.querySelector('#send').disabled);
  };
  const closed = async () => { await panel.waitFor({ state: 'detached' }); };
  const openSettledCitation = async (citation, touch = false) => {
    await citation.scrollIntoViewIfNeeded();
    // 等浏览器完成滚动和尺寸事件，避免它们在浮层打开后把浮层关掉。
    await page.evaluate(() => new Promise(resolve => {
      requestAnimationFrame(() => requestAnimationFrame(resolve));
    }));
    if (touch) await citation.tap();
    else await citation.click();
    await panel.waitFor({ state: 'visible' });
    // 等浮层的限高和定位绘制完成后再量尺寸。
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  };
  const bounds = async () => {
    const box = await panel.boundingBox();
    const view = page.viewportSize();
    assert.ok(box.x >= 15 && box.x + box.width <= view.width - 15);
    assert.ok(box.y >= 15 && box.y + box.height <= view.height - 15);
    assert.ok(box.width <= 400);
  };
  const screenshot = async name => {
    if (process.env.CITATION_SCREENSHOTS) {
      await fs.mkdir(process.env.CITATION_SCREENSHOTS, { recursive: true });
      await page.screenshot({ path: path.join(process.env.CITATION_SCREENSHOTS, `${name}.png`) });
    }
  };
  try {
    await page.goto(`http://127.0.0.1:${server.address().port}`);
    await send();
    assert.equal(await citations.count(), 3);
    const before = requests.length;
    await citations.nth(0).click();
    assert.equal(await panel.locator('.source-path').textContent(), '第1轮 / 来源1');
    assert.equal(await citations.nth(0).getAttribute('aria-expanded'), 'true');
    assert.equal(await citations.nth(0).getAttribute('aria-controls'), await panel.getAttribute('id'));
    assert.equal(requests.length, before);
    await bounds();
    let anchorBox = await citations.nth(0).boundingBox();
    let panelBox = await panel.boundingBox();
    assert.ok(panelBox.y >= anchorBox.y + anchorBox.height);
    await screenshot('desktop');
    await citations.nth(1).click();
    assert.equal(await panel.count(), 1);
    assert.equal(await citations.nth(0).getAttribute('aria-expanded'), 'false');
    assert.equal(await panel.locator('.source-path').textContent(), '第1轮 / 来源2');
    await panel.locator('.source-original').evaluate(node => { node.scrollTop = 80; });
    assert.equal(await panel.count(), 1);
    assert.ok(await panel.locator('.source-original').evaluate(node => node.scrollHeight > node.clientHeight && node.scrollTop > 0));
    await citations.nth(1).click(); await closed();
    await citations.nth(0).click(); await page.locator('.topbar .live-dot').click(); await closed();
    await citations.nth(0).focus(); await page.keyboard.press('Enter');
    await page.keyboard.press('Escape'); await closed();
    assert.ok(await citations.nth(0).evaluate(node => document.activeElement === node));
    await page.keyboard.press('Space'); await panel.locator('.source-close').click(); await closed();
    await citations.nth(0).click();
    const [popup] = await Promise.all([page.waitForEvent('popup'), panel.locator('a').click()]);
    await popup.waitForLoadState();
    assert.ok(popup.url().endsWith('/knowledge/chunks/1/view'));
    await popup.close();
    await page.locator('#message').click(); await closed();
    await send();
    await citations.nth(3).click();
    assert.equal(await panel.locator('.source-path').textContent(), '第2轮 / 来源1');
    await citations.nth(2).click();
    assert.equal(await panel.locator('.source-path').textContent(), '第1轮 / 来源1');
    await page.setViewportSize({ width: 768, height: 900 }); await closed();
    await openSettledCitation(citations.last()); await bounds(); await screenshot('tablet');
    await page.setViewportSize({ width: 390, height: 700 }); await closed();
    await openSettledCitation(citations.last(), true); await bounds(); await screenshot('mobile');
    // 把引用移到聊天区底部，明确覆盖下方空间不足、浮层向上展开的场景。
    await citations.nth(4).evaluate(node => {
      node.closest('.message').style.marginTop = '600px';
      node.scrollIntoView({ block: 'end' });
    });
    await openSettledCitation(citations.nth(4)); await bounds();
    anchorBox = await citations.nth(4).boundingBox(); panelBox = await panel.boundingBox();
    assert.ok(panelBox.y + panelBox.height <= anchorBox.y - 7, JSON.stringify({ anchorBox, panelBox }));
    await screenshot('mobile-long');
    await page.keyboard.press('Tab');
    assert.ok(await panel.locator('.source-original').evaluate(node => node === document.activeElement));
    await page.keyboard.press('ArrowDown');
    assert.equal(await panel.count(), 1);
    await panel.locator('.source-original').evaluate(node => {
      const range = document.createRange();
      range.selectNodeContents(node);
      const selection = window.getSelection();
      selection.removeAllRanges(); selection.addRange(range);
    });
    assert.ok((await page.evaluate(() => window.getSelection().toString())).includes('长原文内容'));
    await page.evaluate(() => window.getSelection().removeAllRanges());
    await page.locator('#messages').evaluate(node => node.dispatchEvent(new Event('scroll'))); await closed();
    await page.setViewportSize({ width: 320, height: 640 });
    await citations.last().tap(); await bounds(); await screenshot('mobile-small');
    await page.locator('.menu-toggle').click();
    await page.locator('#new-chat').click(); await closed();
    assert.equal(await citations.count(), 0);
    await send();
    await page.getByRole('button', { name: '满意', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('.answer-feedback span')?.textContent === '已反馈');
    assert.equal(await page.getByRole('button', { name: '满意', exact: true }).getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('.answer-feedback span').textContent(), '已反馈');
    assert.deepEqual(feedbackRequests, [{
      conversation_id: 'fixture-session', turn_id: `fixture-turn-${round}`, rating: 'up',
    }]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
