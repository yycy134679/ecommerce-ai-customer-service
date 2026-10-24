// NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/claim-ledger.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require('playwright');

test('编造台账：真实隔离API、逐条保存、失败重试、草稿保护、筛选分页和手机布局', async t => {
  const child = spawn('uv', ['run', 'python', '-m', 'tests.browser.ledger_fixture'], {cwd: path.resolve(__dirname, '../..')});
  let logs = '';
  child.stderr.on('data', c => {logs += c;});
  const base = await new Promise((resolve, reject) => {
    let output = '';
    child.stdout.on('data', c => {
      output += c;
      const match = output.match(/LEDGER_URL=(http:\/\/127\.0\.0\.1:\d+)/);
      if (match) resolve(match[1]);
    });
    child.once('error', reject);
    child.once('exit', code => reject(new Error(`测试服务退出 ${code}: ${logs}`)));
  });
  t.after(async () => {
    child.kill('SIGTERM');
    if (child.exitCode === null) await new Promise(resolve => child.once('exit', resolve));
  });
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(base + '/health')).ok) break; } catch {}
    if (i === 99) throw new Error('隔离服务未就绪：' + logs);
    await new Promise(resolve => setTimeout(resolve, 30));
  }
  const browser = await chromium.launch({headless: true, channel: 'chrome'});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}, reducedMotion: 'reduce'});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  let listUnavailable = true;
  await page.route('**/api/rag-eval/ledger?*', async route => {
    if (listUnavailable) await route.fulfill({status: 503, json: {detail: '台账服务暂不可用'}});
    else await route.continue();
  });
  await page.goto(base + '/rag-eval');
  await page.locator('#ledger-notice').filter({hasText: '台账读取失败'}).waitFor();
  listUnavailable = false;
  await page.locator('#ledger-refresh').click();
  const section = page.locator('#claim-ledger');
  await page.waitForFunction(() => document.querySelectorAll('#ledger>.ledger-case').length === 20);
  assert.equal(await page.locator('#ledger-scope').inputValue(), 'all');
  assert.equal(await page.locator('#ledger-status').inputValue(), 'pending');
  assert.match(await page.locator('#ledger-total').innerText(), /26 个/);
  assert.match(await page.locator('#ledger-counts').innerText(), /涉及题目数 26 · 裁判标记陈述数 52 · 人工确认编造数 0/);
  assert.doesNotMatch(await page.locator('#ledger').innerText(), /纯向量|纯 BM25|混合 RRF/);
  const positions = await page.evaluate(() => ['pipeline-title', 'ledger-title', 'issues-title'].map(id => document.getElementById(id).getBoundingClientRect().top));
  assert.ok(positions[0] < positions[1] && positions[1] < positions[2]);
  let card = page.locator('#ledger>.ledger-case').first();
  await card.locator('summary').first().click();
  let first = card.locator('form[data-claim-index="1"]');
  let second = card.locator('form[data-claim-index="3"]');
  await first.waitFor();
  assert.match(await card.locator('.ledger-version').innerText(), /pet300-v2/);
  assert.match(await card.locator('.ledger-version').innerText(), /evidence-statements-v3/);
  assert.match(await card.locator('.ledger-answer').innerText(), /<img src=x/);
  assert.equal(await page.evaluate(() => window.ledgerUnsafe), undefined);
  const originalReport = await (await page.request.get(base + '/api/rag-eval/runs/new/report')).json();
  await first.locator('select').selectOption('confirmed');
  await first.locator('textarea').fill('已核对原文，未承诺到账。');
  await second.locator('textarea').fill('另一条陈述还在审阅，保留草稿');
  // 模拟评估进度刷新；已展开的审阅输入不得被替换。
  await page.evaluate(() => document.dispatchEvent(new CustomEvent('rag-eval:updated', {detail: {runId: 'new'}})));
  assert.equal(await first.locator('textarea').inputValue(), '已核对原文，未承诺到账。');
  assert.equal(await second.locator('textarea').inputValue(), '另一条陈述还在审阅，保留草稿');
  let failed = false;
  await page.route('**/ledger/T1/hybrid_rerank/claims/1', async route => {
    if (!failed) {failed = true; await route.fulfill({status: 503, json: {detail: '暂时无法保存'}});}
    else await route.continue();
  });
  await first.locator('button').click();
  await first.getByRole('status').filter({hasText: '保存失败'}).waitFor();
  assert.equal(await first.locator('textarea').inputValue(), '已核对原文，未承诺到账。');
  await first.locator('button').click();
  await first.getByRole('status').filter({hasText: '已保存：确认编造'}).waitFor();
  await page.waitForFunction(() => document.querySelector('#ledger-counts').textContent.includes('人工确认编造数 1'));
  assert.equal(await second.locator('textarea').inputValue(), '另一条陈述还在审阅，保留草稿');
  assert.match(await card.locator('summary').first().innerText(), /待审阅 1 条/);
  await page.locator('#ledger-refresh').click();
  card = page.locator('#ledger>.ledger-case').first();
  await card.locator('summary').first().click();
  second = card.locator('form[data-claim-index="3"]');
  await second.waitFor();
  assert.equal(await second.locator('textarea').inputValue(), '另一条陈述还在审阅，保留草稿');
  assert.equal(await second.getByRole('status').innerText(), '修改尚未保存');
  await second.locator('select').selectOption('uncertain');
  await second.locator('button').click();
  await page.waitForFunction(() => ![...document.querySelectorAll('#ledger>.ledger-case')].some(el =>
    el.querySelector('strong')?.textContent === 'T1' && el.querySelector('.ledger-case-meta').textContent.includes(' · new · ')));
  await page.reload();
  await page.locator('#ledger-status').selectOption('confirmed');
  await page.waitForFunction(() => document.querySelectorAll('#ledger>.ledger-case').length === 1);
  card = page.locator('#ledger>.ledger-case').first();
  await card.locator('summary').first().click();
  first = card.locator('form[data-claim-index="1"]');
  await first.waitFor();
  assert.equal(await first.locator('select').inputValue(), 'confirmed');
  assert.equal(await first.locator('textarea').inputValue(), '已核对原文，未承诺到账。');
  assert.equal(await card.locator('form[data-claim-index="3"] select').inputValue(), 'uncertain');
  const afterReport = await (await page.request.get(base + '/api/rag-eval/runs/new/report')).json();
  assert.deepEqual(afterReport, originalReport);
  const exported = await (await page.request.get(base + '/api/rag-eval/runs/new/export')).json();
  assert.equal(exported.claim_reviews.length, 2);
  assert.match(await (await page.request.get(base + '/api/rag-eval/runs/new/export?format=markdown')).text(), /已核对原文/);
  await page.locator('#ledger-status').selectOption('all');
  await page.locator('#ledger-scope').selectOption('current');
  await page.waitForFunction(() => document.querySelector('#ledger-total').textContent.includes('25 个'));
  await page.locator('#ledger-next').click();
  await page.waitForFunction(() => document.querySelectorAll('#ledger>.ledger-case').length === 5);
  assert.match(await page.locator('#ledger-page').innerText(), /第 2 \/ 2 页/);
  await page.locator('#history').selectOption('old');
  await page.waitForFunction(() => document.querySelectorAll('#ledger>.ledger-case').length === 1);
  card = page.locator('#ledger>.ledger-case').first();
  await card.locator('summary').first().click();
  await card.locator('.ledger-version').waitFor();
  assert.match(await card.locator('.ledger-version').innerText(), /pet300-v1/);
  assert.match(await card.locator('.ledger-version').innerText(), /旧版未记录/);
  assert.match(await card.locator('summary').first().innerText(), /混合 \+ 重排/);
  await page.locator('#ledger-scope').selectOption('all');
  await page.locator('#ledger-status').selectOption('confirmed');
  await page.waitForFunction(() => document.querySelectorAll('#ledger>.ledger-case').length === 1);
  card = page.locator('#ledger>.ledger-case').first();
  await card.locator('summary').first().click();
  await card.locator('.claim-review').first().waitFor();
  await card.locator('.ledger-sources>summary').click();
  assert.match(await card.locator('.ledger-source-text').innerText(), /历史原文/);
  if (process.env.LEDGER_SCREENSHOTS) await fs.mkdir(process.env.LEDGER_SCREENSHOTS, {recursive: true});
  for (const width of [1440, 768, 390]) {
    await page.setViewportSize({width, height: 1000});
    await section.scrollIntoViewIfNeeded();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    if (process.env.LEDGER_SCREENSHOTS) {
      await section.screenshot({path: path.join(process.env.LEDGER_SCREENSHOTS, `ledger-${width}.png`)});
    }
  }
  await page.locator('#ledger-status').selectOption('false_positive');
  await page.getByText('没有符合当前筛选的个案。可切换审阅状态查看。', {exact: true}).waitFor();
  await page.locator('#ledger-status').selectOption('confirmed');
  card = page.locator('#ledger>.ledger-case').first();
  await card.locator('summary').first().click();
  first = card.locator('form[data-claim-index="1"]');
  await first.waitFor();
  await first.locator('select').selectOption('false_positive');
  await first.locator('button').click();
  await page.getByText('没有符合当前筛选的个案。可切换审阅状态查看。', {exact: true}).waitFor();
  assert.match(await page.locator('#ledger-counts').innerText(), /裁判标记陈述数 52 · 人工确认编造数 0/);
  await page.locator('#ledger-status').selectOption('false_positive');
  await page.waitForFunction(() => document.querySelectorAll('#ledger>.ledger-case').length === 1);
  card = page.locator('#ledger>.ledger-case').first();
  await card.locator('summary').first().click();
  await card.locator('form[data-claim-index="1"]').waitFor();
  assert.equal(await card.locator('form[data-claim-index="1"] select').inputValue(), 'false_positive');
  assert.equal(await card.locator('form[data-claim-index="3"] select').inputValue(), 'uncertain');
  assert.deepEqual(errors, []);
});
