// NODE_PATH=<含 playwright 的 node_modules> node --test tests/browser/rag-generation.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const model = 'command-code/deepseek/deepseek-v4.1-flash-fast';
const bucketKeys = ['A_policy', 'B_model', 'C_colloquial', 'E_multi', 'D_absent'];
const buckets = bucketKeys.map((key, i) => ({key, label: ['政策类', '型号类', '口语类', '跨文档类', '原库外题（可答）'][i]}));
const cell = (value, n = 2) => ({value, n});
function fixture(mode = 'end_to_end') {
  const enabled = mode === 'end_to_end';
  const run = {id: enabled ? 'new' : 'old', mode, status: 'completed', total: 40, retrieved: 40,
    completed: 40, failed: 0, generation_total: enabled ? 10 : 0, generation_completed: enabled ? 10 : 0,
    dataset_version: 'pet300-v2', issue_count: 0, created_at: '2026-10-24T01:00:00Z', updated_at: '2026-10-24T01:01:00Z',
    knowledge_version: 'knowledge_pet / 52 块', config: {llm_model: model, rag_eval_concurrency: 10}};
  const series = {};
  for (const metric of ['mrr', 'recall@5', 'evidence']) {
    series[metric] = {};
    for (const strategy of ['dense', 'bm25', 'hybrid', 'hybrid_rerank']) {
      series[metric][strategy] = Object.fromEntries([...bucketKeys, 'overall'].map(key => [key, cell(.8)]));
    }
  }
  return {run, series, buckets, meta: {dataset_total: 10, knowledge_blocks: 52, embedding: 'BAAI/bge-m3', reranker: 'BAAI/bge-reranker-v2-m3', dataset_version: 'pet300-v2'},
    cards: {best_mrr: {strategy: 'hybrid_rerank', value: .8}}, counts: {retrieved: 40, total: 40},
    quality: {enabled, model, total: 10, generated: enabled ? 10 : 0, completed: enabled ? 10 : 0, failed: 0,
      coverage: Object.fromEntries([...bucketKeys, 'overall'].map((key, i) => [key, cell(i === 0 ? 0 : .75)])),
      metrics: Object.fromEntries(['answer_coverage', 'answer_complete', 'faithfulness', 'correct_refusal'].map(key => [key, cell(enabled ? (key === 'faithfulness' ? .95 : .75) : null, enabled ? 8 : 0)])), refusal_passed: 6}};
}

test('生成评估页：历史空状态、单策略图、确认、停止续跑与手机布局', async t => {
  const reports = {old: fixture('retrieval'), new: fixture()};
  let history = [reports.old.run];
  const posted = [];
  const server = http.createServer(async (req, res) => {
    const url = req.url.split('?')[0];
    if (url.startsWith('/api/rag-eval')) {
      res.setHeader('Content-Type', 'application/json');
      let value = {};
      if (url.endsWith('/dataset')) value = {version: 'pet300-v2', cases: bucketKeys.map((bucket, i) => ({id: `T${i}`, bucket, issues: []})), config: {llm_model: model, rag_eval_concurrency: 10}, issue_count: 0, resolved_count: 33};
      else if (url.endsWith('/ledger')) value = {items: [], total: 0, scope_total: 0, pages: 0, counts: {all: 0, pending: 0, confirmed: 0, false_positive: 0, uncertain: 0}};
      else if (url.endsWith('/runs') && req.method === 'POST') {
        let body = ''; for await (const chunk of req) body += chunk;
        posted.push(JSON.parse(body));
        const r = reports.new.run;
        r.status = 'running'; r.generation_completed = 3;
        reports.new.quality.completed = 3; reports.new.quality.generated = 3;
        history = [r, reports.old.run]; value = r;
      } else if (url.endsWith('/runs')) value = {runs: history};
      else {
        const [, id, action] = url.match(/\/runs\/([^/]+)\/(\w+)/) || [];
        const data = reports[id];
        if (action === 'report') value = data;
        else if (action === 'progress') value = {run: data.run, results: [], summary: {}};
        else if (action === 'stop') {data.run.status = 'paused'; value = {message: '已请求停止'};}
        else if (action === 'resume') {data.run.status = 'running'; value = data.run;}
      }
      res.end(JSON.stringify(value)); return;
    }
    const file = url === '/rag-eval' ? 'rag-eval.html' : url.slice(1);
    if (!['rag-eval.html', 'rag-eval.css', 'rag-eval.js', 'rag-ledger.js', 'common.js'].includes(file)) {res.writeHead(404); res.end(); return;}
    res.setHeader('Content-Type', {'html': 'text/html', 'css': 'text/css', 'js': 'text/javascript'}[file.split('.').pop()]);
    res.end(await fs.readFile(path.resolve(__dirname, '../../app/web', file)));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => {
    server.close(resolve);
    server.closeAllConnections();
  }));
  const browser = await chromium.launch({headless: true, channel: 'chrome'});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}, reducedMotion: 'reduce'});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/rag-eval`);
  await page.waitForFunction(() => document.querySelector('#generation-stat').textContent === '未运行生成评估');
  assert.equal(await page.locator('#mode').inputValue(), 'end_to_end');
  assert.equal(await page.locator('#generation-chart').isVisible(), false);
  assert.match(await page.locator('#pipeline-summary').innerText(), /—/);
  await page.locator('#start').click();
  assert.match(await page.locator('#confirm-text').innerText(), new RegExp(model));
  assert.match(await page.locator('#confirm-text').innerText(), /共享最多 10 个模型请求并发/);
  await page.locator('#confirm button[value=cancel]').click();
  assert.equal(posted.length, 0);
  await page.locator('#bucket').selectOption('A_policy');
  await page.locator('#start').click();
  assert.match(await page.locator('#confirm-text').innerText(), /本次检索 1 道题/);
  await page.locator('#confirm button[value=start]').click();
  await page.waitForFunction(() => document.querySelector('#history').value === 'new');
  assert.equal(posted[0].mode, 'end_to_end');
  assert.deepEqual(posted[0].ids, ['T0']);
  await page.locator('#stop').click();
  await page.waitForFunction(() => document.querySelector('#notice').textContent === '已请求停止');
  await page.locator('#history').selectOption('new');
  await page.waitForFunction(() => !document.querySelector('#resume').disabled);
  await page.locator('#bucket').selectOption('');
  await page.locator('#start').click();
  await page.locator('#confirm button[value=start]').click();
  await page.waitForFunction(() => document.querySelector('#progress').textContent.startsWith('运行中'));
  assert.equal(posted[1].mode, 'end_to_end');
  assert.equal(posted[1].ids, null);
  await page.locator('#generation-chart .bar').first().waitFor();
  assert.equal(await page.locator('#generation-chart .bar').count(), 6);
  assert.match(await page.locator('#generation-chart .bar-value').first().innerText(), /^0.00$/);
  assert.match(await page.locator('#pipeline-summary').innerText(), /95.0%/);
  assert.match(await page.locator('#pipeline-summary').innerText(), /通过 6 \/ 8 题/);
  assert.equal(await page.locator('#stop').isEnabled(), true);
  await page.locator('#stop').click();
  await page.locator('#history').selectOption('new');
  await page.waitForFunction(() => !document.querySelector('#resume').disabled);
  await page.locator('#resume').click();
  await page.waitForFunction(() => !document.querySelector('#stop').disabled);
  if (process.env.RAG_SCREENSHOTS) {
    await fs.mkdir(process.env.RAG_SCREENSHOTS, {recursive: true});
    await page.screenshot({path: path.join(process.env.RAG_SCREENSHOTS, 'desktop.png'), fullPage: true});
  }
  for (const width of [768, 390]) {
    await page.setViewportSize({width, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    const chart = page.locator('#generation-chart');
    assert.equal(await chart.evaluate(el => el.scrollWidth > el.clientWidth), width === 390);
    if (width === 390) {
      await chart.evaluate(el => {el.scrollLeft = el.scrollWidth;});
      assert.ok(await chart.evaluate(el => el.scrollLeft > 0));
    }
    await page.locator('#pipeline-title').scrollIntoViewIfNeeded();
    if (process.env.RAG_SCREENSHOTS) await page.screenshot({path: path.join(process.env.RAG_SCREENSHOTS, `width-${width}.png`), fullPage: true});
  }
  assert.deepEqual(errors, []);
});
