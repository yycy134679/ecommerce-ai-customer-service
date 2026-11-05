(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const strategies = ['dense', 'bm25', 'hybrid', 'hybrid_rerank'];
  const labels = {dense: '纯向量', bm25: '纯 BM25', hybrid: '混合 RRF', hybrid_rerank: '混合 + 重排'};
  const colors = {dense: '#8a9590', bm25: '#a86f0c', hybrid: '#2f70bb', hybrid_rerank: '#1f5a48'};
  const states = {queued: '等待中', running: '运行中', paused: '已停止', interrupted: '已中断', completed: '全部完成', completed_with_errors: '结束，含失败'};
  const metrics = {
    mrr: {key: 'mrr', label: 'MRR', full: 'MRR', digits: 2},
    recall5: {key: 'recall@5', label: 'Recall@5', full: 'Recall@5', digits: 2},
    evidence: {key: 'evidence', label: '证据覆盖', full: '证据覆盖', digits: 2},
  };
  let cases = [], runs = [], report = null, pendingIds = [], pendingFull = false, pendingMode = 'end_to_end', currentConfig = {}, metric = 'mrr', timer = null;
  let requestSequence = 0;

  const {element: el, percent} = window.MewHelpCommon;
  async function api(url, options = {}) {
    const response = await fetch('/api/rag-eval' + url, options);
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败');
    return data;
  }
  function notify(text, error = false) { $('notice').textContent = text; $('notice').classList.toggle('error', error); }
  function decimal(value, digits = 3) { return value == null ? '—' : Number(value).toFixed(digits); }
  function cell(series, key, strategy) { return series?.[strategy]?.[key] || {value: null, n: 0}; }
  function targetCases() {
    const bucket = $('bucket').value;
    return cases.filter(c => !bucket || c.bucket === bucket);
  }

  function renderStats() {
    const target = $('stats'); target.replaceChildren();
    const meta = report?.meta;
    const run = report?.run;
    const cards = [
      ['评估集', meta ? `${meta.dataset_total} 题` : '—', `${Math.floor((report?.counts.retrieved || 0) / 4)} 题已有结果`, true],
      ['知识库', meta ? `${meta.knowledge_blocks} 块` : '—', run ? run.knowledge_version.split(' / ')[0] : ''],
      ['嵌入 / 重排', meta ? `${shortModel(meta.embedding)} · ${shortModel(meta.reranker)}` : '—', '同一份向量与重排模型'],
      ['上次更新', run ? localTime(run.updated_at) : '—',
        report ? `检索 ${report.counts.retrieved} / ${report.counts.total}` : ''],
    ];
    for (const [label, value, sub, big] of cards) {
      const card = el('article', '', 'stat');
      card.append(el('span', label, 'label'), el('strong', value, big ? 'big' : ''));
      if (sub) card.append(el('small', sub));
      target.append(card);
    }
  }
  function shortModel(name) {
    if (!name) return '—';
    return String(name).split('/').pop().replace(/^gpt-/, 'gpt-');
  }
  function localTime(value) {
    if (!value) return '—';
    return new Date(value).toLocaleString('zh-CN', {hour12: false, month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit'});
  }

  function renderConclusions() {
    const target = $('conclusions'); target.replaceChildren();
    const cards = report?.cards;
    const items = [
      ['最佳整体 MRR', cards?.best_mrr?.value == null ? '—' : decimal(cards.best_mrr.value, 2),
        cards?.best_mrr?.value == null ? '还没有可用结果' : `${labels[cards.best_mrr.strategy]} · 四策略最高`],
      colloquialCard(cards?.colloquial),
    ];
    for (const [label, value, sub] of items) {
      const card = el('article', '', 'conclusion');
      card.append(el('span', label, 'label'), el('strong', value), el('small', sub)); target.append(card);
    }
  }
  function colloquialCard(data) {
    if (!data || data.delta == null) return ['口语桶 MRR 提升', '—', '还没有口语类结果'];
    const sign = data.delta >= 0 ? '+' : '';
    return ['口语桶 MRR 提升', `${sign}${data.delta.toFixed(2)}`, `${labels[data.from_strategy]} ${decimal(data.from_value, 2)} → ${labels[data.to_strategy]} ${decimal(data.to_value, 2)}`];
  }

  function renderLegend(target) {
    target.replaceChildren();
    for (const strategy of strategies) {
      const item = el('span'); const swatch = el('i'); swatch.style.setProperty('--c', colors[strategy]);
      item.append(swatch, el('span', labels[strategy])); target.append(item);
    }
  }

  function renderChart(target, series, metricKey, chartStrategies = strategies) {
    target.replaceChildren();
    const body = el('div', '', 'chart-body');
    const axis = el('div', '', 'y-axis');
    for (const value of ['1.00', '0.75', '0.50', '0.25', '0.00']) axis.append(el('span', value));
    const plot = el('div', '', 'plot'); const groups = el('div', '', 'groups');
    const entries = [...(report?.buckets || []), {key: 'overall', label: '总体'}];
    for (const bucket of entries) {
      const group = el('div', '', `group${bucket.key === 'overall' ? ' overall' : ''}`);
      const hasValue = chartStrategies.some(strategy => series?.[strategy]?.[bucket.key]?.value != null);
      const bars = el('div', '', 'bars');
      if (!hasValue) group.classList.add('empty');
      for (const strategy of chartStrategies) {
        const current = series?.[strategy]?.[bucket.key];
        const value = current?.value;
        const wrap = el('div', '', 'bar-wrap');
        const bar = el('div', '', 'bar'); bar.style.setProperty('--c', colors[strategy]);
        bar.style.height = value == null ? '0' : `${Math.max(value * 100, 0.8)}%`;
        const text = el('span', value == null ? '—' : Number(value).toFixed(2), 'bar-value');
        text.style.bottom = value == null ? '2px' : `calc(${Math.max(value * 100, 0.8)}% + 4px)`;
        wrap.title = `${bucket.label}：${value == null ? '暂无结果' : percent(value)}，有效样本 ${current?.n || 0} 题`;
        wrap.append(bar, text); bars.append(wrap);
      }
      const groupLabel = el('div', '', 'group-label');
      groupLabel.append(el('span', bucket.label), el('em', bucket.key === 'overall' ? 'overall' : bucket.key));
      group.append(hasValue ? bars : el('div', '未运行', 'empty-note'), groupLabel); groups.append(group);
    }
    plot.append(groups); body.append(axis, plot); target.append(body);
  }

  function readoutText(series, metricKey) {
    const entries = (report?.buckets || []).map(b => b.key);
    const cells = [];
    for (const strategy of strategies) for (const key of [...entries, 'overall']) {
      const cell = series?.[strategy]?.[key]; if (cell?.value != null) cells.push({strategy, key, value: cell.value, n: cell.n});
    }
    if (!cells.length) return '还没有结果。跑完一个桶后这里会给结论。';
    const totalSamples = Math.max(...strategies.map(s => series?.[s]?.overall?.n || 0));
    if (totalSamples < 5) return `样本还少（${totalSamples} 题），跑完一个分桶再下结论。`;
    const overall = strategies.map(s => ({strategy: s, value: series?.[s]?.overall?.value})).filter(x => x.value != null)
      .sort((a, b) => b.value - a.value);
    const best = overall[0];
    if (!best) return '还没有跑完的分桶结果。';
    const worstOfBest = entries.map(key => ({key, value: series?.[best.strategy]?.[key]?.value})).filter(x => x.value != null)
      .sort((a, b) => a.value - b.value)[0];
    const weakest = cells.filter(x => x.key !== 'overall').sort((a, b) => a.value - b.value)[0];
    const spread = overall.length > 1 ? best.value - overall[overall.length - 1].value : 0;
    if (metricKey === 'mrr') {
      if (spread < 0.02) return `四策略总体 MRR 差距只有 ${spread.toFixed(2)}，当前知识规模下排序不是瓶颈，可优先检查低分题的证据覆盖。`;
      const name = labelOf(worstOfBest.key);
      return `${labels[best.strategy]} 总体 ${best.value.toFixed(2)} 最高，但${name}只有 ${worstOfBest.value.toFixed(2)}，这是它的短板。`;
    }
    if (metricKey === 'recall@5') {
      if (weakest.value >= 0.97) return `四策略最低也有 ${weakest.value.toFixed(2)}，Top-5 基本都能凑齐必需章节。`;
      return `${labels[weakest.strategy]} 在${labelOf(weakest.key)}只有 ${weakest.value.toFixed(2)}，是四策略最低，说明单路召回在这类问法上漏章节。`;
    }
    if (weakest.value >= 0.98) return `证据覆盖最低 ${weakest.value.toFixed(2)}，召回十条里标准要点基本都出现了。`;
    return `${labels[weakest.strategy]} 在${labelOf(weakest.key)}只有 ${weakest.value.toFixed(2)}，召回的证据里缺要点，先补这一路。`;
  }
  function labelOf(key) {
    if (key === 'overall') return '总体';
    return report?.buckets.find(b => b.key === key)?.label || key;
  }
  function renderRetrieval() {
    const definition = metrics[metric];
    const counts = report?.counts;
    $('retrieval-stat').textContent = counts ? `检索段 ${counts.retrieved}/${counts.total} 个组合 · ${report?.run?.retrieval_failed || 0} 失败` : '';
    renderLegend($('retrieval-legend'));
    renderChart($('retrieval-chart'), report?.series?.[definition.key], definition.key);
    $('retrieval-readout').textContent = readoutText(report?.series?.[definition.key], definition.key);
    for (const button of document.querySelectorAll('.metric-switch button')) button.setAttribute('aria-selected', String(button.dataset.metric === metric));
  }
  function qualityMetric(target, label, value, note) {
    const item = el('div', '', 'quality-metric');
    item.append(el('span', label, 'label'), el('strong', value), el('small', note));
    target.append(item);
  }
  function renderQuality() {
    const q = report?.quality;
    const enabled = q?.enabled;
    const summary = $('generation-summary'); summary.replaceChildren();
    const pipeline = $('pipeline-summary'); pipeline.replaceChildren();
    $('generation-stat').textContent = enabled ? `完成 ${q.completed}/${q.total} 题 · ${q.failed} 失败` : '未运行生成评估';
    $('generation-model').textContent = enabled ? `生成 / 裁判模型：${q.model}；裁判版本：${q.rubric_label}。${q.rubric_definition}` : '';
    const empty = enabled ? '尚无有效样本' : '未运行生成评估';
    for (const [key, label] of [['answer_coverage', '答案要点覆盖率'], ['answer_complete', '完整回答率']]) {
      const cell = q?.metrics?.[key];
      qualityMetric(summary, label, percent(cell?.value), enabled ? `有效样本 ${cell?.n || 0} 题` : empty);
    }
    const faith = q?.metrics?.faithfulness, refusal = q?.metrics?.correct_refusal;
    qualityMetric(pipeline, '忠实度', percent(faith?.value), enabled ? `有效样本 ${faith?.n || 0} 题` : empty);
    qualityMetric(pipeline, '库外问题拒答通过率', percent(refusal?.value), enabled ? (q.mixed_versions ? '版本混用，不合并比率' : `通过 ${q.refusal_passed} / ${refusal?.n || 0} 题`) : empty);
    renderPipelineChart(enabled, [['忠实度', faith], ['库外拒答通过率', refusal]]);
    $('generation-chart').hidden = !enabled;
    $('generation-scroll-hint').hidden = !enabled;
    if (enabled) renderChart($('generation-chart'), {hybrid_rerank: q.coverage}, 'answer_coverage', ['hybrid_rerank']);
    $('generation-note').textContent = enabled ? `已保存 ${q.generated} 份答案；裁判完成 ${q.completed} 题。柱高是每题要点覆盖率的平均值。` : '选择“检索 + 生成评估”新建运行，历史检索报告保持原结果。';
  }
  // 两项比率各画一条横条；低于 80% 参考线时改用警示色。
  function renderPipelineChart(enabled, rows) {
    const target = $('pipeline-chart'); target.replaceChildren();
    target.hidden = !enabled;
    if (!enabled) return;
    const described = [];
    for (const [label, cell] of rows) {
      const value = cell?.value;
      const row = el('div', '', 'hbar');
      if (value == null) row.classList.add('is-empty');
      else if (value < 0.8) row.classList.add('is-low');
      const track = el('div', '', 'hbar-track'); const fill = el('div', '', 'hbar-fill');
      fill.style.width = value == null ? '0' : `${Math.max(value * 100, 0.8)}%`;
      track.append(fill);
      row.title = `${label}：${value == null ? '暂无有效样本' : percent(value)}，有效样本 ${cell?.n || 0} 题`;
      row.append(el('span', label, 'hbar-label'), track, el('span', percent(value), 'hbar-value'));
      target.append(row);
      described.push(`${label} ${percent(value)}`);
    }
    const scale = el('div', '', 'hbar-scale'); const ticks = el('span');
    ticks.append(el('span', '0%'), el('span', '50%'), el('span', '100%'));
    scale.append(el('span'), ticks, el('span'));
    target.append(scale, el('p', '虚线是 80% 参考线，低于它的横条显示为棕色。', 'hbar-caption'));
    target.setAttribute('aria-label', `上线管线横条图：${described.join('，')}，虚线为 80% 参考线`);
  }
  let datasetVersion = '';

  function renderProgress(data) {
    const run = data.run; report = data;
    $('progress').textContent = `${states[run.status] || run.status} · 检索 ${run.retrieved || 0}/${run.total}${run.mode === 'end_to_end' ? ` · 生成评估 ${run.generation_completed || 0}/${run.generation_total}` : ''} · ${run.failed} 失败`;
    $('bar').max = run.total + (run.generation_total || 0); $('bar').value = (run.retrieved || 0) + (run.retrieval_failed || 0) + (run.generation_completed || 0) + (run.generation_failed || 0);
    const issueStatus = data.meta.dataset_version.startsWith('python-original-') ? '原题集未附冲突标注' : `当时 ${run.issue_count} 道冲突题`;
    $('run-meta').textContent = `${run.knowledge_version} · 报告标注 ${data.meta.dataset_version} · ${issueStatus} · ${run.message || ''}${data.meta.dataset_version !== datasetVersion ? '；当前标注已更新，需新建运行' : ''}`;
    $('config').textContent = JSON.stringify(run.config, null, 2);
    const busy = runs.some(r => ['running', 'queued'].includes(r.status)) || ['running', 'queued'].includes(run.status);
    $('start').disabled = busy; $('resume').disabled = busy || ((run.retrieved || 0) >= run.total && (run.generation_completed || 0) >= (run.generation_total || 0)) || !["retrieval", "end_to_end"].includes(run.mode) || data.meta.dataset_version !== datasetVersion;
    $('stop').disabled = !['running', 'queued'].includes(run.status);
    $('exports').hidden = false;
    $('json-export').href = `/api/rag-eval/runs/${run.id}/export`;
    $('md-export').href = `/api/rag-eval/runs/${run.id}/export?format=markdown`;
    $('start').textContent = $('bucket').value ? '运行本桶' : '运行全部';
    renderStats(); renderConclusions(); renderRetrieval(); renderQuality();
    document.dispatchEvent(new CustomEvent('rag-eval:updated', {detail: {runId: run.id}}));
  }

  async function loadHistory(selectId, sequence) {
    const data = await api('/runs');
    if (sequence !== requestSequence) return null;
    runs = data.runs;
    const menu = $('history'); menu.replaceChildren();
    if (!runs.length) { const option = el('option', '尚无运行'); option.value = ''; menu.append(option); }
    for (const run of runs) {
      const option = el('option', `${localTime(run.created_at)} · ${run.total / 4}题 · ${run.mode === 'end_to_end' ? '端到端' : '检索 / 历史'} · ${states[run.status] || run.status}`);
      option.value = run.id; menu.append(option);
    }
    const chosen = selectId || runs[0]?.id || null;
    if (chosen) menu.value = chosen;
    return chosen;
  }
  function currentRunId() { return $('history').value || null; }

  async function refresh(selectId = currentRunId()) {
    const sequence = ++requestSequence;
    try {
      const chosen = await loadHistory(selectId, sequence);
      if (sequence !== requestSequence) return;
      if (!chosen) { notify('还没有评估运行。选一个分桶开跑，或直接运行全部 300 题。'); return; }
      const data = await api(`/runs/${chosen}/report`);
      if (sequence !== requestSequence) return;
      const detail = await api(`/runs/${chosen}/progress`);
      if (sequence !== requestSequence) return;
      data.results = detail.results; data.summary = detail.summary;
      renderProgress(data);
    } catch (error) { if (sequence === requestSequence) notify(error.message, true); }
  }

  function issuesInto(target, items, id = '') {
    for (const issue of items || []) {
      const card = el('article', '', 'issue');
      card.append(el('strong', `${id ? id + ' · ' : ''}${issue.kind}`), el('p', issue.reason));
      for (const quote of issue.quotes || []) card.append(el('blockquote', quote));
      card.append(el('p', (issue.sections || []).join('；'), 'path')); target.append(card);
    }
  }

  function confirmRun(ids) {
    if (!ids.length) { notify('当前筛选没有题目。', true); return; }
    pendingIds = ids;
    pendingFull = !$('bucket').value;
    pendingMode = $('mode').value;
    $('confirm-text').textContent = `本次检索 ${ids.length} 道题 × 4 种策略，共 ${ids.length * 4} 个组合。${pendingMode === 'end_to_end' ? `混合 + 重排每题检索完成后立即进入生成与裁判，共 ${ids.length} 题。生成 / 裁判模型：${currentConfig.llm_model}。` : ''}查询改写、生成与裁判共享最多 ${currentConfig.rag_eval_concurrency} 个模型请求并发。使用 ${datasetVersion} 标注，历史分数不重算。`;
    $('confirm').showModal();
  }
  $('confirm').addEventListener('close', async () => {
    if ($('confirm').returnValue !== 'start') return;
    try {
      const run = await api('/runs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ids: pendingFull ? null : pendingIds, mode: pendingMode})});
      notify('已开始。关掉页面不会停止任务，可回来继续看。');
      await refresh(run.id);
    } catch (error) { notify(error.message, true); }
  });
  $('start').addEventListener('click', () => confirmRun(targetCases().map(c => c.id)));
  $('stop').addEventListener('click', async () => {
    try { const result = await api(`/runs/${currentRunId()}/stop`, {method: 'POST'}); notify(result.message); } catch (error) { notify(error.message, true); }
  });
  $('resume').addEventListener('click', async () => {
    try { await api(`/runs/${currentRunId()}/resume`, {method: 'POST'}); notify('已继续未完成与失败组合。'); await refresh(); } catch (error) { notify(error.message, true); }
  });
  $('history').addEventListener('change', async () => { await refresh(); });
  $('bucket').addEventListener('change', () => { $('start').textContent = $('bucket').value ? '运行本桶' : '运行全部'; });
  for (const button of document.querySelectorAll('.metric-switch button')) button.addEventListener('click', () => { metric = button.dataset.metric; renderRetrieval(); });

  async function init() {
    try {
      const data = await api('/dataset'); cases = data.cases;
      datasetVersion = data.version; currentConfig = data.config;
      renderQuality();
      const original = data.version.startsWith('python-original-');
      $('issues-title').textContent = original ? '原项目题集与知识依据' : `标注冲突与知识依据 · 待处理 ${data.issue_count} 题 · 已修正 ${data.resolved_count} 题`;
      $('issues-note').textContent = original ? '原项目题集未附冲突标注；原题和答案要点按来源保留，部分标准与原知识可能冲突。历史报告保留当时的标注与分数。' : `当前标注 ${data.version}。下方列出修正理由和当前知识依据；上方历史报告保留运行时的标注与分数。`;
      for (const c of cases.filter(c => c.resolution)) {
        const item = el('details', '', 'ledger-item');
        item.append(el('summary', `${c.id} · ${c.query}`));
        const body = el('div', '', 'ledger-body');
        body.append(el('p', c.resolution.reason));
        body.append(el('p', `原标准：${c.resolution.previous.points.map(p => p.text).join('；') || '无要点'} · ${c.resolution.previous.should_refuse ? '应拒答' : '可回答'}`));
        body.append(el('p', `修正标准：${c.points.map(p => p.text).join('；') || '不推测未收录的政策或商品能力'} · ${c.should_refuse ? '应拒答' : '可回答'}`));
        for (let i = 0; i < c.resolution.quotes.length; i++) {
          body.append(el('p', c.resolution.sections[i] || '', 'path'), el('blockquote', c.resolution.quotes[i]));
        }
        item.append(body); $('issues-list').append(item);
      }
      for (const c of cases.filter(c => c.issues.length)) issuesInto($('issues-list'), c.issues, c.id);
      await refresh();
      timer = setInterval(() => { if (['running', 'queued'].includes(report?.run?.status)) void refresh(); }, 5000);
    } catch (error) { notify(`评估页加载失败：${error.message}`, true); }
  }
  window.addEventListener('pagehide', () => clearInterval(timer));
  void init();
})();
