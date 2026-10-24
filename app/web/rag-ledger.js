(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const statusLabels = {pending: '待审阅', confirmed: '确认编造', false_positive: '裁判误判', uncertain: '暂无法判断'};
  const strategyLabels = {dense: '纯向量', bm25: '纯 BM25', hybrid: '混合 RRF', hybrid_rerank: '混合 + 重排'};
  const drafts = new Map();
  let page = 1, version = 0, selectedRun = '', listData = null, saving = 0;

  function el(tag, text = '', className = '') {
    const node = document.createElement(tag); node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  async function api(path, options) {
    const response = await fetch('/api/rag-eval' + path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请检查输入后重试');
    return data;
  }
  function message(text, error = false) {
    $('ledger-notice').textContent = text;
    $('ledger-notice').classList.toggle('error', error);
  }
  function time(value) { return value ? new Date(value).toLocaleString('zh-CN', {hour12: false}) : '未记录'; }
  function path(record) {
    return `/runs/${encodeURIComponent(record.run_id)}/ledger/${encodeURIComponent(record.case_id)}/${encodeURIComponent(record.strategy)}`;
  }
  function draftNotice() {
    $('ledger-drafts').hidden = drafts.size === 0;
    $('ledger-drafts').textContent = `${drafts.size} 条修改尚未保存；切换筛选后返回仍可继续编辑。`;
  }
  function caseSummary(record, target) {
    target.replaceChildren();
    const title = el('span', '', 'ledger-case-title');
    title.append(el('strong', record.case_id), el('span', record.query, 'ledger-query'));
    const meta = el('span', '', 'ledger-case-meta');
    meta.append(el('span', `${time(record.created_at)} · ${record.run_id.slice(0, 8)} · ${strategyLabels[record.strategy] || record.strategy}`),
      el('span', `待审阅 ${record.counts.pending} 条 · 已记录 ${record.reviewed_count}/${record.claim_count} 条`));
    target.append(title, meta);
  }
  function reviewForm(record, claim, onSaved) {
    const key = `${record.run_id}/${record.case_id}/${record.strategy}/${claim.index}`;
    const form = el('form', '', 'claim-review'); form.dataset.claimIndex = claim.index;
    const initial = drafts.get(key) || claim.review;
    const statusLabel = el('label', '人工结论', 'field');
    const select = el('select'); select.setAttribute('aria-label', `陈述 ${claim.index + 1} 人工结论`);
    for (const [value, label] of Object.entries(statusLabels)) {
      const option = el('option', label); option.value = value; select.append(option);
    }
    select.value = initial.status; statusLabel.append(select);
    const noteLabel = el('label', '备注（可选）', 'field');
    const note = el('textarea'); note.rows = 3; note.maxLength = 4000; note.value = initial.note;
    note.setAttribute('aria-label', `陈述 ${claim.index + 1} 备注`); noteLabel.append(note);
    const actions = el('div', '', 'claim-review-actions');
    const save = el('button', '保存结论'); save.type = 'submit';
    const feedback = el('span', drafts.has(key) ? '修改尚未保存' : (claim.review.updated_at ? `已保存：${statusLabels[claim.review.status]} · ${time(claim.review.updated_at)}` : '尚未保存人工结论'));
    feedback.setAttribute('role', 'status'); actions.append(save, feedback);
    const edit = () => {
      drafts.set(key, {status: select.value, note: note.value});
      feedback.textContent = '修改尚未保存'; feedback.classList.remove('error'); draftNotice();
    };
    select.addEventListener('change', edit); note.addEventListener('input', edit);
    form.addEventListener('submit', async event => {
      event.preventDefault();
      const body = {status: select.value, note: note.value};
      drafts.set(key, body); draftNotice(); saving++;
      save.disabled = select.disabled = note.disabled = true;
      feedback.textContent = '正在保存…'; feedback.classList.remove('error');
      try {
        const updated = await api(`${path(record)}/claims/${claim.index}`, {
          method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
        });
        const review = updated.claims.find(c => c.index === claim.index).review;
        claim.review = review; drafts.delete(key); draftNotice();
        feedback.textContent = `已保存：${statusLabels[review.status]} · ${time(review.updated_at)}`;
        onSaved(updated);
        void loadList(false);
      } catch (error) {
        feedback.textContent = `保存失败：${error.message}。输入已保留，可重试。`;
        feedback.classList.add('error');
      } finally {
        saving--; save.disabled = select.disabled = note.disabled = false;
      }
    });
    form.append(statusLabel, noteLabel, actions);
    return form;
  }
  function detailBody(record, target, summary) {
    target.replaceChildren();
    target.append(el('p', `运行 ${record.run_id} · 模型 ${record.model || '未记录'} · 知识 ${record.knowledge_version} · 标注 ${record.dataset_version} · 裁判规则 ${record.rubric_version}`, 'ledger-version'),
      el('h3', '生成答案'), el('div', record.answer || '未保存答案原文', 'ledger-answer'), el('h3', '裁判标记的陈述'));
    for (const claim of record.claims) {
      const item = el('article', '', 'claim');
      item.append(el('strong', `陈述 ${claim.index + 1}`), el('p', claim.text, 'ledger-claim-text'), el('p', `裁判理由：${claim.reason || '未记录'}`));
      item.append(reviewForm(record, claim, updated => {
        caseSummary(updated, summary);
        const status = $('ledger-status').value;
        const prefix = `${record.run_id}/${record.case_id}/${record.strategy}/`;
        if (status !== 'all' && !updated.counts[status] && ![...drafts.keys()].some(key => key.startsWith(prefix))) {
          target.closest('.ledger-case').remove();
        }
      }));
      target.append(item);
    }
    const sources = el('details', '', 'ledger-sources');
    sources.append(el('summary', `生成时的证据快照 · ${record.sources.length} 条`));
    if (!record.sources.length) sources.append(el('p', '本次生成没有保存证据。', 'panel-note'));
    for (const source of record.sources) {
      const block = el('section', '', 'ledger-source');
      block.append(el('h4', `${source.citation == null ? '未记录编号' : `[${source.citation}]`} ${source.section_path || source.category || '未记录章节'}`),
        el('div', source.answer || '', 'ledger-source-text'));
      sources.append(block);
    }
    target.append(sources);
  }
  function caseCard(record) {
    const item = el('details', '', 'ledger-item ledger-case');
    const summary = el('summary'); caseSummary(record, summary);
    const body = el('div', '', 'ledger-body');
    let loaded = false, loading = false;
    async function loadDetail() {
      if (loaded || loading || !item.open) return;
      loading = true; body.replaceChildren(el('p', '正在读取历史答案与证据…', 'panel-note'));
      try {
        const data = await api(path(record));
        if (!item.isConnected) return;
        detailBody(data, body, summary); loaded = true;
      } catch (error) {
        const retry = el('button', '重试读取'); retry.type = 'button';
        retry.addEventListener('click', loadDetail);
        body.replaceChildren(el('p', `读取失败：${error.message}`, 'error'), retry);
      } finally { loading = false; }
    }
    item.addEventListener('toggle', loadDetail);
    item.append(summary, body); return item;
  }
  async function loadList(replace = false) {
    const id = ++version;
    const runId = $('ledger-scope').value === 'current' ? selectedRun : '';
    if ($('ledger-scope').value === 'current' && !runId) {
      $('ledger').replaceChildren(el('p', '尚无运行记录，可切换到全部历史查看。', 'panel-note'));
      $('ledger-total').textContent = ''; $('ledger-counts').textContent = '';
      $('ledger-page').textContent = '第 1 页'; $('ledger-prev').disabled = $('ledger-next').disabled = true;
      return;
    }
    const params = new URLSearchParams({status: $('ledger-status').value, page});
    if (runId) params.set('run_id', runId);
    try {
      const data = await api('/ledger?' + params);
      if (id !== version) return;
      const keep = !replace && (saving > 0 || drafts.size > 0 || $('ledger').querySelector('.ledger-case[open]'));
      $('ledger-total').textContent = `符合筛选 ${data.total} 个个案`;
      $('ledger-counts').textContent = `涉及题目数 ${data.scope_total} · 裁判标记陈述数 ${data.counts.all} · 人工确认编造数 ${data.counts.confirmed} · 待审阅 ${data.counts.pending} · 裁判误判 ${data.counts.false_positive} · 暂无法判断 ${data.counts.uncertain}`;
      if (keep) {
        if (listData && JSON.stringify(listData.items) !== JSON.stringify(data.items)) message('审阅进度或筛选结果已变化。点击“刷新列表”查看，未保存的修改会保留。');
        return;
      }
      if (page > Math.max(data.pages, 1)) { page = Math.max(data.pages, 1); return loadList(true); }
      listData = data;
      $('ledger').replaceChildren(...(data.items.length ? data.items.map(caseCard) : [el('p', data.scope_total ? '没有符合当前筛选的个案。可切换审阅状态查看。' : '暂无裁判标记的无依据陈述。', 'ledger-empty')]));
      $('ledger-page').textContent = `第 ${page} / ${Math.max(data.pages, 1)} 页 · 每页 20 个个案`;
      $('ledger-prev').disabled = page <= 1; $('ledger-next').disabled = page >= data.pages;
      message('');
    } catch (error) {
      if (id === version) message(`台账读取失败：${error.message}。可点击“刷新列表”重试。`, true);
    }
  }
  for (const name of ['ledger-scope', 'ledger-status']) $(name).addEventListener('change', () => { page = 1; void loadList(true); });
  $('ledger-refresh').addEventListener('click', () => void loadList(true));
  $('ledger-prev').addEventListener('click', () => { page--; void loadList(true); });
  $('ledger-next').addEventListener('click', () => { page++; void loadList(true); });
  document.addEventListener('rag-eval:updated', event => {
    const changed = selectedRun !== event.detail.runId;
    selectedRun = event.detail.runId;
    if (changed && $('ledger-scope').value === 'current') { page = 1; void loadList(true); }
    else void loadList(false);
  });
  const timer = setInterval(() => void loadList(false), 15000);
  window.addEventListener('pagehide', () => clearInterval(timer));
  void loadList(true);
})();
