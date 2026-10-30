// 观测与成本页：三块各回答一个问题——token 都用在哪、回答质量怎么样、置信度校准。
(() => {
  const root = document.querySelector('#content');
  const lead = document.querySelector('#obs-lead');
  const SVG = 'http://www.w3.org/2000/svg';
  const fmt = new Intl.NumberFormat('zh-CN');
  let timer;
  const redraws = [];

  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === 'class') n.className = v; else if (k === 'text') n.textContent = v; else n.setAttribute(k, v);
    }
    n.append(...kids.filter((k) => k != null && k !== false));
    return n;
  };
  const svg = (tag, attrs = {}) => {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };
  const pct = (v, digits = 1) => (v == null ? '—' : `${(v * 100).toFixed(digits)}%`);
  const stamp = (v) => {
    if (!v) return '—';
    const d = new Date(/[Zz]|[+-]\d\d:\d\d$/.test(v) ? v : `${v}Z`);
    return d.toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false, month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' });
  };

  async function api(url, body) {
    const r = await fetch(url, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const v = await r.json();
    if (!r.ok) throw Error(Array.isArray(v.detail) ? v.detail.map((d) => d.msg).join('；') : v.detail || '请求失败');
    return v;
  }

  // 每块的标题行：问题式标题 + 一句结论 + 重跑按钮与作业状态
  function panel(id, title, job, state, costly, note) {
    const run = el('button', { type: 'button', class: 'btn-secondary', text: state?.running ? '运行中…' : '重跑' });
    run.disabled = !!state?.running;
    run.setAttribute('aria-label', `重跑：${title}`);
    run.onclick = async () => {
      if (costly && !confirm('此任务会调用真实模型并产生费用，确认运行？')) return;
      run.disabled = true;
      try { await api(`/api/observability/jobs/${job}`, { confirmed: true }); await load(); } catch (e) { alert(e.message); run.disabled = false; }
    };
    const finding = el('p', { class: 'obs-finding' });
    const head = el('header', { class: 'obs-head' }, el('div', {}, el('h2', { id, text: title }), note, finding), run);
    const section = el('section', { class: 'obs-panel', 'aria-labelledby': id }, head);
    if (state && !state.running) {
      const ok = state.status === 'completed';
      const logs = el('details', { class: 'obs-logs' }, el('summary', { text: ok ? '上次重跑完成 · 查看日志' : '上次重跑失败 · 查看日志' }), el('pre', { text: state.logs.join('\n') || '（无输出）' }));
      if (!ok) logs.classList.add('is-failed');
      section.append(logs);
    } else if (state?.running) {
      section.append(el('details', { class: 'obs-logs', open: '' }, el('summary', { text: '正在运行 · 日志' }), el('pre', { text: state.logs.join('\n') || '启动中…' })));
    }
    return { section, finding };
  }

  const empty = (text) => el('p', { class: 'obs-empty', text });

  // ── 1. 用量 ─────────────────────────────────────────────
  function costPanel(block, state) {
    const { section, finding } = panel('obs-cost', 'token 都用在哪', 'cost-report', state, false);
    if (block.error) { section.append(el('p', { class: 'error', text: block.error })); return section; }
    const data = block.data, rows = data?.rows || [];
    if (!rows.length) { finding.textContent = '还没有用量数据。先在售后对话里聊几轮，等 Langfuse 收到 trace 后点重跑。'; return section; }
    const total = rows.reduce((s, r) => s + r.total_tokens, 0);
    const requests = rows.reduce((s, r) => s + r.requests, 0);
    const missing = rows.reduce((s, r) => s + r.missing_usage, 0);
    const top = rows[0];
    const priciest = [...rows].sort((a, b) => b.average_tokens - a.average_tokens)[0];
    finding.textContent = `${top.intent}占 ${pct(top.share, 0)} 的用量；单次最贵的是${priciest.intent}，平均 ${fmt.format(Math.round(priciest.average_tokens))} token。`;

    const figures = el('div', { class: 'obs-figures' },
      el('div', { class: 'obs-figure is-lead' }, el('span', { class: 'obs-label', text: `近 ${data.days} 天总 token` }), el('strong', { text: fmt.format(total) })),
      el('div', { class: 'obs-figure' }, el('span', { class: 'obs-label', text: '请求数' }), el('strong', { text: fmt.format(requests) })),
      el('div', { class: 'obs-figure' }, el('span', { class: 'obs-label', text: '平均每次' }), el('strong', { text: fmt.format(Math.round(total / requests)) }, el('small', { text: ' token' }))));
    if (missing) figures.append(el('div', { class: 'obs-figure' }, el('span', { class: 'obs-label', text: '缺用量调用' }), el('strong', { class: 'is-bad', text: fmt.format(missing) })));

    // 一条 100% 堆叠条看占比，下面的表每行带同色条看排名
    const stack = el('div', { class: 'obs-stack', role: 'img', 'aria-label': rows.map((r) => `${r.intent} ${pct(r.share)}`).join('，') });
    rows.forEach((r, i) => stack.append(el('span', { style: `flex:${r.total_tokens};--tone:${tone(i)}`, title: `${r.intent} ${pct(r.share)}` })));
    const max = Math.max(...rows.map((r) => r.total_tokens));
    const table = el('table', { class: 'obs-table' },
      el('thead', {}, el('tr', {}, ...['意图', '总 token', '请求数', '平均每次', '占比'].map((h, i) => el('th', { text: h, class: i ? 'num' : null })))),
      el('tbody', {}, ...rows.map((r, i) => el('tr', {},
        el('td', {}, el('span', { class: 'obs-swatch', style: `--tone:${tone(i)}` }), r.intent, r.missing_usage ? el('span', { class: 'pill is-warning', text: `${r.missing_usage} 次缺用量` }) : null),
        el('td', { class: 'num obs-barcell' }, el('span', { class: 'obs-rowbar', style: `width:${(r.total_tokens / max) * 100}%;--tone:${tone(i)}` }), el('span', { text: fmt.format(r.total_tokens) })),
        el('td', { class: 'num', text: fmt.format(r.requests) }),
        el('td', { class: `num${r === priciest ? ' is-strong' : ''}`, text: fmt.format(Math.round(r.average_tokens)) }),
        el('td', { class: 'num', text: pct(r.share) })))));
    section.append(el('div', { class: 'obs-split' }, el('div', {}, figures, el('p', { class: 'obs-meta', text: `统计窗口 ${data.days} 天 · 账单生成于 ${stamp(data.generated_at)}` })), el('div', {}, stack, el('div', { class: 'obs-wrap' }, table))));
    return section;
  }
  // 同一主色的深浅四档，排第一的最深
  const tone = (i) => ['var(--accent)', '#4f8270', '#8fb3a5', '#c9dad3'][Math.min(i, 3)];

  // ── 2. 质量 ─────────────────────────────────────────────
  const METRICS = [
    ['recall@5', 'Recall@5', '前 5 条召回里有正确知识的比例'],
    ['mrr', 'MRR', '正确知识平均排得多靠前，1 为总在第一'],
    ['faithfulness', '忠实度', '回答内容都能在召回证据里找到的比例'],
    ['answer_complete', '完整回答率', '答全标注要点的题目比例'],
    ['correct_refusal', '拒答正确率', '该拒答的题确实拒答的比例'],
  ];
  const show = (key, v) => (v == null ? '—' : key === 'mrr' ? v.toFixed(3) : pct(v));
  const comparable = (a, b) => a && b && a.metrics.dataset_fingerprint && a.metrics.strategy && a.metrics.dataset_fingerprint === b.metrics.dataset_fingerprint && a.metrics.strategy === b.metrics.strategy;

  function qualityPanel(block, state) {
    const { section, finding } = panel('obs-quality', '回答质量怎么样', 'eval-flywheel', state, true);
    if (block.error) { section.append(el('p', { class: 'error', text: block.error })); return section; }
    const runs = block.runs || [];
    if (!runs.length) { finding.textContent = '还没有评估轮次。点重跑开始评估（会调用真实模型）。'; return section; }
    const [latest, previous] = runs;
    const version = latest.metrics.dataset_version;
    if (!version || version !== block.dataset_version) {
      section.append(el('p', { class: 'pill is-warning', text: version ? `最新报告题集为 ${version}，与当前题集不同。` : '最新报告未记录题集版本，请查看报告来源。' }));
    }
    const base = comparable(latest, previous) ? previous : null;
    const deltas = METRICS.map(([key, label]) => {
      const now = latest.metrics[key]?.value, old = base?.metrics[key]?.value;
      return { key, label, now, delta: now != null && old != null ? now - old : null };
    });
    const worst = deltas.filter((d) => d.delta != null && d.delta < -0.0005).sort((a, b) => a.delta - b.delta)[0];
    finding.textContent = !base
      ? `最新一轮 #${latest.id} 没有可比的上一轮（评估集或策略不同），只看当前值。`
      : worst
        ? `最新一轮比上一轮：${worst.label}降了 ${worst.key === 'mrr' ? worst.delta.toFixed(3).replace('-', '') : pct(-worst.delta)}，其余指标${deltas.some((d) => d !== worst && d.delta < -0.0005) ? '也有小幅下降' : '持平或上升'}。`
        : '最新一轮各项指标与上一轮持平或更好。';

    let selected = worst?.key || 'recall@5';
    const tabs = el('div', { class: 'obs-tabs', role: 'tablist', 'aria-label': '评估指标' });
    const chartBox = el('div', { class: 'obs-chart', role: 'tabpanel' });
    const caption = el('p', { class: 'obs-meta' });
    const paint = () => {
      tabs.querySelectorAll('[role=tab]').forEach((t) => t.setAttribute('aria-selected', String(t.dataset.key === selected)));
      const [, label, hint] = METRICS.find(([k]) => k === selected);
      caption.textContent = `${label}：${hint}。样本 ${latest.metrics[selected]?.n ?? '—'} 题。`;
      lineChart(chartBox, runs, selected, label);
    };
    for (const d of deltas) {
      const better = d.delta != null && d.delta > 0.0005, worse = d.delta != null && d.delta < -0.0005;
      const deltaText = d.delta == null ? '—' : !better && !worse ? '持平' : `${better ? '↑' : '↓'} ${d.key === 'mrr' ? Math.abs(d.delta).toFixed(3) : pct(Math.abs(d.delta))}`;
      const tab = el('button', { type: 'button', role: 'tab', class: 'obs-tab', 'data-key': d.key },
        el('span', { class: 'obs-label', text: d.label }),
        el('strong', { text: show(d.key, d.now) }),
        el('span', { class: `obs-delta${worse ? ' is-bad' : better ? ' is-good' : ''}`, text: deltaText }));
      tab.onclick = () => { selected = d.key; paint(); };
      tabs.append(tab);
    }
    redraws.push(paint);

    const list = el('table', { class: 'obs-table obs-runs' },
      el('thead', {}, el('tr', {}, ...['轮次 · 完成时间', '题数', '回答模型', '报告'].map((h, i) => el('th', { text: h, class: i === 1 ? 'num' : null })))),
      el('tbody', {}, ...runs.map((r) => {
        const model = r.metrics.config?.llm_model || '—';
        const link = r.metrics.run_id ? el('a', { href: `/api/rag-eval/runs/${encodeURIComponent(r.metrics.run_id)}/export?format=markdown`, text: '下载' }) : '—';
        return el('tr', {}, el('td', { text: `#${r.id} · ${stamp(r.created_at)}` }), el('td', { class: 'num', text: r.dataset_size }), el('td', { class: 'obs-clip', title: `${model}\n知识版本：${r.metrics.knowledge_version || '—'}`, text: model.split('/').at(-1) }), el('td', {}, link));
      })));
    section.append(tabs, el('div', { class: 'obs-split is-wide' }, el('div', {}, chartBox, caption), el('div', {}, el('h3', { text: '最近轮次' }), el('div', { class: 'obs-wrap' }, list))));
    requestAnimationFrame(paint);
    return section;
  }

  // 折线：只连同一评估集和策略的相邻轮次；纵轴取整齐的刻度，顶端不低于数据
  function lineChart(box, runs, key, label) {
    box.replaceChildren();
    const points = [...runs].reverse();
    const values = points.map((r) => r.metrics[key]?.value).filter((v) => v != null).map((v) => v * 100);
    if (!values.length) { box.append(empty('这项指标还没有数值。')); return; }
    const W = Math.max(280, box.clientWidth), H = 200, L = 44, R = 16, T = 16, B = 30;
    const lo = Math.min(...values), hi = Math.max(...values);
    let step = [0.5, 1, 2, 2.5, 5, 10, 20, 25].find((s) => (Math.ceil(hi / s) * s - Math.floor((lo - s * 0.5) / s) * s) / s <= 5) || 25;
    const top = Math.min(100, Math.ceil(hi / step) * step) || step;
    const bottom = Math.max(0, Math.floor((lo - step * 0.5) / step) * step);
    const y = (v) => T + (H - T - B) * (1 - (v - bottom) / (top - bottom || 1));
    const x = (i) => (points.length === 1 ? (L + W - R) / 2 : L + 8 + (i * (W - L - R - 16)) / (points.length - 1));
    const chart = svg('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': `${label}趋势，${points.map((r) => `${stamp(r.created_at)} ${show(key, r.metrics[key]?.value)}`).join('，')}` });
    for (let v = bottom; v <= top + 1e-9; v += step) {
      chart.append(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === bottom ? 'base' : 'grid' }));
      const t = svg('text', { x: L - 8, y: y(v) + 4, 'text-anchor': 'end' });
      t.textContent = key === 'mrr' ? (v / 100).toFixed(2) : `${+v.toFixed(1)}%`;
      chart.append(t);
    }
    let path = '';
    points.forEach((r, i) => {
      const v = r.metrics[key]?.value;
      if (v == null) return;
      const join = i > 0 && comparable(points[i - 1], r) && points[i - 1].metrics[key]?.value != null;
      path += `${join ? 'L' : 'M'}${x(i)},${y(v * 100)}`;
      if (i > 0 && !join) {
        const m = svg('text', { x: x(i), y: T - 4, 'text-anchor': 'middle', class: 'note' });
        m.textContent = '评估集变更';
        chart.append(svg('line', { x1: x(i), x2: x(i), y1: T, y2: H - B, class: 'ref' }), m);
      }
    });
    chart.append(svg('path', { d: path, class: 'series' }));
    const every = Math.max(1, Math.ceil(points.length / Math.max(2, Math.floor(W / 110)))); // 窄屏少放几个标签，免得叠在一起
    points.forEach((r, i) => {
      const v = r.metrics[key]?.value;
      if (v != null) {
        const dot = svg('circle', { cx: x(i), cy: y(v * 100), r: i === points.length - 1 ? 4 : 3, class: i === points.length - 1 ? 'dot is-last' : 'dot' });
        const tip = svg('title'); tip.textContent = `#${r.id} · ${stamp(r.created_at)} · ${show(key, v)}`; dot.append(tip);
        chart.append(dot);
      }
      if (i % every === 0 || i === points.length - 1) {
        const t = svg('text', { x: x(i), y: H - 8, 'text-anchor': points.length === 1 ? 'middle' : i === 0 ? 'start' : i === points.length - 1 ? 'end' : 'middle' });
        t.textContent = `#${r.id} ${stamp(r.created_at)}`;
        chart.append(t);
      }
    });
    box.append(chart);
  }

  // ── 3. 证据闸 ───────────────────────────────────────────
  function gatePanel(block, state) {
    const note = el('div', { class: 'obs-note' },
      el('p', { text: '知识问答会先检查证据。达到阈值后还需核对是否足够；低于阈值时，如果部分证据达到检索门槛，也可能只回答有依据的部分。' }),
      el('p', { class: 'obs-formula' }, '置信分 = ', ...[
        'Top1 精排分×0.5', '有效证据数（最多 3 条）÷3×0.2', 'Top1−Top2 分差×0.2', '关键条款×0.1',
      ].flatMap((term, i) => [i ? ' + ' : '', el('span', { class: 'obs-term', text: term })])));
    const { section, finding } = panel('obs-gate', '置信度校准', 'calibrate-confidence', state, true, note);
    if (block.error) { section.append(el('p', { class: 'error', text: block.error })); return section; }
    const data = block.data;
    if (!data) { finding.textContent = '还没有校准报告。请先确认当前题集的标注，再重跑校准。'; return section; }
    const threshold = data.recommended_threshold, active = block.active_threshold;
    const live = active != null && Math.abs(active - threshold) < 1e-9;
    const oldFormula = !!block.engine_version && !!data.version && data.version !== block.engine_version;
    const oldData = !data.dataset_version || data.dataset_version !== block.dataset_version || data.collection !== block.collection;
    const stale = oldFormula || oldData;
    const samples = data.samples || [];
    const answerable = samples.filter((s) => !s.should_refuse), refuse = samples.filter((s) => s.should_refuse);
    const gateAt = active ?? threshold;
    const blocked = answerable.filter((s) => s.score < gateAt).length, leaked = refuse.filter((s) => s.score >= gateAt).length;
    finding.textContent = `阈值 ${gateAt.toFixed(3)}：${answerable.length} 道可答题放行 ${answerable.length - blocked} 道，${refuse.length} 道应拒题误放 ${leaked} 道。`;

    const status = stale
      ? el('span', { class: 'pill is-warning', text: oldFormula ? '报告为旧算法' : '题集或知识已变化' })
      : live
        ? el('span', { class: 'pill is-positive', text: '推荐值已生效' })
        : el('span', { class: 'pill is-warning', text: active == null ? '还没配置阈值' : '推荐值未生效' });
    if (oldFormula) finding.before(el('p', { class: 'obs-action', text: `这份报告按旧公式（${data.version}）生成。确认标注后重跑校准，才能比较当前结果。` }));
    if (oldData) finding.before(el('p', { class: 'obs-action', text: '这份报告使用的题集或知识集合与当前不同，数字仅供查看历史结果。' }));
    const figures = el('div', { class: 'obs-figures' },
      el('div', { class: 'obs-figure is-lead' }, el('span', { class: 'obs-label', text: '在用阈值' }), el('strong', { text: active == null ? '未配置' : active.toFixed(3) }), status),
      el('div', { class: 'obs-figure' }, el('span', { class: 'obs-label', text: '可答题放行' }), el('strong', { text: pct(answerable.length ? (answerable.length - blocked) / answerable.length : null) })),
      el('div', { class: 'obs-figure' }, el('span', { class: 'obs-label', text: '应拒题误放' }), el('strong', { class: leaked ? 'is-bad' : null, text: pct(refuse.length ? leaked / refuse.length : null) })),
      data.validation ? el('div', { class: 'obs-figure' }, el('span', { class: 'obs-label', text: '验证集判对' }), el('strong', { text: `${data.validation.correct}` }, el('small', { text: ` / ${data.validation.total}` }))) : null);
    const left = el('div', {}, figures);
    if (!live && !stale) left.append(el('p', { class: 'obs-action', text: `把 .env 里的 EVIDENCE_CONFIDENCE_THRESHOLD 改成 ${threshold}，再重启应用。` }));
    left.append(el('p', { class: 'obs-meta', text: `校准 ${samples.length} 题 · ${data.model || '精排模型'} · 生成于 ${stamp(data.generated_at)}` }));

    const chartBox = el('div', { class: 'obs-chart' });
    const legend = el('p', { class: 'obs-legend' },
      el('span', { class: 'obs-key is-pass' }), '放行', el('span', { class: 'obs-key is-stop' }), '拦下', el('span', { class: 'obs-key is-wrong' }), '判错');
    const scan = el('details', { class: 'obs-scan' }, el('summary', { text: `完整阈值扫描（${data.curve.length} 个候选）` }),
      el('div', { class: 'obs-scroll' }, el('table', { class: 'obs-table' },
        el('thead', {}, el('tr', {}, ...['候选阈值', '可答放行率', '应拒误放率', 'Youden J'].map((h, i) => el('th', { text: h, class: i ? 'num' : null })))),
        el('tbody', {}, ...data.curve.map((r) => el('tr', { class: Math.abs(r.threshold - threshold) < 1e-9 ? 'is-picked' : null },
          el('td', { text: r.threshold.toFixed(4) }), el('td', { class: 'num', text: pct(r.true_positive_rate) }), el('td', { class: 'num', text: pct(r.false_positive_rate) }), el('td', { class: 'num', text: r.youden_j.toFixed(3) })))))));
    const paint = () => stripChart(chartBox, [['可答题', answerable, false], ['应拒题', refuse, true]], gateAt);
    redraws.push(paint);
    section.append(el('div', { class: 'obs-split' }, left, el('div', {}, el('h3', { text: '每题的证据分' }), chartBox, legend, scan)));
    requestAnimationFrame(paint);
    return section;
  }

  // 点阵：每题一个点，横轴是证据分，竖虚线是阈值；放错一侧的点标红
  function stripChart(box, groups, gateAt) {
    box.replaceChildren();
    const W = Math.max(280, box.clientWidth), L = 56, R = 12, row = 64, T = 22, H = T + row * groups.length + 26;
    const x = (v) => L + (W - L - R) * Math.min(1, Math.max(0, v));
    const chart = svg('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': `证据分分布，阈值 ${gateAt.toFixed(3)}` });
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      chart.append(svg('line', { x1: x(v), x2: x(v), y1: T, y2: H - 26, class: 'grid' }));
      const t = svg('text', { x: x(v), y: H - 8, 'text-anchor': v === 0 ? 'start' : v === 1 ? 'end' : 'middle' }); t.textContent = v.toFixed(2); chart.append(t);
    }
    groups.forEach(([name, list, shouldRefuse], g) => {
      const mid = T + row * g + row / 2;
      const t = svg('text', { x: 0, y: mid + 4 }); t.textContent = name; chart.append(t);
      list.forEach((s, i) => {
        const pass = s.score >= gateAt, wrong = pass === shouldRefuse;
        const jitter = (((i * 2654435761) >>> 0) % 1000) / 1000 - 0.5; // 固定伪随机，刷新不跳
        const dot = svg('circle', { cx: x(s.score), cy: mid + jitter * (row - 18), r: 3.2, class: wrong ? 'pt is-wrong' : pass ? 'pt is-pass' : 'pt is-stop' });
        const tip = svg('title'); tip.textContent = `${s.id} · 证据分 ${s.score.toFixed(3)} · ${pass ? '放行' : '拦下'}${wrong ? '（判错）' : ''}`; dot.append(tip);
        chart.append(dot);
      });
    });
    const gx = x(gateAt), label = svg('text', { x: gx + 6, y: T - 8, class: 'note' });
    label.textContent = `阈值 ${gateAt.toFixed(3)}`;
    chart.append(svg('line', { x1: gx, x2: gx, y1: T - 4, y2: H - 26, class: 'ref' }), label);
    box.append(chart);
  }

  async function load() {
    clearTimeout(timer);
    try {
      const d = await api('/api/observability/overview');
      redraws.length = 0;
      root.replaceChildren(
        costPanel(d.cost, d.jobs['cost-report']),
        qualityPanel(d.evaluation, d.jobs['eval-flywheel']),
        gatePanel(d.confidence, d.jobs['calibrate-confidence']));
      const rows = d.cost.data?.rows || [], run = d.evaluation.runs?.[0];
      const parts = [];
      if (rows.length) parts.push(`近 ${d.cost.data.days} 天 ${fmt.format(rows.reduce((s, r) => s + r.requests, 0))} 次请求用了 ${fmt.format(rows.reduce((s, r) => s + r.total_tokens, 0))} token`);
      if (run) parts.push(`最新评估${run.metrics.dataset_version ? `（${run.metrics.dataset_version}）` : '（题集版本未记录）'} Recall@5 ${show('recall@5', run.metrics['recall@5']?.value)}、忠实度 ${show('faithfulness', run.metrics.faithfulness?.value)}`);
      lead.textContent = parts.length ? `${parts.join('；')}。` : '还没有任何报表。先聊天积累 trace，再逐块点重跑。';
      if (Object.values(d.jobs).some((j) => j.running)) timer = setTimeout(load, 1800);
    } catch (e) {
      const retry = el('button', { type: 'button', class: 'btn-secondary', text: '重试' });
      retry.onclick = load;
      root.replaceChildren(el('p', { class: 'error', text: e.message }), retry);
    }
  }

  let resizeTimer;
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => redraws.forEach((f) => f()), 120); });
  load();
})();
