# 任务清单：评估报告运行自动进入回答质量趋势

计划见 [plan.md](plan.md)，规格见 [SPEC.md](../SPEC.md)。

## 任务 1：把指标汇总和写入移入 `app/rag_eval/trend.py`

**说明：** 新建 `app/rag_eval/trend.py`，包含三个函数。`eligible` 判断运行是否收录；`metrics` 从运行和存储计算指标 JSON，口径与现有 `persist_eval` 相同；`persist` 按 `run_id` 查重，然后写入 `eval_runs`，`created_at` 取运行的 `updated_at`。删除 `scripts/ch09.py` 中的 `persist_eval`，`evaluate` 改为调用 `trend.persist`，然后读取最近 10 行输出比较报告。

**验收标准：**
- [ ] 指标 JSON 的键名和取值与改动前的 `persist_eval` 一致
- [ ] 运行不合格时抛出 `ValueError("评估未完整成功，不写趋势成功记录")`
- [ ] 同一 `run_id` 重复调用只写一行，`created_at` 等于运行完成时间

**验证：**
- [ ] `uv run pytest -q tests/test_ch09_flywheel.py tests/test_eval_trend.py`
- [ ] 把 `test_two_eval_runs_persist_once_each_and_keep_missing_scores` 改为调用 `trend.persist`，原有断言保留
- [ ] 新测试覆盖 `eligible`：子集、仅检索、`completed_with_errors`、`paused`、没有 `scope` 的全量旧记录、没有 `scope` 的子集旧记录

**依赖：** 无

**可能修改的文件：**
- `app/rag_eval/trend.py`（新增）
- `scripts/ch09.py`
- `tests/test_ch09_flywheel.py`
- `tests/test_eval_trend.py`（新增）

**规模：** 中

## 任务 2：管理器在运行完成时写入 `eval_runs`

**说明：** `EvaluationManager.create` 新增 `triggered_by` 参数（默认 `手动`），在运行记录中写入 `scope`（不传 `ids` 和 `buckets` 时为 `full`，否则为 `subset`）和 `triggered_by`。`execute` 在原有 `try/except/finally` 之后，判断运行合格时调用 `trend.persist`。`scripts/ch09.py` 的 `evaluate` 不再自己写入，创建运行时传入 `triggered_by`，执行完后只读取 `eval_runs` 输出比较报告；运行不合格时仍然报错。原项目口径的 `OriginalEvaluationManager` 有自己的 `execute`，不受影响。

**验收标准：**
- [ ] 全量端到端运行完成后，`eval_runs` 新增一行，`metrics.run_id` 等于运行 ID，`triggered_by` 正确
- [ ] 子集、仅检索、带失败、被停止的运行不新增行；暂停后续跑并完整成功的运行只写一行
- [ ] 写入 `eval_runs` 抛出异常时，`runs.sqlite` 中的运行状态仍为 `completed`，`report.md` 已生成，异常继续向外抛出

**验证：**
- [ ] `uv run pytest -q tests/test_rag_generation.py tests/test_rag_eval.py tests/test_eval_trend.py tests/test_ch09_flywheel.py`
- [ ] 测试按 `test_end_to_end_manager_report_export_and_resume` 的方式真实执行 `EvaluationManager.execute`，使用临时 SQLite 数据库和项目已有的假模型
- [ ] 写入失败的测试：数据库指向一个不存在 `eval_runs` 表的临时 SQLite 文件，断言异常抛出且运行状态为 `completed`

**依赖：** 任务 1

**可能修改的文件：**
- `app/rag_eval/manager.py`
- `app/web/rag-eval.js`、`app/web/rag-eval.html`
- `scripts/ch09.py`
- `tests/test_eval_trend.py`

**规模：** 中

## 任务 3：历史补写命令 `eval-trend-backfill`

**说明：** 在 `trend.py` 中新增 `backfill(manager, database)`：持有评估文件锁，读取 `runs.sqlite` 中全部运行，按 `eligible` 筛选，按 `updated_at` 升序逐个调用 `persist`，返回新写入的运行 ID 列表。`scripts/ch09.py` 新增 `eval-trend-backfill` 子命令，输出将写入和已跳过的运行 ID。这个命令不加入观测页的网页作业白名单。

**验收标准：**
- [ ] 只写入合格的历史运行，`created_at` 等于各运行的完成时间
- [ ] 已在 `eval_runs` 中的运行跳过；重复执行不新增行
- [ ] 当前本机数据执行后只新增 `1b38fc31…`，`created_at` 为 2026-10-29 10:52:45

**验证：**
- [ ] `uv run pytest -q tests/test_eval_trend.py`：在临时 `runs.sqlite` 中构造合格、子集、仅检索、带失败、已写入这几类运行
- [ ] `uv run python -m scripts.ch09 eval-trend-backfill` 执行两次，第二次输出没有新写入
- [ ] 查询 `eval_runs`，确认新增一行、已有 4 行的 `id`、`created_at` 和 `metrics` 不变

**依赖：** 任务 1

**可能修改的文件：**
- `app/rag_eval/trend.py`
- `scripts/ch09.py`
- `tests/test_eval_trend.py`

**规模：** 小

## 检查点：写入路径

- [ ] `uv run pytest -q tests/test_rag_generation.py tests/test_rag_eval.py tests/test_ch09_flywheel.py tests/test_eval_trend.py` 通过
- [ ] 本机补写结果与任务 3 的验收标准一致
- [ ] 与用户确认后再继续

## 任务 4：更新文档中关于评估趋势来源的描述

**说明：** 把文档中「网页运行不写 `eval_runs`」「观测页趋势依赖 `eval-flywheel` 另跑一轮」等描述改为新的收录规则，并写明补写命令。涉及 `docs/产品需求文档.md` 第 768、797、902、908、1349、1640 行附近，`docs/运行指南.md` 第 537 行附近，`docs/API参考.md` 中 `eval_runs` 一行，以及 `docs/adr/0008-observability-and-flywheel.md` 中评估趋势的说明。按全局规则，文档直接写成最终状态，不保留旧描述。

**验收标准：**
- [ ] `rg -n "网页运行不写|不是网页运行的一部分|另跑一轮" docs` 没有结果
- [ ] 运行指南写明收录条件和 `uv run python -m scripts.ch09 eval-trend-backfill`
- [ ] 文档中的命令可以执行，链接可以打开

**验证：**
- [ ] `git diff --check`
- [ ] 执行文档中新增的命令

**依赖：** 任务 2、任务 3

**可能修改的文件：**
- `docs/产品需求文档.md`
- `docs/运行指南.md`
- `docs/API参考.md`
- `docs/adr/0008-observability-and-flywheel.md`

**规模：** 中

## 任务 5：全量测试和观测页验收

**说明：** 运行全量测试。打开 `/observability`，确认最新轮次是 `1b38fc31`，报告链接指向该运行，轮次按完成时间排序。

**验收标准：**
- [x] `uv run pytest -q` 全部通过
- [ ] `/api/observability/overview` 的 `evaluation.runs[0].metrics.run_id` 以 `1b38fc31` 开头，各行按 `created_at` 倒序
- [ ] `/observability` 的「最近轮次」表格第一行的报告链接指向 `1b38fc31…`

**验证：**
- [ ] `uv run pytest -q`
- [ ] 用 `preview_start` 启动应用，用 `read_page` 和 `read_network_requests` 确认页面内容和接口响应，截图一张作为证据

**依赖：** 任务 4

**可能修改的文件：** 无（只做验证）

**规模：** 小

## 检查点：完成

- [ ] SPEC.md 的 7 条验收标准全部满足
- [x] `uv run pytest -q` 全部通过
- [ ] `git diff --check` 无输出
- [ ] 交给用户审阅
