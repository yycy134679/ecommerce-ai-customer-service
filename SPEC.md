# 规格：评估报告运行自动进入回答质量趋势

## 目标

「观测与成本」页（`/observability`）的「回答质量怎么样」面板读取 MySQL `eval_runs`。目前只有 `scripts.ch09 eval-flywheel` 作业会写这张表，在「评估报告」页（`/rag-eval`）运行的评估只写 `data/rag-eval/runs.sqlite` 和报告文件。所以在评估报告页跑完新的评估后，观测页的趋势不会更新。

改动后，任何入口（网页、`eval-flywheel` 作业、命令行）完成的评估运行，只要符合收录条件，都在完成时写入 `eval_runs`，观测页刷新后就能看到新的趋势点。另外提供一次性补写命令，把已完成、但还没进入趋势的历史运行写入 `eval_runs`。

### 收录条件

一轮运行同时满足以下条件，才写入 `eval_runs`：

1. `mode == "end_to_end"`。只跑检索的运行没有忠实度、完整回答率、拒答正确率，不收录。
2. `status == "completed"`，并且 `failed == 0`、`generation_failed == 0`。暂停、中断和 `completed_with_errors` 的运行只留在评估报告页。
3. 题目是全量题集：
   - 新运行在创建时记录 `scope`。不传 `ids` 和 `buckets` 时为 `"full"`；只要传了任意一项，就为 `"subset"`，即使选中的题恰好是全部题目也一样。
   - 没有 `scope` 字段的历史运行，要求 `case_ids` 与该版本保留的完整题集题号一致；当前题集和 `evaluations/pet300` 提供可核实的题号。缺少对应题集的版本跳过。
4. `eval_runs` 中还没有 `metrics.run_id` 等于该运行 ID 的行。

原项目口径的运行（`data/rag-eval-original`，`mode == "original_caliber"`）不收录。

### 写入内容

沿用 `scripts/ch09.py` 中 `persist_eval` 的指标口径，不改变 `metrics` JSON 的键名和含义：`recall@5`、`recall@10`、`mrr` 取 `hybrid_rerank` 策略，生成指标来自 `generation_report`，并保留 `run_id`、`strategy`、`dataset_version`、`dataset_fingerprint`、`knowledge_version`、`config`。

- `created_at` 取运行的完成时间（运行记录的 `updated_at`，转为不带时区的 UTC），实时写入和补写使用同一口径，趋势按真实完成先后排序。
- `triggered_by`：网页运行写 `手动`；`eval-flywheel` 作业按 `--triggered-by` 写入。新运行在创建时把它记入运行记录；历史运行补写时写 `手动`。
- `dataset_size` 为该运行题数。

### 验收标准

1. 在 `/rag-eval` 选择「检索 + 生成评估」、不筛选题目，运行完成且无失败后，刷新 `/observability`，最新轮次是这次运行，「最近轮次」表格的报告链接指向该运行 ID。
2. 按分桶或勾选题目运行、只跑检索、运行出现失败或被停止，这些情况都不新增 `eval_runs` 行。
3. 暂停后续跑并完整成功的全量端到端运行，在续跑完成时写入，只写一行。
4. `eval-flywheel` 作业照常可用，每轮只写一行，不会因为管理器和作业都尝试写入而重复。
5. 补写命令执行后，当前数据下 `1b38fc31…` 进入 `eval_runs`，`created_at` 为 2026-10-29 10:52:45；已有的 4 行保持不变；24 题、4 题、9 题的子集运行和 `completed_with_errors` 运行不写入。再次执行补写命令不新增行。
6. `/api/observability/overview` 返回的 `evaluation.runs` 按 `created_at` 倒序排列，补写的历史行排在正确位置。
7. 写入 `eval_runs` 失败时（例如 MySQL 未启动），运行在 `runs.sqlite` 中的状态保持 `completed`，报告照常生成，异常带原始堆栈输出，不被捕获。数据库恢复后执行补写命令可以写入这一轮。

## 使用的技术

沿用现有依赖，不新增依赖：Python 3.12、FastAPI、SQLAlchemy（MySQL `eval_runs`）、sqlite3（`runs.sqlite`）、零构建前端。

## 命令

```bash
uv run pytest -q
uv run pytest -q tests/test_rag_generation.py tests/test_ch09_flywheel.py tests/test_eval_trend.py
uv run python -m scripts.ch09 eval-trend-backfill
uv run python -m scripts.ch09 eval-flywheel --triggered-by 手动
uv run uvicorn app.main:app --reload --reload-include '.env' --port 8000
```

补写命令读取 `runs.sqlite`、当前评估题集和保留的历史评估题集，写 MySQL，不调用模型，不加入观测页的网页作业白名单。

## 项目结构

- `app/rag_eval/trend.py`（新增）：收录条件判断、指标汇总（从 `scripts/ch09.py` 的 `persist_eval` 移入）、按 `run_id` 去重写入 `eval_runs`、历史补写。
- `app/rag_eval/manager.py`：`create` 记录 `scope` 和 `triggered_by`；`execute` 在 `finally` 中保存运行和报告之后，再调用 `trend.py` 的写入函数；写入放在原有 `try` 之外，写入失败不会被改写成 `interrupted`。网页线程中的异常由线程输出完整堆栈，命令行中的异常让命令以非零状态退出。同一运行不会被两个进程同时执行，查重和插入在同一个数据库事务里完成，重复调用只写一行。
- `app/api/rag_eval_routes.py`：网页创建运行时 `triggered_by` 固定为 `手动`，请求体不开放此字段。
- `scripts/ch09.py`：`evaluate` 改为依赖管理器在完成时写入，只负责输出趋势比较报告；`persist_eval` 移走；新增 `eval-trend-backfill` 子命令。
- `app/api/flywheel_routes.py`：查询保持 `created_at` 倒序、取最近 10 行。
- `tests/test_eval_trend.py`（新增）：覆盖收录条件、去重、补写和完成时间。
- 文档：`docs/产品需求文档.md`、`docs/运行指南.md`（评估趋势一节）、`docs/API参考.md`（`eval_runs` 说明）、`docs/adr/0008-observability-and-flywheel.md` 中所有「网页运行不写 eval_runs」「趋势依赖 eval-flywheel 另跑一轮」的描述，改为新的收录规则，同时写明补写命令。

评估报告页运行全部题目时不传 `ids`，按分桶运行时传选中题号。`observability.js` 和 `flywheel.js` 沿用现有趋势展示方式，按 `dataset_fingerprint` 和 `strategy` 判断相邻轮次是否可比。

## 代码风格

沿用 `app/rag_eval` 的写法：函数式模块、中文注释、直接抛出异常。例如：

```python
if eligible(run, **context):
    persist(database, storage, run, **context)
```

## 测试策略

- 使用 pytest 和现有的 `make_app` 夹具，数据库用临时 SQLite，模型用项目已有的假模型。用 `tests/test_rag_generation.py` 中端到端管理器测试的构造方式，真实执行 `EvaluationManager.execute`。
- 管理器测试：全量端到端运行完成后写入一行，`metrics.run_id` 正确；子集运行、仅检索运行、带失败的运行、停止的运行都不写入；续跑完成后只写一行。
- 补写测试：在临时 `runs.sqlite` 中构造各类历史运行（包括没有 `scope` 的旧记录），断言只写入合格运行、`created_at` 等于完成时间、重复执行不新增行。
- 接口测试：`/api/observability/overview` 按完成时间倒序返回。
- `test_ch09_flywheel.py` 中现有的 `persist_eval` 测试改为调用 `trend.py` 中的新函数，原有断言保留。
- 实际数据检查：执行补写命令后启动应用，用 `read_page` 确认 `/observability` 的最新轮次和报告链接对应 `1b38fc31`。

## 边界

- 始终遵守：沿用现有指标口径和键名；已有 `eval_runs` 行和历史报告不改写；按 `run_id` 去重；写入失败直接抛出异常。
- 需要先询问：修改 `eval_runs` 表结构或新增迁移；改变观测页图表和文案；执行会调用真实模型的评估（包括 `eval-flywheel`）。
- 禁止：把子集、仅检索或带失败的运行写入趋势；用 mock 替代真实执行路径中的管理器；删除或重写已有的 `runs.sqlite` 记录。

## 待确认问题

无。三项范围决定已确认：只收全量题集运行，不收仅检索运行，补写历史运行并以运行完成时间排序。
