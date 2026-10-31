# 实施计划：评估报告运行自动进入回答质量趋势

规格见 [SPEC.md](../SPEC.md)。任务清单见 [todo.md](todo.md)。

## 概述

把 `scripts/ch09.py` 中 `persist_eval` 的指标汇总和写入逻辑移到 `app/rag_eval/trend.py`，由 `EvaluationManager.execute` 在运行完成后调用。这样网页、`eval-flywheel` 作业和续跑都走同一条写入路径。再加一个 `eval-trend-backfill` 子命令，把 `runs.sqlite` 里合格的历史运行写入 `eval_runs`。评估报告页的全部题目入口省略题号筛选，观测页和工作台沿用现有趋势展示。

## 依赖关系

```mermaid
graph TD
    T1["任务 1：trend.py 汇总与写入"] --> T2["任务 2：管理器完成时写入"]
    T1 --> T3["任务 3：历史补写命令"]
    T2 --> T4["任务 4：文档更新"]
    T3 --> T4
    T4 --> T5["任务 5：全量测试与页面验收"]
```

任务 2 和任务 3 都只依赖任务 1，但两者都修改 `scripts/ch09.py`，所以按顺序执行。

## 架构决定

- **写入入口放在管理器里**。网页运行由 `EvaluationManager._launch` 在后台线程里执行，`eval-flywheel` 作业和续跑也调用同一个 `execute`。在 `execute` 末尾写入，三条路径都能覆盖，也不用在接口层另外加钩子。
- **写入放在原有 `try/except/finally` 之后**。`finally` 先保存运行状态和 `report.md`，然后才写 `eval_runs`。写入失败时异常直接抛出，运行状态保持 `completed`，不会被原有 `except` 改写成 `interrupted`。网页线程里的异常由 Python 线程输出完整堆栈；命令行里的异常让命令以非零状态退出。
- **收录判断集中在一个函数里**。`trend.eligible` 根据新记录的 `scope` 或旧记录与对应版本完整题集的题号集合判断范围。实时写入和补写共用这个函数。
- **`scope` 和 `triggered_by` 在 `create` 时写入运行记录**。`scope` 由是否传了 `ids` 或 `buckets` 决定；`triggered_by` 是 `create` 的参数，默认 `手动`，`eval-flywheel` 作业传入命令行参数。网页请求体不开放这个字段。
- **去重和插入在同一个数据库会话里完成**。沿用 `persist_eval` 现有的按 `metrics.run_id` 查重方式。同一运行不会被两个进程同时执行（评估文件锁保证），补写命令也持有同一把锁。
- **`created_at` 取运行的 `updated_at`**。管理器在保存最终状态时会刷新 `updated_at`，转成不带时区的 UTC 后写入，与 `app/db/models.py` 中 `utc_now` 的存储口径一致。
- **`eval-flywheel` 的 `evaluate` 只负责输出趋势比较报告**。运行不合格时，仍然抛出「评估未完整成功，不写趋势成功记录」，保持现有行为。

## 任务列表

### 第一阶段：写入逻辑

- [x] 任务 1：把指标汇总和写入移入 `app/rag_eval/trend.py`

### 检查点：写入逻辑

- [ ] `uv run pytest -q tests/test_ch09_flywheel.py tests/test_eval_trend.py` 通过
- [ ] `eval-flywheel` 作业的现有行为不变

### 第二阶段：两条写入路径

- [x] 任务 2：管理器在运行完成时写入 `eval_runs`
- [x] 任务 3：历史补写命令 `eval-trend-backfill`

### 检查点：写入路径

- [ ] `uv run pytest -q tests/test_rag_generation.py tests/test_rag_eval.py tests/test_ch09_flywheel.py tests/test_eval_trend.py` 通过
- [ ] 本机数据执行补写后，`eval_runs` 新增 `1b38fc31` 一行，已有 4 行不变
- [ ] 与用户确认补写结果，再继续

### 第三阶段：文档与验收

- [x] 任务 4：更新文档中关于评估趋势来源的描述
- [x] 任务 5：全量测试和观测页验收

### 检查点：完成

- [ ] SPEC.md 的 7 条验收标准全部满足
- [x] `uv run pytest -q` 全部通过
- [x] `git diff --check` 无输出

## 风险与对策

| 风险 | 影响 | 对策 |
|------|------|------|
| 后台线程里写入失败，网页上看不到报错 | 中 | 运行状态和报告已先保存；异常带堆栈输出到应用日志；补写命令可以补入这一轮 |
| 旧运行的完整性无法从 `scope` 判断 | 中 | 使用对应版本完整题集核对题号；缺少题集时跳过 |
| `eval-flywheel` 和管理器都尝试写入同一轮 | 低 | 写入只发生在管理器里，`evaluate` 不再写；按 `run_id` 查重作为第二道保护 |
| 补写命令写入用户的 MySQL | 中 | 只新增行，不修改或删除已有行；执行前先列出将写入的运行 ID |
| `updated_at` 在运行完成后又被其他操作刷新 | 低 | 完成后只有续跑会改写运行记录，而续跑对已全部完成的运行会直接拒绝 |

## 待确认问题

无。
