# 知识库录入页开发记录

## 结果

本机新增 `http://127.0.0.1:8000/kb`，用于处理 `knowledge/` 下的知识文档和临时材料：

- 材料清单显示标题、类型、切块数、待补数量和解析错误。
- 材料详情显示原文、全部知识块、章节路径、字数和关键条款标记。
- 支持上传 `.md`、`.txt`，也支持“标题＋类型＋整篇正文”的手工录入。
- 预览只切块，不写文件、不写数据库、不调用嵌入服务。
- 保存后新块为 pending；全库补齐任务在一个应用进程中只运行一个。
- 检索自测显示排名、余弦相似度、阈值判断、原文和章节路径。
- 聊天页提供“打开知识库”，录入页提供“返回对话”。

2026-10-22 完成真实验收。验收结束时，`knowledge/` 保留 6 份材料（原 3 份文档和 3 份验收演示），MySQL 42 个知识块、Milvus 42 个向量，`qa_mined` 13 个。

## 材料与保存

- 材料目录由 `Settings.knowledge_dir` 配置，默认 `knowledge`。应用通过 `get_material_store_dep` 暴露材料存储，测试使用 `tmp_path`，不写真实知识目录。
- 上传只接受 UTF-8（可带 BOM）的 `.md`、`.txt`，单份最多 1 MiB；手工正文同样按 UTF-8 字节限制 1 MiB。
- Markdown 有 front matter 时使用其中的标题和类型；没有时以文件名作标题、类型设为 `manual`。TXT 和手工内容由服务端生成 front matter。
- 服务端生成 `kb-时间-随机串.md`，拒绝路径穿越、非 Markdown 路径和覆盖已有文件。
- 保存前先完成解析和切块校验。文件先写入目录，再用内容指纹增量写 MySQL；数据库失败时文件保留，清单显示“未入库”，可重试。
- 相同内容再次保存会复用已有文件；已有知识块不新增、不重置 done、不改写前后指针。
- 增量入库不删除其他文档知识块或 `qa_mined` 知识块，也不调用会按完整目录删除的全量同步。

## 接口

| 方法与路径 | 作用 |
| --- | --- |
| `GET /api/kb/materials` | 材料清单与统计 |
| `GET /api/kb/materials/{name}` | 材料原文与切块 |
| `POST /api/kb/materials/preview` | 手工内容预览 |
| `POST /api/kb/materials/preview/upload` | 上传内容预览 |
| `POST /api/kb/materials/manual` | 保存手工材料 |
| `POST /api/kb/materials/upload` | 保存上传材料 |
| `POST /api/kb/materials/{name}/retry` | 重试单份材料入库 |
| `GET /api/kb/status` | 知识块、补齐任务与检索阈值 |
| `POST /api/kb/vectorize` | 启动或复用补齐任务 |
| `GET /api/kb/vectorize` | 查询补齐进度 |
| `POST /api/kb/search` | 检索自测 |

补齐任务运行时，保存和重试接口返回 409；预览、材料查询和检索自测仍可使用。

## 向量化与检索

- `VectorizationTasks` 使用应用内单线程执行全部 pending。重复启动返回同一个任务；每批结束后回填耗时状态，失败保留已完成批次。
- 开始任务时先检查 Milvus 集合。集合新建时把全部 done 回退为 pending，再按主键补齐。
- 任务状态只保存在进程内；刷新页面会从状态接口恢复进度，应用重启后仍以数据库 pending 状态继续。
- `KnowledgeBase.search_with_scores` 是自测与客服检索的共同核心。自测可展示低于阈值的结果并标记为不供客服使用；`query_faq` 继续只返回达到阈值的 `question`、`answer`、`category`。
- 只有 MySQL 中 `vectorize_status=done` 且知识块仍存在的命中才作为有效结果。

## 页面

- `/kb` 由 FastAPI 直接返回 `app/web/kb.html`，资源为 `/kb.css` 和 `/kb.js`；不使用 Node 或前端构建。
- 桌面显示材料清单和详情双栏；手机把清单放在上方，选择材料后滚动到详情，并提供返回清单。
- 加载、空、错误、禁用、任务进度、保存失败和低分结果都有明确状态。
- 功能标签支持左右/上下方向键和 Home/End；预览输入变化后必须重新预览，保存只对应用户看过的切块。
- 视觉沿用聊天页的绿色、橙色、猫标、宋体标题和零构建静态资源。

## 自动化测试

```text
uv run python -m compileall -q app tests migrations
node --check app/web/kb.js
uv run pytest -q
```

最终 pytest：106 passed in 3.23s。测试使用临时 SQLite、临时知识目录、假嵌入和内存向量库，不访问 Docker、Milvus、真实模型或 `knowledge/`。

覆盖范围：

- Markdown/TXT、BOM、CRLF、无效编码、1 MiB 限制和路径边界。
- 预览不写文件、不写数据库、不调用嵌入。
- 保存、重复保存、done 状态和已有指针保持、单材料增量不误删。
- 文件已保存但数据库失败后的未入库状态与重试。
- 并发上传的材料写入串行化，以及向量化任务运行时的上传拒绝。
- 非 UTF-8 材料详情返回可读错误，不拖垮其他材料。
- 手工正文按 UTF-8 字节执行 1 MiB 限制。
- 补齐任务单实例、重复启动、失败保留、重试完成和集合新建回退。
- 任务中拒绝保存。
- 检索排名、分数、阈值、章节路径、低分标记和 pending 排除。
- `/kb`、静态资源和 `/api/kb` 在根托管之前正确装配。

## 返工修正

- 上传保存把持锁和实际写入合并到一个同步函数，整体交给 `run_in_threadpool`；异步路由不再跨 `await` 持有线程锁。两个并发上传会在工作线程中串行，补齐任务与上传共用同一把锁。
- 材料详情先捕获文件读取失败，返回 `state=error`、空原文和中文错误；清单里的非法文件不再在详情接口变成 500。
- 手工正文的 1 MiB 限制改为按 UTF-8 字节计算，提示与上传限制一致。
- 功能标签补齐左右/上下方向键和 Home/End，焦点随选中标签移动。
- 预览请求记录输入版本；输入或来源在请求期间变化时丢弃旧响应。保存前再次核对版本和来源，只保存用户看过的预览内容。

## 真实验收结果

2026-10-22 完成真实验收。桌面 1440x900、手机 390x844 实际截图正常；手机页面宽度 375，未超过 390 视口。tab 方向键切换、输入变化后预览失效检查通过。

- 首次预览 Markdown 后，原 3 份文档和 MySQL 38/done38 不变；后续按“预览、保存”顺序测试 TXT 和手工材料。三份材料分别是青禾取件点（1 块，含关键条款）、礼品袋规则（1 块）、云杉保温杯刻字（2 块）。
- 保存后为 6 份材料、MySQL 42（pending4/done38），`qa_mined` 13 不变。
- 点击补齐后任务 total4、processed4、remaining0、error null；刷新可恢复进度，最终 MySQL42/Milvus42 全部 done。
- 补齐前新问题只有低分结果；补齐后“青禾取件点能免费存几天？” top1“自提保管时长”0.784418，可供客服使用，0.535316 和 0.51935 标为不供客服使用。“刻字最多能写几个字？” top1 0.646437。“今天天气怎么样”全部低分。
- 聊天：问“青禾取件点能免费保管几天？”，`query_faq(keyword=取件点)` 回答免费保管 5 天；物流、退货政策和转人工回归 `tool_end` 正常，工单 TK20261022000001 待处理，会话已转人工。
- `python -m app.knowledge.build`：新增 0、跳过 29、删除 0、向量化 0；网页新增的 3 份材料/4 个知识块保留，`qa_mined` 13 保留。
- 重复上传同一 Markdown：`reused_file=true`、`created=0`、`reused=1`，done 状态未重置。

验收证据（本次现场保存在 `.scratch/kb-entry/acceptance/`）：

- [preview-no-side-effects.json](../.scratch/kb-entry/acceptance/preview-no-side-effects.json)
- [saved-pending.json](../.scratch/kb-entry/acceptance/saved-pending.json)
- [results.json](../.scratch/kb-entry/acceptance/results.json)
- [duplicate-save.json](../.scratch/kb-entry/acceptance/duplicate-save.json)
- [chat-regression.json](../.scratch/kb-entry/acceptance/chat-regression.json)
- [chat-new-knowledge.json](../.scratch/kb-entry/acceptance/chat-new-knowledge.json)
- [saved-pending.png](../.scratch/kb-entry/acceptance/saved-pending.png)
- [search-desktop.png](../.scratch/kb-entry/acceptance/search-desktop.png)
- [search-mobile.png](../.scratch/kb-entry/acceptance/search-mobile.png)
- [chat-new-knowledge.png](../.scratch/kb-entry/acceptance/chat-new-knowledge.png)

## 执行记录

实现与开发自测由实现代理完成；最终统一测试和真实验收由父代理于 2026-10-22 执行。
