# MewHelp AI 智能客服

面向电商售后场景的智能客服。前三章的功能已经实现：结构化售后信息提取、聊天里调用业务工具、知识库与向量语义检索。顾客问“邮费是多少”时，客服会用向量检索找到“运费怎么计算”，不再依赖字面匹配。另有一个本机知识库录入页，可在浏览器里预览切块、录入材料、补齐向量化和测试检索。

完整的长期产品设计见 [docs/产品设计.md](docs/产品设计.md)。

## 这一章能做什么

打开聊天页问“邮费是多少”，会依次发生：

1. 气泡里出现徽章「正在查常见问题…」。
2. 后端把“邮费”向量化，到 Milvus 取最相似的知识块，再按 id 回 MySQL 读原文。
3. 徽章变成「查常见问题 · 邮费」，客服依据运费规定回答：单笔订单满 99 元包邮，未满 99 元收取 8 元运费。

知识文档放在 `knowledge/*.md`，一条命令切块、写 MySQL、写 Milvus。人工客服的历史对话导出可以定时挖掘成问答对，去重后进入同一个知识库。工具名、入参和出参与第二章完全一致，模型和聊天页无需改动。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/) 和 Docker。

```bash
uv sync
cp .env.example .env  # 仅首次配置；已有 .env 时保留原文件
# 编辑 .env：填写 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL、EMBEDDING_API_KEY，
# 并确认 DATABASE_URL 与 compose 配置一致

docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run python -m app.knowledge.build
# 可选：挖掘人工客服历史对话
uv run python -m app.knowledge.mine
uv run uvicorn app.main:app --reload --port 8000
```

浏览器打开 http://127.0.0.1:8000/ 。订单、商品和物流工具可按编号查询演示数据（例如订单 1001）。

知识库录入页在 http://127.0.0.1:8000/kb 。

### 从第二章升级

保留已有 `.env`，补上硅基流动的嵌入服务密钥：

```dotenv
EMBEDDING_API_KEY=填写你的硅基流动APIKey
```

其余新增项可使用下表的默认值，完整配置示例见 [`.env.example`](.env.example)。配置由 `app/config.py` 统一读取，同名环境变量优先于 `.env`。

升级前备份原 `faq` 表；迁移 `0004` 会删除它，`alembic downgrade 0003` 只恢复空表。原 12 条演示问答已转为 `knowledge/商品常见问题.md`，自行增加过的问答需先转成知识文档。补齐配置后，按上面的顺序启动容器、迁移、写演示数据并建库。`seed` 只写会话、消息和工单，不写知识块；它与 Alembic 只需要数据库配置。

检查服务：

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok"}
```

该接口检查应用可响应；MySQL 和 Milvus 的容器健康状态用 `docker compose ps` 查看。

### 新增配置

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `EMBEDDING_API_KEY` | 必填 | 硅基流动 API Key，缺少时启动报错 |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | OpenAI 兼容嵌入接口 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 输出 1024 维、已归一化的向量 |
| `MILVUS_URI` | `http://127.0.0.1:19530` | Milvus gRPC 地址 |
| `MILVUS_COLLECTION` | `knowledge` | 向量集合名 |
| `RETRIEVAL_TOP_K` | 3 | 在线检索取前几个结果 |
| `RETRIEVAL_MIN_SCORE` | 0.55 | 余弦相似度下限，低于它的结果丢弃 |
| `MINING_BATCH_SIZE` | 20 | 每批送给模型的会话数 |
| `DEDUPE_THRESHOLD` | 0.92 | 挖掘去重的相似度下限 |
| `KNOWLEDGE_DIR` | `knowledge` | 知识库录入页读写的材料目录；CLI 建库时用 `--docs` 指向同一目录 |

嵌入模型必须设置 `check_embedding_ctx_length=False`：硅基流动只接受原文，默认的 tiktoken 预处理会先转成 token id。

## 知识库建库

知识文档是带 front matter 的 Markdown：

```markdown
---
title: 退货政策
content_type: policy
---

## 七天无理由退货【关键条款】

签收后 7 天内可以申请无理由退货。
```

`content_type` 取 `faq`、`policy` 或 `manual`。标题末尾写「【关键条款】」会把该块标记为关键条款，标记本身不进正文。

```bash
uv run python -m app.knowledge.build
uv run python -m app.knowledge.build --docs knowledge --batch-size 32
```

`--docs` 指定本次完整的知识文档目录，只读取该目录直属的 `*.md`。目录中消失的文档知识块会从库中删除，因此应传入完整目录，而非只含本次新增文档的临时目录；历史对话挖出的 `qa_mined` 知识块会保留。

如果设置了 `KNOWLEDGE_DIR`，运行 `python -m app.knowledge.build` 时要显式传 `--docs` 指向同一目录。默认的 `--docs knowledge` 与网页目录不同时，建库会按另一个目录同步，可能删除网页材料的文档知识块；`qa_mined` 不受影响。

建库过程：

1. 确保 Milvus 集合存在；集合是新建的，就把全部 done 知识块回退为 pending。
2. 按标题层级切块，在一个事务里同步 MySQL：新块写 pending，已有块跳过，文档里消失的块删除。
3. 被删知识块的 id 从 Milvus 删除。
4. 分批向量化 pending 知识块，以 MySQL 主键为 Milvus 主键 upsert，再回填 `vector_id` 和 done 状态。

向量化中断后重跑同一条命令即可补齐。已经 done 的会跳过；Milvus 写完但 MySQL 未回填时，重跑会对同一主键再次 upsert，不会产生重复向量。删除步骤中断可能留下孤儿向量，重跑不会自动清理这些已从 MySQL 删除的 id；检索会跳过它们，机制见 [ADR 0001](docs/adr/0001-mysql-authoritative-milvus-vectors.md)。

## 知识库录入页

打开 http://127.0.0.1:8000/kb ，可以直接处理 `knowledge/*.md`：

1. 左侧材料清单显示标题、类型、切块数和待补数量。选择材料后查看每块原文、章节路径和关键条款标记。
2. “新增材料”支持上传 Markdown/TXT，或填写标题、类型和整篇正文。页面会先显示切块预览，确认后再保存。
3. 新知识块以 pending 状态写入 MySQL，页面顶部的“补齐待向量化”会分批写入 Milvus。补齐完成前，客服检索不到新块。
4. “检索自测”显示排名、余弦相似度和阈值判断。低于 `RETRIEVAL_MIN_SCORE` 的结果会明确标成不供客服使用。

上传文件必须是 UTF-8（可带 BOM），只接受 `.md`、`.txt`，单份不超过 1 MiB；手工正文同样按 UTF-8 字节限制 1 MiB。Markdown 没有 front matter 时，标题取文件名；TXT 和手工内容由服务端添加 front matter。服务端生成文件名并只写入配置的知识文档目录直属位置。

保存采用单份材料增量入库，不会删除其他文档或历史挖掘知识块。相同内容再次保存会复用已有文件和知识块，不重置已经完成的向量化状态。文件写入后数据库失败时，材料仍留在清单里，可点“重试入库”。

补齐任务在每个应用进程里只运行一个，重复点击会返回当前任务。任务运行期间不能保存新材料，预览和检索自测仍可使用。应用重启后任务进度记录会清空，数据库里未完成的知识块仍为 pending，再点“补齐待向量化”即可继续。

本机使用单个应用进程，不加 `--workers`。网页操作材料或补齐时，不要同时运行命令行建库、历史挖掘或手工修改材料文件；页面的任务锁只保护当前应用进程。

页面只做新增和查看，不提供编辑、删除、PDF/Word 解析、历史对话上传或定时任务配置。仓库中 `knowledge/kb-20261022-*.md` 是三份验收演示材料，建库后客服也能检索到，内容不是实际店铺政策。

## 对话挖知识

只读取人工客服对话导出，不读 AI 客服自己的消息。输入目录默认 `knowledge/history`，每个 `*.jsonl` 每行一个会话：

```json
{"conversation_id": "h-001", "messages": [{"role": "customer", "content": "退款多久能到账？"}, {"role": "agent", "content": "通常 1 到 3 个工作日到账。"}]}
```

```bash
uv run python -m app.knowledge.mine
uv run python -m app.knowledge.mine --input knowledge/history
```

任务按文件分批抽取，批次号为“文件名#起止序号”，已处理的批次会跳过。全部批次结束后先向量化 pending 知识块，再按问法聚类：组内保留答案最长的一条、合并不同问法；与已有知识库相似度不低于 `DEDUPE_THRESHOLD` 的整组丢弃。保留项写入 `knowledge_chunks`（`content_type` 为 `qa_mined`）并向量化。

先运行建库命令，再运行挖掘命令，让向量集合和文档知识准备就绪。已处理的导出文件保持内容、顺序和批大小不变；新增会话用新的文件名保存，避免沿用旧批次号而被跳过。定时任务由系统 cron 调度，应用启动本身不会自动执行挖掘。

定时执行示例（先确认 `uv` 的绝对路径，例如 `which uv`）：

```cron
0 3 * * * cd /path/to/MewHelp-ai-customer-service && /path/to/uv run python -m app.knowledge.mine >> knowledge/mine.log 2>&1
```

## 接入不同的模型

应用只使用 OpenAI Chat Completions 协议，切换上游只需要改 `.env`。本章的工具调用依赖上游支持 `tools`，Ollama 需要选用支持工具调用的模型。

| 上游 | `LLM_BASE_URL` 示例 | `STRUCTURED_OUTPUT_METHOD` | 说明 |
| --- | --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `json_schema` 或 `function_calling` | 填账号可用的模型名 |
| DeepSeek | `https://api.deepseek.com/v1` | `function_calling` | 支持工具调用；第二次回答不绑定工具 |
| Claude | `https://api.anthropic.com/v1` | `function_calling` | 使用 Anthropic 的 OpenAI 兼容入口 |
| Ollama | `http://127.0.0.1:11434/v1` | `function_calling` | 密钥可填任意非空值；模型必须支持工具调用 |

推理强度通过 `LLM_REASONING_EFFORT` 设置，可选 `low`、`medium`、`high`，默认 `medium`。嵌入模型单独由 `EMBEDDING_*` 配置，不跟随聊天模型。

## 验收命令

以下命令假设服务运行在本机 `8000` 端口，并已建库、写入演示数据。

**1. 查物流并看到工具徽章**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"订单 1001 的物流到哪了"}'
```

流里依次出现 `session`、`tool_start`（name 为 `query_logistics`）、`tool_end`、多个 `token` 和 `done`。浏览器里的徽章最终显示「查物流 · 1001」。

**2. 语义召回运费规定**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"邮费是多少"}'
```

模型调用 `query_faq(keyword="邮费")`，向量检索命中「运费怎么计算？」，回答给出满 99 元包邮、未满收 8 元运费。

**3. 政策问题**

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"退货政策是什么"}'
```

回答依据知识库中的退货政策，不再从 faq 表做 LIKE 匹配。

**4. 结构化提取（第一章能力，仍可用）**

```bash
curl -s http://127.0.0.1:8000/aftersales/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"订单 1001 的卫衣小了，我想换大一码，最好这周就能寄到"}'
```

## 浏览器验收

1. 打开 http://127.0.0.1:8000/ ，输入“订单 1001 的物流到哪了”。先出现「正在查物流…」，随后变成「查物流 · 1001」，回答包含承运商、运单号、当前位置和预计送达时间。
2. 点“开新对话”，问“邮费是多少”，徽章显示「查常见问题 · 邮费」，回答给出运费规定。
3. 点“开新对话”，问“退货政策是什么”，回答依据知识文档中的退货政策。
4. 点“开新对话”，问“我要转人工，订单 1001 的退款一直没处理”，徽章会出现「查订单」和「建工单」，回答里带 `TK` 开头的工单号。

## 接口说明

### `POST /chat/stream`

请求体：

```json
{"message": "顾客消息", "session_id": "可选"}
```

响应为 `text/event-stream`：

| 事件 | 内容 |
| --- | --- |
| `session` | 本轮的会话 ID |
| `token` | 本次新增的文本 |
| `tool_start` | `{id, name, label, args}`，工具开始执行 |
| `tool_end` | `{id, name, ok, attempts}`，工具执行结束 |
| `done` | 一轮回复正常结束 |
| `error` | 模型或数据库失败，流结束，可重试 |

`message` 为空返回 422。传不存在的 `session_id` 时，以该 ID 新建会话。

### `POST /aftersales/extract`

请求体 `{"text": "售后描述"}`，返回 `order_id`、`request_type`、`expected_solution`。`request_type` 固定为：退货退款、仅退款、换货、补发、维修、投诉、咨询、其他。模型输出不符合约定格式时返回 502。

### `GET /health`

返回 `{"status":"ok"}`，不调用模型。

### 知识库管理接口

| 方法与路径 | 作用 |
| --- | --- |
| `GET /api/kb/materials` | 材料清单和全库统计 |
| `GET /api/kb/materials/{name}` | 材料原文和切块 |
| `POST /api/kb/materials/preview` | 手工内容切块预览，不写库 |
| `POST /api/kb/materials/preview/upload` | 上传内容切块预览，不写库 |
| `POST /api/kb/materials/manual` | 保存手工材料 |
| `POST /api/kb/materials/upload` | 保存上传材料 |
| `POST /api/kb/materials/{name}/retry` | 重试单份材料入库 |
| `GET /api/kb/status` | 知识块、补齐任务和检索阈值 |
| `POST /api/kb/vectorize` | 启动或复用全库补齐任务 |
| `GET /api/kb/vectorize` | 查询补齐进度 |
| `POST /api/kb/search` | 检索自测 |

## 数据表

| 表 | 内容 |
| --- | --- |
| `knowledge_chunks` | 知识块原文、分类、问法、答案、章节路径、关键条款标记、前后块指针和向量化状态 |
| `qa_extraction_staging` | 历史对话抽取的暂存问答，按批次记录抽取、保留或丢弃状态 |
| `conversations` | 会话壳：会话 ID、用户、处理状态、创建时间 |
| `messages` | 消息流水：user / assistant / tool，含工具调用申请和 `tool_call_id` |
| `tickets` | 工单号、关联会话、问题描述、类型、状态、创建时间 |

原 `faq` 表在迁移 `0004` 中退役，常见问题改写为知识文档。表结构由 Alembic 管理；`python -m app.db.seed` 可重复执行，不会重复插入演示数据。

## 开发与测试

```bash
uv run pytest -q
```

测试用假模型、临时 SQLite、临时知识目录、内存向量库和假嵌入，不需要 Docker、网络、密钥或 Milvus。覆盖文档切分、关键条款、递归切分与整句重叠、大表格表头、建库幂等与增删、向量写入中断后补齐、集合新建后回填、检索契约与低分过滤、挖掘分批与去重，以及录入页的材料预览、保存重试、单任务补齐和静态页面。

项目结构：

```text
app/
  api/           # 路由与依赖
  services/      # 一轮对话编排、提取、裁剪
  repositories/  # 会话、消息、知识块、工单读写
  knowledge/     # 切分、建库、向量化、检索、挖掘
  tools/         # 五个 @tool 工具、注册表、执行器
  db/            # 模型、引擎、Alembic 配套、演示数据
  web/           # 零构建聊天页
                 # kb.html / kb.css / kb.js：本机知识库录入页
  config.py      # .env 配置与启动校验
  model.py       # 聊天模型和嵌入模型的唯一构造入口
  prompts.py     # 客服、提取与挖掘 Prompt
  factory.py     # 应用装配
  main.py        # uvicorn 入口
knowledge/       # 知识文档与历史对话导出
migrations/      # Alembic 迁移
compose.yaml     # MySQL 8.4 + Milvus
tests/
docs/
dev-notes/
.scratch/ch01/   # 第一章 spec、计划、任务卡
.scratch/ch01-web/   # 第一章聊天页 spec、计划
.scratch/ch02/   # 第二章 spec、计划、任务卡
.scratch/ch03/   # 第三章 spec、计划、任务卡
.scratch/kb-entry/ # 知识库录入页 spec、计划、任务卡
```

## 本章边界

- 只做 dense 向量单路检索，不做关键词召回、BM25、混合检索、重排或查询改写。
- 回答不带引用，前端不展示来源。
- 知识库录入页只在本机使用，只做新增和查看；不做编辑、删除、问题池、版本管理与多租户。
- 每轮只做一次“选工具 → 执行 → 组织回答”，不进入多轮 Agent Loop。
- 订单、商品、物流工具返回按编号生成的演示数据，不接真实业务 API。
- 页面刷新后仍从空白对话开始；聊天记录只写入数据库，本章不提供读取历史接口。
- 服务没有认证和限流，只在本机或可信内网运行。

## 文档

- [知识库录入页需求规范](.scratch/kb-entry/spec.md)
- [知识库录入页实现计划](.scratch/kb-entry/plan.md)
- [知识库录入页开发记录](dev-notes/kb-entry.md)
- [第三章需求规范](.scratch/ch03/spec.md)
- [第三章实现计划](.scratch/ch03/plan.md)
- [第三章开发记录](dev-notes/ch03.md)
- [领域术语](GLOSSARY.md)
- [知识库存储决策](docs/adr/0001-mysql-authoritative-milvus-vectors.md)
- [历史对话来源决策](docs/adr/0002-mine-human-agent-history-only.md)
- [第二章需求规范](.scratch/ch02/spec.md)
- [第二章实现计划](.scratch/ch02/plan.md)
- [第二章开发记录](dev-notes/ch02.md)
- [第一章需求规范](.scratch/ch01/spec.md)
- [第一章聊天页需求规范](.scratch/ch01-web/spec.md)
- [第一章聊天页实现计划](.scratch/ch01-web/plan.md)
- [第一章开发记录](dev-notes/ch01.md)
