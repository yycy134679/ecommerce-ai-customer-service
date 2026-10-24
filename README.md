# MewHelp AI 智能客服

面向电商售后场景的智能客服。顾客可以查订单、物流和商品，咨询售后政策，也可以在前端选择转人工或建工单。第五章用一张编译好的 LangGraph 图分流七类意图：知识问题先强制检索并过证据闸，订单和物流等业务问题交给多步 ReAct Agent，投诉和闲聊使用固定回复。知识检索使用 Milvus 原生 BM25 与语义向量混合召回，再用 `BAAI/bge-reranker-v2-m3` 重排。

完整的长期产品设计见 [产品设计](docs/产品设计.md)。

## 当前实现与验收

第五章在 2026-10-24 完成代码实现、离线测试和真实环境验收：真实模型、Milvus、MySQL 下五场景 5/5 通过，真实意图分类 41/42（97.6%）。测试结果、五场景输出、真实证据和已知限制见 [第五章开发记录](dev-notes/ch05.md)。

## 一轮对话怎样走

聊天请求进入同一张图：意图识别只返回物流、订单、商品咨询、退款退货、售后、投诉、闲聊中的一个标签，再按写死的映射进入四个出口。

- **知识类**：商品咨询和退款退货先检索，证据闸先判断主体或场景是否属于本店售后范围；超范围直接兜底，不看重排分，范围内再按当前策略的分数门槛决定是否进入 Agent。默认使用混合检索加重排，具体门槛见 [新增配置](#新增配置)。弱证据和超范围问题都不进 Agent、不发引用，并写入低置信度问题池。最终回答至少引用一个本轮来源；漏引或引用本轮之外的编号时，系统先用同一批证据重写一次，仍不合格才改用固定兜底。
- **业务数据类**：物流、订单和售后不预检索，Agent 按需调用查订单、商品、物流或常见问题。成功的 `query_faq` 结果会成为可点击来源；订单 1001 的最短完整流程是先查订单取得 `tracking_no`，再查物流，最后回答，Agent 共做 3 次模型决策。
- **投诉**：固定安抚话术加“转人工”“建工单”两个按钮，不自动转接、不自动建单。
- **闲聊**：分类后直接返回固定话术，不再调用生成模型。

Agent 默认最多做 6 次模型决策，可通过 `AGENT_MAX_STEPS` 调整。每轮工具调用和中间状态写入 trace；会话跨轮状态保存在 SQLite 检查点，成功轮的消息审计写入 MySQL。

## 问政策，点引用，查原文

打开聊天页，问“退货运费谁承担”：

1. 意图分流把问题送入知识类，系统把本轮完整问题归一成标准问法，只在检索请求里扩展同义词。
2. Milvus 的 dense 与 BM25 各取 Top-50，用 RRF 融合；重排模型依据顾客原话精排 Top-10，避免改写问题改变排序意图。
3. 检索完成后，证据闸先判断问题范围，再看重排结果够不够；两步都通过才把带编号的知识块交给 Agent。知识回答附 `[1]` 等引用，点击可查看知识块原文与章节路径，也可打开原文知识块页面。
4. 没有足够依据时，客服明确拒答，把原话和原因写入低置信度问题池；Agent 不会在闸外再次查知识库。
5. 过闸后若答案没有引用，或引用了本轮来源之外的编号，系统先用本轮证据重写一次；改好就正常发出并审计，仍不合格才改发固定兜底。

每段回答左下角可点 👍 或 👎。选择后点亮、显示“已反馈”并锁定。本章只保存在当前浏览器的 `localStorage`（键 `mewhelp-feedback`，最多 200 条），同时发出 `mewhelp:feedback` 浏览器事件，不向服务器上报。刷新页面仍会清空可见对话。

知识材料仍由 `/kb` 录入；知识块原文以 MySQL 为准，Milvus 的文本和品类是可重建的检索副本。同义词不拆成多份知识入库。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/) 和 Docker。

```bash
uv sync  # 安装 LangGraph、SQLite 检查点等第五章依赖
cp .env.example .env  # 仅首次配置；已有 .env 时保留原文件
# 编辑 .env：填写 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL、EMBEDDING_API_KEY，
# 并确认 DATABASE_URL 与 compose 配置一致

docker compose up -d --wait
uv run alembic upgrade head
uv run python -m app.db.seed
uv run python -m app.knowledge.build
# 当前六份文档验收不运行历史挖掘，避免旧演示问答重新入库
uv run uvicorn app.main:app --reload --port 8000
```

浏览器打开 http://127.0.0.1:8000/ 。订单和商品工具按编号查询演示数据；订单 1001 已发货，查订单会返回物流单号，查物流只接受这个物流单号。

知识库录入页在 http://127.0.0.1:8000/kb 。

第五章默认把会话检查点写到 `data/langgraph-checkpoints.sqlite`，目录不存在时自动创建。本机按单进程运行，不加 `--workers`；不要让多个进程同时写同一个检查点文件。升级后先访问 `/health`，再打开聊天页确认静态资源可加载。

### 从第四章升级

保留已有 `.env`，先运行 `uv sync` 安装新依赖，再补上两项（省略时使用默认值）：

```dotenv
CHECKPOINT_PATH=data/langgraph-checkpoints.sqlite
AGENT_MAX_STEPS=6
```

本章不需要新增 MySQL 表；检查点文件会在首次启动时创建。继续使用已有模型、MySQL 和 Milvus 配置，运行 `uv run alembic upgrade head` 后重启应用。旧的 `/chat/stream`、引用、低置信度池、RAG 评估和满意度反馈入口保持不变。

### 从第三章升级

保留已有 `.env` 中的模型、密钥和数据库配置，修改或补上：

```dotenv
# 仅旧纯向量库首次升级时设置；已有宠物知识库保留原集合名
MILVUS_COLLECTION=knowledge_hybrid_v1
RETRIEVAL_STRATEGY=hybrid_rerank
RERANK_BASE_URL=https://api.siliconflow.cn/v1
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_MIN_SCORE=0.05
RETRIEVAL_TIMEOUT_SECONDS=60
```

然后运行 `uv sync`、`uv run alembic upgrade head` 和 `uv run python -m app.knowledge.build`。迁移 `0005` 新增 `low_confidence_questions` 表。新 Milvus 集合第一次建立时，会从 MySQL 补齐全部知识块；旧 `knowledge` 集合保留。不要把新集合名继续设成旧的纯向量集合：已有集合不能原地补上 BM25 函数。

重排沿用 `EMBEDDING_API_KEY`。该密钥需要能调用服务商的 `/rerank` 接口和指定模型；重排调用会按服务商规则计费。查询理解和证据判断使用已配置的聊天模型。先查证据、后发布答案，因此答案开始显示前会有等待时间。

### 从第二章升级

保留已有 `.env`，补上硅基流动的嵌入服务密钥：

```dotenv
EMBEDDING_API_KEY=填写你的硅基流动APIKey
```

其余新增项可使用下表的默认值，完整配置示例见 [`.env.example`](.env.example)。配置由 `app/config.py` 统一读取，同名环境变量优先于 `.env`。

升级前备份原 `faq` 表；迁移 `0004` 会删除它，`alembic downgrade 0003` 只恢复空表。原 12 条演示问答曾转为知识文档，现已由六份宠物商品知识替换；自行增加过的问答需先转成知识文档。补齐配置后，按上面的顺序启动容器、迁移、写演示数据并建库。`seed` 只写会话、消息和工单，不写知识块；它与 Alembic 只需要数据库配置。

检查服务：

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok"}
```

该接口检查应用可响应；MySQL 和 Milvus 的容器健康状态用 `docker compose ps` 查看。

### 新增配置

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHECKPOINT_PATH` | `data/langgraph-checkpoints.sqlite` | LangGraph 对话检查点文件；目录不存在时自动创建 |
| `AGENT_MAX_STEPS` | 6 | 主力 Agent 每轮最多做几次模型决策；达到上限进入固定兜底 |
| `EMBEDDING_API_KEY` | 必填 | 硅基流动 API Key，缺少时启动报错 |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | OpenAI 兼容嵌入接口 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 输出 1024 维、已归一化的向量 |
| `MILVUS_URI` | `http://127.0.0.1:19530` | Milvus gRPC 地址 |
| `MILVUS_COLLECTION` | `knowledge_hybrid_v1` | 混合检索集合名 |
| `RETRIEVAL_TOP_K` | 10 | 不带重排的策略返回数量；重排固定 Top-10 |
| `RETRIEVAL_MIN_SCORE` | 0.55 | 仅纯向量策略的余弦相似度下限 |
| `RETRIEVAL_STRATEGY` | `hybrid_rerank` | `dense`、`bm25`、`hybrid`、`hybrid_rerank` |
| `RERANK_BASE_URL` | `https://api.siliconflow.cn/v1` | 重排接口地址 |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | 重排模型 ID |
| `RERANK_MIN_SCORE` | 0.05 | 重排证据闸的整批最高分下限，只在范围判断通过后生效；同批其余候选还须达到 max(0.02, 最高分 × 10%) |
| `RETRIEVAL_TIMEOUT_SECONDS` | 60 | 知识强制检索与 `query_faq` 的超时；其他工具使用 `TOOL_TIMEOUT_SECONDS` |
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
4. 分批向量化 pending 知识块，以 MySQL 主键为 Milvus 主键，写入向量、检索文本和品类，再回填 `vector_id` 和 done 状态。

向量化中断后重跑同一条命令即可补齐。已经 done 的会跳过；Milvus 写完但 MySQL 未回填时，重跑会对同一主键再次 upsert，不会产生重复向量。删除步骤中断可能留下孤儿向量，重跑不会自动清理这些已从 MySQL 删除的 id；检索会跳过它们，机制见 [ADR 0001](docs/adr/0001-mysql-authoritative-milvus-vectors.md)。

## 知识库录入页

打开 http://127.0.0.1:8000/kb ，可以直接处理 `knowledge/*.md`：

1. 左侧材料清单显示标题、类型、切块数和待补数量。选择材料后查看每块原文、章节路径和关键条款标记。
2. “新增材料”支持上传 Markdown/TXT，或填写标题、类型和整篇正文。页面会先显示切块预览，确认后再保存。
3. 新知识块以 pending 状态写入 MySQL，页面顶部的“补齐待向量化”会分批写入 Milvus。补齐完成前，客服检索不到新块。
4. “检索自测”显示排名、当前策略的分数类型和阈值判断。默认显示重排分；最高分低于 `RERANK_MIN_SCORE` 的整批结果不供客服使用，其余候选分数须达到 `max(0.02, 最高分 × 10%)`。页面同步显示原话、改写、关键词检索文本、重排问题和本次候选门槛。改写只用于召回，重排使用原话。纯 BM25 和 RRF 只按排名，不套用余弦阈值。

上传文件必须是 UTF-8（可带 BOM），只接受 `.md`、`.txt`，单份不超过 1 MiB；手工正文同样按 UTF-8 字节限制 1 MiB。Markdown 没有 front matter 时，标题取文件名；TXT 和手工内容由服务端添加 front matter。服务端生成文件名并只写入配置的知识文档目录直属位置。

保存采用单份材料增量入库，不会删除其他文档或历史挖掘知识块。相同内容再次保存会复用已有文件和知识块，不重置已经完成的向量化状态。文件写入后数据库失败时，材料仍留在清单里，可点“重试入库”。

补齐任务在每个应用进程里只运行一个，重复点击会返回当前任务。任务运行期间不能保存新材料，预览和检索自测仍可使用。应用重启后任务进度记录会清空，数据库里未完成的知识块仍为 pending，再点“补齐待向量化”即可继续。

本机使用单个应用进程，不加 `--workers`。网页操作材料或补齐时，不要同时运行命令行建库、历史挖掘或手工修改材料文件；页面的任务锁只保护当前应用进程。

页面只做新增和查看，不提供编辑、删除、PDF/Word 解析、历史对话上传或定时任务配置。当前知识仅来自六份宠物商品文档，旧演示材料与已挖掘问答已退出在线检索。

## 对话挖知识

只读取人工客服对话导出，不读 AI 客服自己的消息。当前 `knowledge/history/demo-history.jsonl` 是旧演示数据，保持离线。需要挖掘新人工对话时，将已审核的导出放到独立目录，用 `--input` 指定；每个 `*.jsonl` 每行一个会话：

```json
{"conversation_id": "h-001", "messages": [{"role": "customer", "content": "退款多久能到账？"}, {"role": "agent", "content": "通常 1 到 3 个工作日到账。"}]}
```

```bash
uv run python -m app.knowledge.mine --input /path/to/reviewed-human-history
```

任务按文件分批抽取，批次号为“文件名#起止序号”，已处理的批次会跳过。全部批次结束后先向量化 pending 知识块，再按问法聚类：组内保留答案最长的一条、合并不同问法；与已有知识库相似度不低于 `DEDUPE_THRESHOLD` 的整组丢弃。保留项写入 `knowledge_chunks`（`content_type` 为 `qa_mined`）并向量化。

先运行建库命令，再运行挖掘命令，让向量集合和文档知识准备就绪。已处理的导出文件保持内容、顺序和批大小不变；新增会话用新的文件名保存，避免沿用旧批次号而被跳过。定时任务由系统 cron 调度，应用启动本身不会自动执行挖掘。

定时执行示例（先确认 `uv` 的绝对路径，例如 `which uv`）：

```cron
0 3 * * * cd /path/to/MewHelp-ai-customer-service && /path/to/uv run python -m app.knowledge.mine --input /path/to/reviewed-human-history >> knowledge/mine.log 2>&1
```

## 接入不同的模型

应用只使用 OpenAI Chat Completions 协议，切换上游只需要改 `.env`。本章的工具调用依赖上游支持 `tools`，Ollama 需要选用支持工具调用的模型。

| 上游 | `LLM_BASE_URL` 示例 | `STRUCTURED_OUTPUT_METHOD` | 说明 |
| --- | --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `json_schema` 或 `function_calling` | 填账号可用的模型名 |
| DeepSeek | `https://api.deepseek.com/v1` | `function_calling` | 需要支持工具调用和流式响应；Agent 每一步都会重新绑定当前出口工具 |
| Claude | `https://api.anthropic.com/v1` | `function_calling` | 使用 Anthropic 的 OpenAI 兼容入口 |
| Ollama | `http://127.0.0.1:11434/v1` | `function_calling` | 密钥可填任意非空值；模型必须支持工具调用 |

推理强度通过 `LLM_REASONING_EFFORT` 设置，可选 `low`、`medium`、`high`，默认 `medium`。嵌入模型单独由 `EMBEDDING_*` 配置，不跟随聊天模型。

## 验收命令

### 离线验收（不需要 Docker、网络或密钥）

```bash
uv run pytest -q
uv run python -m compileall -q app scripts
node --check app/web/app.js
git diff --check
uv run python -m scripts.acceptance_ch05 \
  --report-json .scratch/ch05-acceptance/offline.json
uv run python -m scripts.evaluate_intents --dry-run
```

`scripts.acceptance_ch05` 用假模型、固定知识报告和临时 SQLite，经过编译图与真实 `/chat/stream`，打印五个场景的 `intent / route / forced_rag / gate / agent_steps / tools / actions / stop_reason`。`evaluate_intents --dry-run` 只用固定序列假模型证明指标、混淆矩阵和错误样例能计算，不代表真实分类效果。默认运行 `uv run python -m scripts.evaluate_intents` 只校验标注集，不调用模型。

### 真实服务冒烟（不调用模型、Milvus 或 MySQL 业务写）

按“快速开始”启动后执行：

```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok"}
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/kb
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/rag-eval
```

以上四个请求检查应用响应和静态资源。第五章的已有冒烟结果见 [开发记录](dev-notes/ch05.md#本机服务冒烟)。

### 五场景真实上游验收（需用户授权）

以下请求会调用真实聊天模型、Milvus 检索并写入 MySQL 会话审计；弱证据题还会写低置信度问题池。执行前确认已获得授权和费用许可，并确保服务、MySQL、Milvus 与知识库都已就绪。

| 场景 | 请求 `message` | 期望 trace / 页面 |
| --- | --- | --- |
| 知识过闸 | `退款多久到账？` | `forced_rag=true`，`gate.passed=true`，先 `sources` 后 `token` |
| 订单到物流 | `订单 1001 的物流到哪了？` | 先 `query_order` 再 `query_logistics`；最短流程 `agent_steps=3`，额外决策仍受 `AGENT_MAX_STEPS` 限制 |
| 投诉按钮 | `我要投诉这次售后。` | `actions=transfer_human → create_ticket`，没有工单写入 |
| 闲聊 | `你好` | `route=闲聊`，固定话术，`agent_steps=0` |
| 弱证据 | `火星殖民地的退款政策是什么？` | 范围判断直接拒绝（重排 0.531 也不放行），`gate.passed=false`，无 `sources`，写问题池 |

同一轮另测两条口语问法：「钱咋还没回我卡里，正常要等多久？」重排 0.109 仍过闸；「我要报销，电子票咋弄？」走业务出口正常回答。证据在 [`.scratch/ch05-acceptance/scope-live.json`](.scratch/ch05-acceptance/scope-live.json)。

单个请求可这样发：

```bash
curl -N -s http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"订单 1001 的物流到哪了？","session_id":"ch05-real-order"}'
```

真实意图评估必须显式传 `--live`，并事先取得模型调用授权：

```bash
uv run python -m scripts.evaluate_intents --live
```

结构化提取仍可使用：

```bash
curl -s http://127.0.0.1:8000/aftersales/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"订单 1001 的卫衣小了，我想换大一码，最好这周就能寄到"}'
```

## 浏览器验收

1. 打开 http://127.0.0.1:8000/ ，输入“订单 1001 的物流到哪了？”。应依次出现「查订单 · 1001」和「查物流 · TRK…」两个工具状态，最终回答带物流进度。
2. 点“开新对话”，问“退货政策是什么？”。答案开始前收到 `sources`，正文附可点击的 `[1]` 引用；点击可查看原文和章节。
3. 点“开新对话”，输入“我要投诉”。回答下按顺序出现“转人工”“建工单”两个独立按钮。点“转人工”只在本地显示“已转接人工客服”和“客服小猫”问候；点“建工单”打开空表单，类别和描述都必填，取消、遮罩和 Esc 都不建单；只有提交表单才请求建单接口。
4. 点“开新对话”，输入“你好”。只出现固定客服话术，没有工具徽章和动作按钮。
5. 弱证据问题应显示固定兜底，只建议补充商品型号或具体情况；不带引用，也不出现动作按钮。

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
| `sources` | `{sources: [{citation, id, answer, section_path, category, url, ...}]}`，来自知识证据闸或业务出口成功的 `query_faq`，在首个 Agent `token` 前发送 |
| `actions` | `{items: [{type: "transfer_human"}, {type: "create_ticket"}]}`，可只含一个；按转人工、建工单的固定顺序去重 |
| `done` | 本轮消息审计写入成功后发送，正常结束 |
| `error` | 模型或数据库等未受控异常，流结束；不发送 `done`，清理该会话检查点，恢复以 MySQL 已提交历史为准 |

`message` 为空返回 422。传不存在的 `session_id` 时，以该 ID 新建会话。

知识回答的 `token` 在证据闸通过、Agent 生成完成且引用校验通过后发送；前端仍逐字显示。漏引或乱引时先按本轮证据重写一次，仍不合格才只发送固定兜底，不发送 `sources`。`sources` 在第一个 Agent `token` 前发送，编号只对本轮回答有效；业务出口调用 `query_faq` 时，结果同样带本轮编号并发送来源。`GET /knowledge/chunks/{id}` 返回当前知识块 JSON，`GET /knowledge/chunks/{id}/view` 显示原文页面；知识块删除后返回 404。点击回答中的引用编号，会在编号附近展示来源浮层，内容为回答时随响应携带的原文。再次点击该编号、点击浮层外、点击“关闭”或按 Esc 可收起；滚动对话、调整窗口或开始新对话也会收起。浮层内可滚动长原文，并通过“打开原文知识块”查看原文页面。

一轮正常事件的相对顺序是：`session` → 工具事件（如有）→ `sources`（如有）→ `token` → `actions`（如有）→ `done`。`sources` 可能在知识证据过闸后出现，也可能在业务出口成功调用 `query_faq` 后出现；两者都在首个 Agent token 前。`actions` 只来自最终 State，放在最后一段 token 之后；没有动作时不发这个事件。分类 JSON、工具参数和工具回合正文不会进入 `token`。

### 检查点与失败清理

同一会话的两轮请求会串行执行，不同会话可以并行。成功轮在最后的 `audit` 节点把用户消息、工具调用与结果、最终回答一次提交到 MySQL，之后才发送 `done`。步数用尽、空回答或知识引用不合格时，系统改用固定兜底完成本轮，照常审计。

模型异常、取消或客户端断开会触发该会话的 SQLite 检查点清理。消息审计提交前出错时，本轮不保存部分消息；已经提交的成功记录保留。下一轮缺少检查点时，系统从 MySQL 成功历史恢复，并按 `HISTORY_MAX_TOKENS` 载入最近消息。

有检查点后，送给模型的旧历史仍按 `HISTORY_MAX_TOKENS` 裁剪，裁剪结果不写回检查点。当前轮的全部消息，包括工具调用和对应结果，不参与裁剪。

检查点文件只适合当前单进程本机运行。保留该文件并继续使用相同 `session_id`，应用重启后可续接会话；浏览器刷新仍会新开对话。聊天检查点与评估结果分开保存，评估续跑使用 `RAG_EVAL_DIR` 中的快照。

### 对话工具参数

Agent 只能使用当前出口绑定的工具；`create_ticket` 不绑定给 Agent。

| 工具 | 入参 | 返回与约束 |
| --- | --- | --- |
| `query_order` | `order_id` | 订单状态、商品、金额、收货城市和 `tracking_no`；未发货或已取消订单的 `tracking_no` 为空 |
| `query_logistics` | `tracking_no` | 承运商、状态、当前位置、预计送达和轨迹；订单号不能替代物流单号，传订单号会在参数校验阶段被拒绝 |
| `query_product` | `product_id` | P1000 系列演示商品的价格和库存；MH- 系列型号规格走知识检索 |
| `query_faq` | `keyword`、可选 `category` | 业务数据出口的常见问题工具；成功结果会按知识块 ID 去重并映射为 `sources`；知识出口不绑定，由强制检索代替 |
| `suggest_actions` | `actions`，1–2 个合法动作 | 只写动作建议；不转接、不建单、不调用工单表 |

### `POST /api/actions/create-ticket`

顾客在工单表单确认后调用：

```json
{"session_id":"当前会话 ID","ticket_type":"投诉","description":"订单一直未处理，希望人工跟进。"}
```

`ticket_type` 固定为退货退款、仅退款、换货、补发、维修、投诉、咨询、其他之一；`session_id` 和 `description` 不能为空白，描述最长 500 字。成功返回 HTTP 200 和 `{"ticket_no":"TK..."}`，只写一张工单，不改变会话状态，也不代表转人工。无效类别或空白字段返回 422，会话不存在返回 404。当前接口没有幂等键：前端会禁用重复提交，但网络重试仍可能创建第二张工单。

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
| `POST /api/kb/search` | 检索自测，请求支持 `{"query":"问题", "category":"精确品类，可省略"}`；品类在召回前过滤 |

## 数据表

| 表 | 内容 |
| --- | --- |
| `knowledge_chunks` | 知识块原文、分类、问法、答案、章节路径、关键条款标记、前后块指针和向量化状态 |
| `qa_extraction_staging` | 历史对话抽取的暂存问答，按批次记录抽取、保留或丢弃状态 |
| `conversations` | 会话壳：会话 ID、用户、处理状态、创建时间 |
| `messages` | 消息流水：user / assistant / tool，含工具调用申请和 `tool_call_id` |
| `tickets` | 工单号、关联会话、问题描述、类型、状态、创建时间 |
| `low_confidence_questions` | 原话 `question`、来源会话 `conversation_id`、入池入口 `entry_point`、原因 `reason`、UTC 时间 `created_at` |

原 `faq` 表在迁移 `0004` 中退役，常见问题改写为知识文档。表结构由 Alembic 管理；`python -m app.db.seed` 可重复执行，不会重复插入演示数据。

LangGraph 检查点不在 MySQL 表里，单独存放在 `CHECKPOINT_PATH` 指向的 SQLite 文件。它只保存运行时会话状态；会话、消息和工单仍以 MySQL 为准。

## 开发与测试

```bash
uv run pytest -q
uv run python -m compileall -q app scripts
node --check app/web/app.js
git diff --check
```

推送 `main` 或提交 PR 时，GitHub Actions 会跑 pytest、`compileall` 和 `node --check`；`git diff --check` 仍在本地收尾时执行。

测试用假模型、临时 SQLite、临时知识目录、内存向量库和假嵌入，不需要 Docker、网络、密钥或 Milvus。第五章覆盖七类分流、分类失败安全出口、知识强制检索与证据闸、投诉/闲聊不生成、订单到物流两步工具、Agent 步数与工具白名单、动作建议、SSE 顺序、建单端点、检查点跨重启和失败清理。旧章节的切分、建库、检索、评估、录入页和反馈测试继续保留。

浏览器测试需要 Playwright；可以临时安装到 `/tmp`，不改项目依赖：

```bash
mkdir -p /tmp/mewhelp-playwright
npm install --prefix /tmp/mewhelp-playwright playwright
NODE_PATH=/tmp/mewhelp-playwright/node_modules \
  node --test tests/browser/action-buttons.cjs tests/browser/citation-popover.cjs
```

动作按钮的桌面和移动端截图保存在 `.scratch/ch05-actions/acceptance/`。意图评估集在 `evaluations/intents/ch05-intents.jsonl`，离线假模型结果只用于验证指标计算；`--live` 真实评估需要单独授权，2026-10-24 的结果为 41/42，见 [开发记录](dev-notes/ch05.md#意图评估)。

项目结构：

```text
app/
  agent/         # LangGraph 状态、确定性节点、ReAct Agent、运行时
  api/           # 路由与依赖
  services/      # 售后提取、历史裁剪和聊天事件；旧聊天编排已退役
  repositories/  # 会话、消息、知识块、工单读写
  knowledge/     # 切分、建库、向量化、检索、挖掘
  rag_eval/      # 页面与 CLI 共用的评估引擎、快照和结果
  tools/         # 五个业务工具、动作控制工具、注册表、执行器
  db/            # 模型、引擎、Alembic 配套、演示数据
  web/           # 零构建聊天页
                 # kb.html / kb.css / kb.js：本机知识库录入页
                 # rag-eval.html / rag-eval.css / rag-eval.js：四策略报告页
  config.py      # .env 配置与启动校验
  model.py       # 聊天、嵌入和重排模型的唯一构造入口
  prompts.py     # 客服、提取与挖掘 Prompt
  factory.py     # 应用装配
  main.py        # uvicorn 入口
knowledge/       # 知识文档与历史对话导出
evaluations/     # pet300 评估集与七类意图标注集
scripts/         # 裸 ReAct 演示、意图评估、五场景验收
migrations/      # Alembic 迁移
compose.yaml     # MySQL 8.4 + Milvus
tests/
docs/
dev-notes/
.scratch/ch01/   # 第一章 spec、计划、任务卡
.scratch/ch01-web/   # 第一章聊天页 spec、计划
.scratch/ch02/   # 第二章 spec、计划、任务卡
.scratch/ch03/   # 第三章 spec、计划、任务卡
.scratch/ch04/   # 第四章 spec、计划、任务卡及历史评估证据
.scratch/kb-entry/ # 知识库录入页 spec、计划、任务卡
.scratch/rag-eval/ # 评估页 spec、计划、任务卡
.scratch/retrieval-query-fix/ # 原话重排修正与验收证据
.scratch/pet300-conflicts/ # 标注、知识冲突修正与验收证据
.scratch/ch05-acceptance/ # 五场景与意图评估的离线输出
```

## 六份知识文档与恢复

当前 `knowledge/` 包含 `product-specs.md`、`product-faq.md`、`after-sales-manual.md`、`returns-policy.md`、`billing-shipping.md`、`member-benefits.md`。初始文档来自 `/Users/yycy/Downloads/python/data/kb`；当前正文已按 [pet300-v2 修正标准](evaluations/pet300/README.md)统一运费并说明未规定的费用、功能和时限。

2026-10-23 的 [替换与修正记录](dev-notes/pet300-conflicts.md)保存了集合 `knowledge_pet_20261023_083455_ba90fe` 的验收状态：52 个知识块，待向量化为 0。旧 `qa_mined` 与抽取暂存候选已备份后退出在线库。当前集合由 `MILVUS_COLLECTION` 配置，知识块和待补数量可在 `/kb` 查看；旧演示历史保持离线。

需要再次完整替换时，先准备已经核对过业务规则的六份来源文档。下载目录中的初始文档仍是修正前版本，直接用于替换会覆盖当前规则。脚本先备份、构建新集合并核对主键，再切换；旧文件移入系统废纸篓，旧集合保留：

```bash
uv run python -m app.knowledge.replace --source /path/to/reviewed-kb
# 恢复冲突修正前的六份知识文件、知识块与集合配置
uv run python -m app.knowledge.replace --restore data/kb-backups/20261023-083455-ba90fe
# 恢复首次六份文档替换之前的旧知识（更早版本）
# uv run python -m app.knowledge.replace --restore data/kb-backups/20261023-033955-281564
```

替换或恢复前停止应用和知识写入任务，完成后重启应用。恢复只处理知识数据，不改会话、消息、工单和低置信度池。备份目录包含恢复清单与数据库快照，应随本地数据一起保管。

## RAG 检索与生成质量评估

打开 http://localhost:8000/rag-eval ，选择“检索 + 生成评估”，再点“运行全部”或“运行本桶”。确认框会显示题目数、生成与裁判模型、并发数和付费调用提示。页面默认端到端模式，也可选择“仅检索评估”。

- 检索段：四策略各测一遍，300 题共 1200 个组合。MRR、Recall@5 和证据覆盖使用章节与原文计算。
- 生成段：只测“混合 + 重排”，300 题各生成一份证据回答。生成与裁判均使用 `LLM_*` 配置，具体模型以运行快照为准。
- 检索与生成逐题衔接：某题的混合重排结果保存后，立即生成与评分，不等其他题检索结束。同一题仍按“检索 → 生成 → 裁判”执行。
- 查询改写、生成与裁判共享 `RAG_EVAL_CONCURRENCY` 上限，默认 10，范围 1–32；不是每一段各占 10。查询计划中的嵌入也在该名额内完成，重排与知识库检索不占聊天模型名额。

页面在检索图表下显示答案要点覆盖图、完整回答率、忠实度和库外问题拒答通过率，不提供全部题目的逐题答案列表；仅在台账中展开裁判标记的个案。JSON 导出包含答案、实际证据与逐项裁判依据；Markdown 导出包含汇总指标和台账。

### 怎样读生成指标

| 指标 | 口径 |
| --- | --- |
| 答案要点覆盖率 | 每题正确表达的标准要点数 ÷ 标准要点总数，再按题平均；可答题被拒答记 0 |
| 完整回答率 | 可答题中覆盖全部标准要点的比例 |
| 忠实度 | 每题有本轮证据支持的事实数 ÷ 事实总数，再按题平均；拒答和无事实答案不参与 |
| 库外问题拒答通过率 | 标注为应拒答的题目中，明确拒答且未夹带无依据事实的比例 |

每项显示有效样本数。失败不计零分，也不算正确拒答。库外拒答按 `should_refuse` 标注判断，不直接按分桶名判断。生成模型不读取标准要点；裁判独立读取最终答案、实际证据和标准要点，由程序检查逐项结果并计算分数。

新裁判先区分事实、一般建议、补充信息请求、权限与不确定性说明。只有事实进入忠实度和编造候选；产品操作、费用、资格条件和政策例外即使写成“建议”，仍需证据支持。裁判必须摘录答案原文，程序只允许空白差异，摘录失真记为失败。JSON 的 `judgment` 保留原有字段，并增加 `rubric_version` 和完整的 `statement_reviews` 分类依据。

聊天 Agent 和评估生成共用 `FACTUAL_BOUNDARIES` 中的事实边界：不混用不同权益或型号的规则，不猜价格、费用和操作步骤，不用“以实际进度为准”弱化规定时限。评估的额外生成规则要求：证据明确写明某个子问题未规定时，说明未知并回答其他有依据的部分；核心完全无依据时拒答。

页面保留“上线管线表现”这一名称，实际评估范围是 `answer_from_evidence` 的证据回答流程：筛选可用来源、分配引用编号，由 `EvidenceGuard` 判断充分性并生成答案，再校验引用，失败时统一拒答。第五章聊天改由 `app/agent/` 的范围与分数证据闸和 ReAct Agent 生成，两者复用检索、来源筛选与编号和事实边界。评估不运行整张聊天图，不评估意图分流、业务工具或动作，也不写入会话、工单或低置信度池。

### 审阅编造个案

“上线管线表现”下方的“编造个案台账”汇总全部历史中的“混合 + 重排”端到端结果，默认只看待审阅。每页显示 20 个个案，也可筛选当前运行及其他审阅状态。

数量分为“涉及题目数、裁判标记陈述数、人工确认编造数”。一题可能有多条标记，同题跨运行分别计数；裁判标记不是人工确认。统计对应所选历史范围，列表数量对应当前审阅状态。全部标记审阅完成后，该题退出待审阅列表，仍可在全部状态中查看。

展开个案，查看生成答案、裁判标记的陈述、判断理由和当时的证据快照。每条陈述可独立保存“确认编造、裁判误判、暂无法判断”，也可恢复待审阅，并附可选备注。人工结论单独保存，不改原裁判分数。审阅中轮询不会覆盖输入，保存失败可保留输入重试。

JSON 下载包含逐条人工审阅记录，Markdown 下载包含台账和人工结论。新旧历史中的混合重排裁判结果都可审阅，不重新调用模型。其他策略的原始数据和已存审阅记录保留，不进入台账。接口和保存说明见 [编造个案台账](dev-notes/hallucination-ledger.md)。

### 从命令行运行

下面命令会调用真实服务并产生费用；CLI 未传 `--mode` 时仍只跑检索。

```bash
# 四策略检索 + 混合重排生成与裁判
uv run python -m app.rag_eval.cli --mode end_to_end
# 先测单题或指定分桶
uv run python -m app.rag_eval.cli --mode end_to_end --ids B1
uv run python -m app.rag_eval.cli --mode end_to_end --buckets B_model E_multi
# 只跑检索（兼容原用法）
uv run python -m app.rag_eval.cli
# 知识、标注、模型配置与实现均未变化时继续
uv run python -m app.rag_eval.cli --resume RUN_ID
```

API `POST /api/rag-eval/runs` 新增可选字段 `mode`：`retrieval` 为默认值，`end_to_end` 增加生成评估。运行信息分别返回 `retrieved / total`、`generated`、`generation_completed / generation_total` 和两段失败数。报告新增 `quality`，原检索 `series` 保持不变。

CLI 和页面共用任务锁、知识快照、查询计划和 SQLite 结果，`RAG_EVAL_DIR` 默认 `data/rag-eval`。停止后不启动新题，执行中的调用完成后保存。裁判失败再续跑会复用已保存答案；成功的检索组合和裁判结果不会重跑。知识、题目、模型、阈值或相关实现变化后必须新建运行。

评估集见 [pet300-v2 标注与依据](evaluations/pet300/README.md)，保留原始 300 题，A/B/C/D/E 各 60 题，以及 v1 标注。当前 33 题的 37 条标注问题已修正，待处理冲突为 0；页面保留修正理由与知识依据。旧 20 题材料仅作历史记录。MRR 按必需章节组最早命中的排名倒数取平均；Recall@5 计算 Top-5 覆盖的必需章节组比例；证据覆盖机械匹配 Top-10 原文中的标准要点和标注同义写法。应拒答题不参与检索指标；修正后 D3、D30 可答，A28、A47 应拒答。

历史运行保留当时的快照和结果。此前暂停的 `b22f34d086804a0cbb19fefc7d2f5a45` 使用修正前快照，检索 1200/1200、生成 72/1200、0 失败；该运行不自动恢复，也不改写其结果；旧生成运行只读，新功能须新建运行。纯检索历史显示“未运行生成评估”。

实现与验收见 [生成质量评估记录](dev-notes/rag-generation-quality.md)。
裁判分类、生成约束与小样本复评题号见 [误报修正记录](dev-notes/rag-judge-fix.md)；24 题真实复评的指标、改善与剩余漏查见 [真实复评记录](dev-notes/rag-judge-recheck-20261024.md)。规则修改仅用于新建运行，历史答案、标记、分数与人工结论不重算。

## 本章边界

- 指代消解仍是原样透传；意图分类会读取有限近期对话帮助理解追问，但不做正式改写。
- 主力 Agent 默认最多 6 次模型决策、每次最多 3 个工具调用；达到上限进入固定兜底，不跨轮保留未完成的工具计划。
- 检查点使用单文件 SQLite，只支持当前单进程本机运行；多实例部署需要另换共享检查点。异常轮删除检查点，成功轮以 MySQL 审计为准。
- 建单接口没有幂等键。前端防止同一表单重复提交，但服务端重试可能生成第二张工单。
- `bm25` 和 `hybrid` 在范围判断通过后，只要求有检索结果；RRF 和 BM25 分数不能套用余弦或重排阈值。
- Agent 先拿到完整模型响应再发最终 token，首字延迟高于真正逐 token 输出；这是为了避免工具回合正文和内部 JSON 泄漏。
- 满意度不向后端上报，低置信度问题池暂不提供管理页面。
- 知识库录入页只在本机使用，只做新增和查看；不做编辑、删除、版本管理与多租户。
- 订单和商品工具按编号返回演示数据；物流工具按可复现的发货记录查询，不接真实业务 API。
- 页面刷新后仍从空白对话开始；聊天记录写入数据库，本章不提供读取历史接口。
- 服务没有认证和限流，只在本机或可信内网运行。
- 当前 Compose 将 MySQL 的 3306 端口映射到所有主机网卡。只供本机使用时，应改为 `127.0.0.1:3306:3306` 并重建 MySQL 容器后生效；变更前安排应用停用时间。

## 文档

- [第五章需求规范](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/8)
- [第五章实现计划](https://github.com/yycy134679/MewHelp-ai-customer-service/issues/9)
- [第五章开发记录](dev-notes/ch05.md)
- [Workflow + ReAct 架构决策](docs/adr/0004-workflow-react-agent.md)
- [七类意图标注集](evaluations/intents/ch05-intents.jsonl)
- [第四章需求规范](.scratch/ch04/spec.md)
- [第四章实现计划](.scratch/ch04/plan.md)
- [第四章开发记录](dev-notes/ch04.md)
- [混合检索存储决策](docs/adr/0003-milvus-hybrid-search.md)
- [300 题评估集与评分标准](evaluations/pet300/README.md)
- [评估页演进与历史结果](dev-notes/rag-eval.md)
- [原话重排与检索诊断](dev-notes/retrieval-query-fix.md)
- [pet300 标注与知识冲突修正](dev-notes/pet300-conflicts.md)
- [十题重排与回答耗时记录](.scratch/rag-latency/report.md)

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
