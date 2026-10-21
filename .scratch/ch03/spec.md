# 第三章：知识库与向量语义检索 · Spec

Status: ready-for-agent

## 问题陈述

第二章的 query_faq 用 SQL LIKE 匹配 faq 表。顾客问“邮费是多少”，FAQ 里只写了“运费”，于是查不到，客服只能建议转人工（见 [dev-notes/ch02.md](../../dev-notes/ch02.md)）。店铺规则也只有 12 条手写问答，退货政策、售后手册这类长文档进不来，人工客服在历史对话里回答过的大量问题也没有沉淀。

## 解决方案

建立知识库，把 query_faq 的内部实现换成向量语义检索；工具名、入参和出参不变，模型和聊天页无感。

- **离线建库**：知识文档（Markdown）按标题层级切成知识块，写入 MySQL 的 knowledge_chunks 表，再向量化写入 Milvus 集合 knowledge。
- **对话挖知识**：定时任务读取人工客服的历史对话导出，分批交给 LLM 抽取问答对，先进暂存表，全部抽完后整体去重，保留项作为知识块入库。
- **在线检索**：query_faq 把关键词向量化，到 Milvus 取 Top-K，按 id 回 MySQL 读原文，过滤低分后返回。

本章只做 dense 向量单路检索。

## 用户故事

1. 作为顾客，我问“邮费是多少”，客服能依据运费规定直接回答，不再说查不到
2. 作为顾客，我用口语问退款时效、换货、发票等问题，客服能找到说法不同但意思相同的规定
3. 作为顾客，我问店铺没有规定的事，客服仍如实说没找到并建议转人工
4. 作为知识运营，我把退货政策、商品常见问题、售后手册写成 Markdown 放进 knowledge/ 目录，一条命令建库
5. 作为知识运营，我修改文档后重跑建库，只有改动的知识块重新向量化，删掉的内容从知识库消失
6. 作为知识运营，我在标题末尾写【关键条款】，这条规则会被标记为关键条款
7. 作为知识运营，我能在 MySQL 里直接看到每个知识块的原文、章节路径、前后块和向量化状态
8. 作为开发者，建库中途断了，我重跑同一条命令就能把漏向量化的知识块补齐，不产生重复向量
9. 作为开发者，Milvus 数据卷被清空后，重跑建库能从 MySQL 全量恢复向量
10. 作为知识运营，我把人工客服对话导出放进 knowledge/history/，定时任务自动抽出问答对并入库
11. 作为知识运营，同一个问题在多个会话里被问过，入库后只留一条知识块，多种问法合并在一起
12. 作为知识运营，挖出的问答和知识库已有内容重复时，不会再入库一遍
13. 作为开发者，自动化测试不连 Milvus、嵌入服务和真实模型也能跑完

## 实现决策

### 术语与决策记录

术语见 [GLOSSARY.md](../../GLOSSARY.md)：知识文档、知识块、问法、关键条款、历史对话、挖掘问答对、建库。架构决策见 [ADR 0001](../../docs/adr/0001-mysql-authoritative-milvus-vectors.md)（MySQL 权威源、Milvus 只存向量）和 [ADR 0002](../../docs/adr/0002-mine-human-agent-history-only.md)（只挖人工客服对话）。

### 运行环境与配置

- compose.yaml 增加 Milvus Standalone 三个容器，`docker compose up -d --wait` 与 MySQL 一起启动：

| 服务 | 镜像 | 说明 |
| --- | --- | --- |
| milvus-etcd | `quay.io/coreos/etcd:v3.5.25` | Milvus 元数据，不对外暴露端口 |
| milvus-minio | `milvusdb/minio:RELEASE.2024-12-18T13-15-44Z` | 向量文件存储，不对外暴露端口。Docker Hub 上的 `minio/minio` 已无法拉取，改用 Milvus 官方维护的这个镜像 |
| milvus | `milvusdb/milvus:v2.6.25` | 端口只绑定 `127.0.0.1:19530`（gRPC）和 `127.0.0.1:9091`（健康检查 `/healthz`），无认证；依赖另两个服务健康后启动，`start_period` 90 秒 |

  三个服务各用一个命名数据卷。本机实测从冷启动到三者 healthy 约 15 秒。
- 新增依赖 `pymilvus==2.6.17`（2.6 系列最新稳定版）。使用 `MilvusClient` 的 `create_collection`、`upsert`、`delete(ids=...)`、`search`、`query(output_fields=["count(*)"])`，以上用法已在 v2.6.25 上实测通过；`search` 结果中 `distance` 即余弦相似度，越大越相似。
- 嵌入模型通过 langchain-openai 的 `OpenAIEmbeddings` 调用硅基流动的 OpenAI 兼容接口，必须设置 `check_embedding_ctx_length=False`：默认值会先用 tiktoken 把文本转成 token id 再发送，硅基流动只接受原文。模型名为 `BAAI/bge-m3`，输出 1024 维、已归一化的向量。
- API Key 只写进 `.env`（已被 .gitignore 忽略）；`.env.example` 只放占位值。
- 新增配置：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `EMBEDDING_API_KEY` | 必填 | 硅基流动 API Key，缺少时启动报错 |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 输出 1024 维、已归一化 |
| `MILVUS_URI` | `http://127.0.0.1:19530` | |
| `MILVUS_COLLECTION` | `knowledge` | |
| `RETRIEVAL_TOP_K` | 3 | |
| `RETRIEVAL_MIN_SCORE` | 0.55 | 余弦相似度下限 |
| `MINING_BATCH_SIZE` | 20 | 每批送给 LLM 的会话数 |
| `DEDUPE_THRESHOLD` | 0.92 | 挖掘去重的相似度下限 |

### 数据表

Alembic 迁移 0004 建两张表并删除 faq 表；downgrade 反向执行，恢复空的 faq 表。下面的 DDL 是迁移的目标结构，在给定 DDL 基础上补了两列：

- knowledge_chunks.content_hash：分类、问法、答案三格的 SHA-256。主键是自增的，重跑建库时靠它识别“同一个知识块”。
- qa_extraction_staging.category：LLM 抽取时从固定分类中选择，入库时作为知识块的分类。

~~~sql
SET NAMES utf8mb4;

CREATE TABLE knowledge_chunks (
  id               BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'chunk 主键,与 Milvus 集合主键对齐',
  category         VARCHAR(255)    NOT NULL                COMMENT '分类 / 上级标题路径,进向量化文本',
  questions        TEXT            NOT NULL                COMMENT '问法或本节标题,多个问法换行分隔,进向量化文本',
  answer           TEXT            NOT NULL                COMMENT '正文答案,进向量化文本',
  content_hash     CHAR(64)        NOT NULL                COMMENT 'category+questions+answer 的 SHA-256,重跑建库识别同一块',
  section_path     VARCHAR(512)    NULL                    COMMENT '章节路径,元数据,溯源用,不进向量',
  content_type     VARCHAR(32)     NULL                    COMMENT '内容类型:faq / policy / manual / qa_mined,元数据',
  is_key_clause    TINYINT(1)      NOT NULL DEFAULT 0      COMMENT '是否关键条款,0 否 1 是,元数据',
  prev_chunk_id    BIGINT UNSIGNED NULL                    COMMENT '前一块指针,元数据',
  next_chunk_id    BIGINT UNSIGNED NULL                    COMMENT '后一块指针,元数据',
  vector_id        VARCHAR(64)     NULL                    COMMENT 'Milvus 集合 knowledge 里的主键,写入后回填',
  vectorize_status ENUM('pending','done') NOT NULL DEFAULT 'pending' COMMENT '待向量化 / 已向量化,双写幂等靠它',
  created_at       DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  updated_at       DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (id),
  UNIQUE KEY uk_content_hash (content_hash),
  KEY idx_category (category),
  KEY idx_vectorize_status (vectorize_status),
  CONSTRAINT fk_chunks_prev FOREIGN KEY (prev_chunk_id) REFERENCES knowledge_chunks (id) ON DELETE SET NULL,
  CONSTRAINT fk_chunks_next FOREIGN KEY (next_chunk_id) REFERENCES knowledge_chunks (id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='知识库 chunk 原文权威源';

CREATE TABLE qa_extraction_staging (
  id               BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '暂存行主键',
  batch_no         VARCHAR(64)     NOT NULL                COMMENT '抽取批次号,一批几十个会话跑一次,分批防串味、按批追溯',
  source_ref       VARCHAR(255)    NULL                    COMMENT '来源会话 / 导出文件标识,溯源用,不入最终知识库',
  question         TEXT            NOT NULL                COMMENT 'LLM 从会话抽出的用户问法',
  answer           TEXT            NOT NULL                COMMENT 'LLM 从会话抽出的客服答案',
  category         VARCHAR(64)     NOT NULL                COMMENT 'LLM 从固定分类中选定,入库时作为知识块分类',
  status           ENUM('extracted','kept','discarded') NOT NULL DEFAULT 'extracted' COMMENT '已抽出待去重 / 去重保留 / 去重丢弃',
  created_at       DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '抽取写入时间',
  PRIMARY KEY (id),
  KEY idx_batch_no (batch_no),
  KEY idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='历史对话抽 QA 的离线中转暂存表:分批抽取、整体去重,保留项入 knowledge_chunks,建库完成可清空';
~~~

SQLAlchemy 模型中的 vectorize_status 和 status 用 `Enum` 类型：MySQL 上是原生 ENUM，测试用的 SQLite 上自动变成字符串加 CHECK 约束。迁移按上面的 DDL 写 MySQL 原生类型和中文 COMMENT。

knowledge_chunks 字段含义：

| 字段 | 填法 |
| --- | --- |
| category | 文档知识块：上级标题路径，如“退货政策 > 运费”；挖掘问答对：抽取时选定的分类 |
| questions | 商品 FAQ：三级标题里的真实问法；政策、手册：所在章节标题；挖掘问答对：合并后的多种问法，换行分隔 |
| answer | 正文 |
| section_path | 文档标题到本节的完整路径；挖掘问答对为“历史对话 > 分类” |
| content_type | 取文档 front matter 的 `content_type`（faq / policy / manual）；挖掘问答对为 `qa_mined` |
| is_key_clause | 标题以【关键条款】结尾时为 1，标记本身不进正文 |
| prev_chunk_id / next_chunk_id | 同一文档内按出现顺序串起来；挖掘问答对为空 |
| vector_id | 向量写入后回填，等于主键的字符串 |
| vectorize_status | pending / done |

向量化文本为“分类：…\n问法：…\n答案：…”，其余字段只存不进向量。Milvus 集合 knowledge 只有两个字段：`id`（INT64 主键，等于 MySQL 主键）和 `vector`（1024 维），索引为 AUTOINDEX + COSINE，一致性级别 Strong。

### 文档切分

知识文档放在 `knowledge/*.md`，开头用 front matter 声明 `title` 和 `content_type`。

1. 按标题层级切成章节；每个有正文的章节单独成块，空章节跳过。
2. 正文不超过 500 字的章节为一块；超过时递归切分，分隔符依次为空行、换行、句末标点（。！？；）、逗号、单字。
3. 同一章节的相邻块之间加不超过 80 字的重叠：取上一块末尾能完整放进 80 字的若干整句，一句也放不下就不加。每块都以完整的句子开始。
4. 超过 10 行或超过 500 字的表格按行切，每块最多 10 行，并复制表头和分隔行；较小的表格和正文一起处理。
5. 同一次建库中内容完全相同的知识块只保留第一个。

### 建库与双写

命令：`uv run python -m app.knowledge.build`，可选 `--docs`（默认 knowledge）和 `--batch-size`（默认 32）。

1. 确保 Milvus 集合存在。集合是新建的，就把全部 done 的知识块回退为 pending。
2. **同步 MySQL**（一个事务）：按 content_hash 对比本次切出的知识块。已有的跳过，只更新元数据；新出现的插入为 pending；库里有、本次文档中已没有的文档知识块删除。挖掘问答对不参与这一步。最后重算前后块指针。
3. 被删知识块的 id 从 Milvus 删除。
4. **向量化**：按主键顺序每次取一批 pending 知识块，调用嵌入接口，以 MySQL 主键为 Milvus 主键 upsert，再回填 vector_id、状态改为 done。每批提交一次并打印进度。

任一步中断，重跑同一命令即可：已 done 的跳过，pending 的继续补齐。如果中断发生在 Milvus 写完、MySQL 回填之前，重跑会对同一主键再次 upsert，不会产生重复向量。

### 在线检索

- query_faq 的名称、说明文字、`keyword` 参数（1–20 字）和返回结构 `[{question, answer, category}]` 不变。
- 实现：关键词向量化 → Milvus 取 Top-K → 丢弃相似度低于 `RETRIEVAL_MIN_SCORE` 的结果 → 按 id 从 MySQL 读 done 状态的知识块，保持相似度顺序。question 取 questions 的第一行。MySQL 查不到的 id 跳过。
- 全部低于阈值时返回空列表，System Prompt 中“没有命中时说明没找到并建议转人工”的规则继续生效。
- 知识库通过新的依赖注入接缝交给工具执行器，测试中替换为内存向量库和假嵌入。
- 嵌入服务或 Milvus 连接失败按“系统暂时不可用”处理，沿用第二章只读工具的重试规则；单次超时仍为 `TOOL_TIMEOUT_SECONDS`，实测一次嵌入请求加检索在 1 秒内完成。

阈值依据：用 BGE-M3 对原 12 条 FAQ 的“分类 + 问法 + 答案”文本实测检索：

| 查询 | 第 1 名 | 相似度 | 第 2 名相似度 |
| --- | --- | --- | --- |
| 邮费 | 运费怎么计算？ | 0.684 | 0.558 |
| 邮费是多少 | 运费怎么计算？ | 0.720 | 0.533 |
| 寄回来的快递费谁出 | 退货运费谁承担？ | 0.667 | 0.657 |
| 钱什么时候退给我 | 退款多久到账？ | 0.763 | 0.642 |
| 今天天气怎么样 | 退货政策是什么？ | 0.386 | 0.381 |
| 你们卖手机吗 | 商品有质量问题怎么处理？ | 0.480 | 0.469 |

相关问题的第 1 名都在 0.66 以上，无关问题最高 0.48，0.55 落在两者之间。知识库扩充后若出现误命中或漏召回，调整 `RETRIEVAL_MIN_SCORE` 即可。

### 对话挖知识

命令：`uv run python -m app.knowledge.mine`，可选 `--input`（默认 knowledge/history）。定时由系统 cron 负责，README 给出 crontab 写法。

- 输入：`*.jsonl` 人工客服对话导出，每行一个会话：`{"conversation_id": "...", "messages": [{"role": "customer|agent", "content": "..."}]}`。仓库附一份约 30 个会话的演示导出，包含问法不同的重复问题、已在知识库中的问题、寒暄和只涉及个人订单的会话。
- 分批：每个文件按顺序每 `MINING_BATCH_SIZE` 个会话一批，批次号为“文件名#起止序号”。暂存表里已有该批次号的批次跳过。
- 抽取：每批调用一次 `LLM_MODEL` 的结构化输出，只抽取人工客服给出的、对其他顾客通用的店铺规则；跳过寒暄、个人订单状态和客服不确定的回答。每条包含会话 id、问法、答案和分类（退货、换货、退款、运费、物流、发票、商品、订单、售后、其他）。会话 id 不在本批中的条目丢弃。每批写入暂存表后提交，source_ref 为“文件名#会话 id”，状态 extracted。
- 整体去重：全部批次结束后，先把 pending 知识块向量化，再处理全部 extracted 行：
  1. 计算每条问法的向量，与已有组首条的相似度不低于 `DEDUPE_THRESHOLD` 的归入该组。
  2. 每组保留答案最长的一条，其余问法去重后换行合并进 questions。
  3. 用保留条目的向量化文本到 Milvus 查最相似的已有知识块，相似度不低于阈值时整组丢弃。
  4. 保留项标为 kept 并插入 knowledge_chunks（content_type 为 qa_mined，状态 pending），其余标为 discarded。状态更新和插入在同一个事务内。content_hash 已存在时视为重复，标为 discarded。
  5. 再执行一次向量化。

去重阈值依据（BGE-M3 实测）：同义问法之间的相似度为 0.909–0.978，例如“退款多久能到账”和“钱什么时候退回来”为 0.909；意思不同但措辞接近的问法在 0.85 以下，例如“退款多久能到账”和“换货多久发出”为 0.813。挖出的退款问答与知识库中的退款 FAQ 整段相似度为 0.98，与无关知识为 0.54。

因此 0.92 能挡住与已有知识重复的问答。“退款多久能到账”和“钱什么时候退回来”这类改写幅度较大的同义问法会被分成两组，两组都与已有知识重复时一起被丢弃，不影响结果。

### 演示数据与运行步骤

- `python -m app.db.seed` 不再写 FAQ，只写示例会话和工单，输出中去掉 faq 计数。知识统一由建库命令写入。
- README 的运行步骤改为：`docker compose up -d --wait` → `uv run alembic upgrade head` → `uv run python -m app.db.seed` → `uv run python -m app.knowledge.build` →（可选）`uv run python -m app.knowledge.mine` → 启动服务。
- 聊天页示例问题“邮费是多少”保留；侧栏说明不变。

## 测试决策

- 只观察外部行为：切分结果、knowledge_chunks 和暂存表中的数据、向量库中的 id 集合、query_faq 的返回值和聊天流事件。
- 接缝：向量库接口（Milvus 实现 / 内存实现）、LangChain Embeddings（测试用按字符二元组散列的假嵌入）、知识库依赖、假模型的结构化输出队列。
- 覆盖：标题层级与字段填法、关键条款标记、递归切分与整句重叠、大表格复制表头；建库后状态与指针、重跑幂等、文档修改后的增删、向量写入中途失败后重跑补齐、Milvus 写完未回填后重跑不重复、集合新建后全量回退；query_faq 契约不变、低分过滤、空结果；挖掘分批写入暂存表、已处理批次跳过、组内合并、与已有知识重复时丢弃、保留项入库并向量化。
- 真实环境验收（记录在 `dev-notes/ch03.md`）：
  1. 浏览器问“邮费是多少”，徽章为“查常见问题 · 邮费”，回答给出满 99 元包邮、未满收 8 元的运费规定
  2. 建库过程中强行中断，查看 MySQL 中 pending 数量，重跑后全部 done，Milvus 实体数等于 knowledge_chunks 行数

## 范围外

- 关键词召回、BM25、混合检索、重排、查询改写
- 带引用回答和前端引用展示
- 知识运营后台、问题池、文档上传接口
- 文档版本管理与多租户
