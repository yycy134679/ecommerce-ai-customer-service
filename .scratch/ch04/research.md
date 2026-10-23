# 第四章官方接口调研

调研日期：2026-10-23。本机版本：Milvus 2.6.25、pymilvus 2.6.17。

结论：Milvus 2.6 原生 BM25 可用，但 BM25 Function 必须在建集合时定义，已有集合不能原地补上。本章采用新集合、RRF 只排序、远端重排；内置 `chinese` analyzer 保持不变。内置 analyzer 不转小写，因此写入 Milvus 的检索文本和查询文本都要先 `casefold`，MySQL 原文和引用展示不变。BGE 重排模型可以本地跑，但当前项目环境没有 torch、transformers 或 FlagEmbedding，本章不安装这些依赖。

## 本章已定方案

- 新建 `knowledge_hybrid_v1`，旧 `knowledge` 保留，不原地升级。
- dense 与 BM25 各取 50 条，`RRFRanker(k=60)` 融合；RRF 分只用于排序，不套余弦阈值 0.55。
- 品类过滤在召回前执行，dense 和 BM25 两个请求都带同一个 `category` 过滤条件。
- 使用远端 `/rerank` 调 `BAAI/bge-reranker-v2-m3`；本地推理只作为备选，不进入本章交付。
- 保留内置 `{"type": "chinese"}` analyzer。写入 Milvus 的 `text` 和查询文本先做 `casefold`；MySQL 原文、引用和页面展示保持原样，不新增第二份 MySQL 原文。

## 关键限制

1. **已有集合不能加 BM25 Function。** Milvus 2.6.25 实测：可以先给已有集合加 nullable 的 `SPARSE_FLOAT_VECTOR` 字段，但随后调用 `add_collection_function` 添加 BM25 会报错 `code=1100, message=currently does not support adding BM25 function`。官方 2.6 检索规则也写明，BM25 Function 和 analyzer 必须在建集合时定义。[Search Patterns v2.6](https://blog.milvus.io/docs/v2.6.x/search_patterns.md)  [Add Fields v2.6](https://milvus.io/docs/v2.6.x/add-fields-to-an-existing-collection.md)
2. **内置 `chinese` analyzer 区分大小写，本章用 casefold 补上。** 实测文档写入 `iPhone 15`，查询 `iphone` 返回空；查询 `iphone 15` 只命中 `15`，分数约为完整命中的一半。本章保留内置 `{"type": "chinese"}`，在写入 Milvus 的 `text` 和查询文本进入 Milvus 前统一 `casefold`；MySQL 原文、引用和展示不改。索引和查询因此使用同一套小写词项，Milvus 里仍是同一份可重建检索文本。
3. **RRF 分数不是相似度。** 两路各取 50 条、`k=60` 时，融合分数大约在 0.016–0.033，只表示排名，不能拿 0.55 判断相关。BM25 分数也没有固定上限，实测有 3.73 的命中。
4. **原生 BM25 需要把检索文本存进 Milvus。** 这与 ADR 0001 的“Milvus 只存向量”冲突。ADR 0003 的处理方式是对的：MySQL 仍是原文权威源，Milvus 的 `text` 和 `category` 只是可重建副本。
5. **本地重排的分数口径与远端不同。** FlagEmbedding 默认返回原始 logit，可为负数，不是 0–1。只有 `normalize=True` 才做 sigmoid。当前代码按 0–1 校验远端分数；换成本地原始 logit 会直接报错。

## 1. Milvus 2.6 原生 BM25

### 1.1 建集合时必须定义 Function

BM25 Function 把 `VARCHAR` 文本转成稀疏向量，Milvus 在写入和查询时自动调用。建集合时需要同时准备：

- 主键字段。
- 打开 analyzer 的 `VARCHAR` 文本字段。
- 保存 BM25 输出的 `SPARSE_FLOAT_VECTOR` 字段。
- `FunctionType.BM25` 的 Function。
- 稀疏字段上的 `SPARSE_INVERTED_INDEX` 索引，metric 为 `BM25`。

官方示例见 [BM25 Function](https://milvus.io/docs/bm25-function.md) 和 [Full Text Search v2.6](https://blog.milvus.io/docs/v2.6.x/full-text-search.md)。

### 1.2 可用的 schema 与索引

```python
from pymilvus import DataType, Function, FunctionType, MilvusClient

client = MilvusClient(uri="http://127.0.0.1:19530")
schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
schema.add_field(
    "text",
    DataType.VARCHAR,
    max_length=65535,
    enable_analyzer=True,
    analyzer_params={"type": "chinese"},
)
schema.add_field("category", DataType.VARCHAR, max_length=64)
schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
schema.add_function(
    Function(
        name="text_bm25",
        input_field_names=["text"],
        output_field_names=["sparse"],
        function_type=FunctionType.BM25,
    )
)

indexes = MilvusClient.prepare_index_params()
indexes.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
indexes.add_index(
    field_name="sparse",
    index_type="SPARSE_INVERTED_INDEX",
    metric_type="BM25",
)

client.create_collection(
    collection_name="knowledge_hybrid_v1",
    schema=schema,
    index_params=indexes,
    consistency_level="Strong",
)
```

要点：

- `VARCHAR.max_length` 的单位是字节，范围 1–65,535。中文按 UTF-8 约 3 字节一个字。当前知识块很短，65,535 够用。[VarChar Field](https://milvus.io/docs/string.md)  [Milvus Limits](https://milvus.io/docs/limitations.md)
- 2.6 使用 `VARCHAR`，不要照 3.0 文档改用 `TEXT`。`TEXT` 是 3.0 的字段类型；2.6 的 BM25 输入要求是 `VARCHAR`。
- `MAX_LENGTH` 建好后不能改。2.6 只能加新的 nullable 字段，不能改已有字段。
- `text` 存 `casefold` 后的检索文本；查询文本进 Milvus 前也做同样的 `casefold`。MySQL 的 `questions` 和 `answer` 保持原样，引用和页面展示仍读 MySQL。
- 写入时不要提供 `sparse`。Milvus 会根据 `text` 自动生成。`insert` 和 `upsert` 都支持省略 `sparse`；本机实测 upsert 更新文本后，旧的 BM25 词项也会消失。
- `create_collection` 同时传 `schema` 和 `index_params` 时，Milvus 会自动建索引并加载集合。已有集合如果没加载，检索前要调用 `load_collection`。[Search Patterns v2.6](https://blog.milvus.io/docs/v2.6.x/search_patterns.md)

### 1.3 索引参数

官方推荐：

- `index_type="SPARSE_INVERTED_INDEX"`
- `metric_type="BM25"`
- `bm25_k1` 默认 1.2，允许范围 [1.2, 2.0]，控制词频饱和。
- `bm25_b` 默认 0.75，范围 0–1，控制文档长度归一化。
- `inverted_index_algo` 默认 `DAAT_MAXSCORE`；也可选 `DAAT_WAND`、`TAAT_NAIVE`。

来源：[Full Text Search v2.6](https://blog.milvus.io/docs/v2.6.x/full-text-search.md)。

### 1.4 BM25 分数

BM25 文档分数是各个命中词项分数的和：

```
term_score = IDF(term) * TF_boost(term, document, k1) * length_normalization(document, b)
document_score = sum(term_score over matched terms)
```

因此：

- 分数越高越相关。
- 分数没有固定上限，也不能跨语料直接比较。
- 不能用余弦阈值判断 BM25 命中。当前 `retrieval_min_score=0.55` 只适用于 dense。

本机实测：查询 `退货期限` 时，相关文档 BM25 分数为 1.73；查询 `羽绒服 换货` 时为 3.73。来源：[BM25 Function](https://milvus.io/docs/bm25-function.md)。

### 1.5 chinese analyzer 的实际行为

内置 `chinese` analyzer 等于：

```python
{"tokenizer": "jieba", "filter": ["cnalphanumonly"]}
```

它不接受可选参数。`cnalphanumonly` 会删掉包含中文、英文字母、数字以外字符的 token，所以标点会被去掉，英文和数字保留。[Chinese](https://milvus.io/docs/chinese-analyzer.md)  [Cnalphanumonly](https://milvus.io/docs/cnalphanumonly-filter.md)

本机 `run_analyzer` 实测：

| 原文 | 内置 `chinese` 输出 |
| --- | --- |
| 七天无理由退货怎么申请？ | `['七天','无','理由','退货','怎么','申请']` |
| iPhone 15 退货期限是7天吗？ | `['iPhone','15','退货','期限','是','7','天','吗']` |
| 羽绒服尺码 M 号偏小，能换货吗？ | `['羽绒','羽绒服','尺码','M','号','偏','小','能','换货','吗']` |
| 订单号 202610230001 的物流到哪了？ | `['订单','单号','订单号','202610230001','的','物流','到','哪','了']` |

三个直接影响：

- 内置 analyzer 不做小写归一化。`iPhone` 和 `iphone` 是两个词项。
- 它不做停用词过滤，`的`、`吗`、`怎么` 都会进入 BM25。常见词会被 IDF 降权，但仍占索引。
- jieba 会输出重叠词，例如 `羽绒` 和 `羽绒服`。这能提高召回，也会增加词频。

本机 BM25 实测，文档写入 `iPhone 15 支持七天无理由退货`，查询直接走内置 `chinese`：

| 查询 | 结果 |
| --- | --- |
| `iphone` | 无命中 |
| `iPhone` | 命中，分数 0.672 |
| `iphone 15` | 只命中 `15`，分数 0.672；小写归一化后完整命中为 1.344（对照） |
| `bge-m3`，文档为 `BGE-M3` | 无命中 |

这组结果说明：内置 analyzer 保留英文大小写，不做小写归一化。本章的处理是在应用侧统一 `casefold`：写入 Milvus 的检索文本和查询文本都变成小写词项，再交给内置 `chinese` 分词。MySQL 里的 `iPhone 15` 不变，引用仍显示原文。自定义 analyzer 也能解决同样的问题，但本章不采用，避免再引入一套 analyzer 配置。

内置 `chinese` 还有一条容易误读：它不输出拼音。用户用拼音搜中文时不会命中。当前需求没有要求拼音，可以不做。[Chinese](https://milvus.io/docs/chinese-analyzer.md)

### 1.6 2.6 的限制

- BM25 Function 只能在建集合时定义。2.6 不能后加；3.0 才支持“给已有集合加 Function 和它生成的向量字段”，而且要求 Storage V3。[Alter Collection Schema](https://milvus.io/docs/add-fields-to-an-existing-collection.md)
- 一个 BM25 Function 只能有一个输入字段和一个输出字段。多个文本字段要建多个 Function。
- BM25 生成的 `sparse` 字段不能出现在 `output_fields` 里；只能输出 `text`、`id` 等标量字段。[Full Text Search v2.6](https://blog.milvus.io/docs/v2.6.x/full-text-search.md)
- 2.6 的 “Add Fields” 页面说向量字段不能加；3.0 页面又说 2.6.18+ 可以加用户自定义向量字段。本机 2.6.25 实测可加 nullable 稀疏字段，但这不改变“BM25 Function 不能后加”的结论。两页文档存在版本差异，以 2.6.25 实测为准。

## 2. dense 与 BM25 各 50 条，再用 RRF 融合

### 2.1 请求结构

```python
from pymilvus import AnnSearchRequest, RRFRanker

dense_req = AnnSearchRequest(
    data=[query_vector],
    anns_field="vector",
    param={"metric_type": "COSINE"},
    limit=50,
    expr="category == {category}",
    expr_params={"category": category},
)
sparse_req = AnnSearchRequest(
    data=[query_text],
    anns_field="sparse",
    param={"metric_type": "BM25"},
    limit=50,
    expr="category == {category}",
    expr_params={"category": category},
)

results = client.hybrid_search(
    collection_name="knowledge_hybrid_v1",
    reqs=[dense_req, sparse_req],
    ranker=RRFRanker(k=60),
    limit=50,
)
```

规则：

- 每个 `AnnSearchRequest` 只能放一个查询向量或一条文本，不能放多条。
- `limit=50` 是每一路进入融合的候选数，不是最终返回数。两路最多给 RRF 100 条候选。
- 最后的 `limit` 是融合后的返回数。若最后只要 10 条，可传 10；若要给重排更多候选，可传 50 再截取。
- `hybrid_search` 每次只能用一个 ranker。
- `AnnSearchRequest.param` 里的 `offset` 在 hybrid search 中会被忽略；分页用顶层 `offset`，而且每个子请求的 `limit` 要覆盖 `offset + limit`。

来源：[hybrid_search API v2.6](https://milvus.io/api-reference/pymilvus/v2.6.x/MilvusClient/Vector/hybrid_search.md)  [Search Patterns v2.6](https://blog.milvus.io/docs/v2.6.x/search_patterns.md)

### 2.2 RRF 分数

RRF 只看排名，不看原始相似度：

```
score(d) = sum over routes 1 / (k + rank_route(d))
```

- `k` 默认 60，常用范围 10–100。
- 两路、`k=60` 时，单路第 1 名贡献 1/61≈0.0164；两路都第 1 名约 0.0328。
- 最终结果的 `distance` 是 RRF 融合分，不是余弦，也不是 BM25。
- 两路原始分数量纲不同，正好不需要归一化；这是选 RRF 的主要原因。

本机实测：dense 和 BM25 各 50 条、`k=60`，融合结果为 0.03252247、0.01587302 等。这个数量级不能和 0.55 比较。

来源：[RRF Ranker](https://milvus.io/docs/rrf-ranker.md)。

### 2.3 过滤表达式

过滤在每一路 ANN 搜索之前执行。每个 `AnnSearchRequest` 有自己的 `expr`；要让两路看到同一批候选，必须两路都传相同过滤条件。只给一路过滤时，另一路仍会把全库候选带进 RRF。

```python
expr = "category == {category}"
params = {"category": "退货退款"}
```

要点：

- 字符串值用双引号；相等用 `==`，不是 `=`。
- `expr` 和 `filter` 是别名，不要同时传。
- 过滤字段必须是 Milvus 集合里的标量字段。当前新集合只有 `category` 可用于召回前过滤；`content_type`、`is_key_clause` 还在 MySQL，不能在 Milvus 表达式里直接用。
- 用 `expr_params` 传中文值，避免把中文直接拼进表达式。官方说明 CJK 字符较多的表达式会增加解析开销；模板能减少这部分开销。[Filter Templating v2.6](https://blog.milvus.io/docs/v2.6.x/filtering-templating.md)
- 本机实测 `expr='category == {category}'` 加 `expr_params` 在 hybrid search 中正常生效；空字符串 `expr=""` 也能表示不过滤。
- pymilvus 2.6.12 及更早版本里，`AnnSearchRequest(filter=...)` 这个别名有 bug；2.6.13 已修复，项目用的 2.6.17 不受影响。若降级，统一用 `expr=`。[pymilvus issue #3407](https://github.com/milvus-io/pymilvus/issues/3407)

本机实测过滤结果：不加过滤时返回 4 条；两路都加 `category == "退货退款"` 后只返回 2 条，RRF 分数不变。说明过滤确实发生在融合之前。

### 2.4 过滤字段的取舍

原生 BM25 需要 `text` 存在 Milvus，召回前过滤需要 `category` 存在 Milvus。这两项都会让 Milvus 保存 MySQL 的副本。ADR 0003 已经接受这个代价：MySQL 仍是权威源，Milvus 只保存可重建的检索副本。

如果坚持 ADR 0001 的“Milvus 只存 id 和向量”，只能：

- 把 BM25 换成应用侧自己算的稀疏向量，但这不再是 Milvus 原生 BM25。
- 或者先检索再回 MySQL 过滤，但这会改变 top-k 的含义，过滤后可能不足 K 条。

当前需求要“品类过滤在召回前执行”，所以把 `category` 放进新集合是必要代价，不是多余字段。

## 3. 已有 collection 的升级

### 3.1 当前集合

旧集合 `knowledge` 只有 `id` 和 `vector`，dense 维度 1024，metric COSINE。它没有 `text`、`category`、`sparse`，也没有 BM25 Function。

### 3.2 不能原地升级

本机 2.6.25 实测流程：

1. 建一个只有 `id`、`vector`、`text` 的集合。
2. `add_collection_field` 加 nullable `SPARSE_FLOAT_VECTOR`，成功。
3. `add_collection_function` 加 BM25，失败：`currently does not support adding BM25 function`。

所以“先加字段再补 Function”这条路在 2.6 走不通。官方 2.6 检索规则也要求 BM25 Function 在建集合时定义。

### 3.3 推荐做法：新集合 + 从 MySQL 重建

当前 ADR 0003 的方案可行：

- 新集合名：`knowledge_hybrid_v1`。
- 保留旧 `knowledge`，不自动删除，作为回滚。
- 新集合建好后，`build_knowledge` 发现集合是新建的，会把所有 `done` 知识块退回 `pending`，再按 MySQL 全量重新嵌入。
- 文本和 category 随向量一起 upsert；写入的文本先 `casefold`；BM25 稀疏向量由 Milvus 自动生成，不额外调用嵌入服务。
- 旧集合只读保留；新集合验收通过后再改配置长期使用。

需要的操作顺序：

```bash
# 1. 确认新集合名没有被旧数据占用
# 2. 建库；首次会创建新集合并全量重建
uv run python -m app.knowledge.build
# 3. 核对 Milvus 行数与 MySQL done 数一致
# 4. 启动应用，检查 hybrid 和 hybrid_rerank 两条路径
```

### 3.4 迁移时的一个真实风险

`ensure_collection()` 只看集合是否存在，不检查集合是否为空。正常流程是“新建集合 → 立即 reset done → 全量重建”。如果进程在“集合已建好、reset 还没执行”之间中断，下一次运行会认为集合已存在，不再 reset；此时 MySQL 里的 `done` 行不会写入这个空集合，结果就是新集合缺数据。

首次建 `knowledge_hybrid_v1` 时，先确认它是空的，或者在中断后显式把 `done` 退回 `pending`，再重建。验收时用 Milvus `count(*)` 和 MySQL `done` 数对比，不要只看命令退出码。

### 3.5 alias 的用法

Milvus 支持 collection alias：一个 alias 只能指向一个集合，一个集合可以有多个 alias；请求先按集合名找，找不到再按 alias 找。[Manage Aliases](https://milvus.io/docs/manage-aliases.md)  [create_alias API](https://milvus.io/api-reference/pymilvus/v2.6.x/MilvusClient/Collections/create_alias.md)

本项目当前用新集合名 `knowledge_hybrid_v1`，不需要 alias。若以后要做零停机切换，可以：

1. 建 `knowledge_hybrid_v2` 并重建。
2. 验收后把应用使用的 alias 从 v1 改到 v2。
3. 旧物理集合保留一段时间再清理。

alias 不能和已有集合同名；旧集合还叫 `knowledge` 时，不能直接创建名为 `knowledge` 的 alias。

## 4. BAAI/bge-reranker-v2-m3

### 4.1 模型事实

- 模型：`BAAI/bge-reranker-v2-m3`。
- 结构：XLM-RoBERTa 序列分类，单输出 logit。
- 参数：568M；权重约 2.27 GB。
- 语言：多语言，包括中文和英文。
- 最大位置：`max_position_embeddings=8194`，tokenizer 的 `model_max_length=8192`。
- 许可证：Apache-2.0。

来源：[Hugging Face 模型卡](https://huggingface.co/BAAI/bge-reranker-v2-m3)  [config.json](https://huggingface.co/BAAI/bge-reranker-v2-m3/raw/main/config.json)  [BGE-Reranker-v2](https://bge-model.com/bge/bge_reranker_v2.html)

### 4.2 本地推理的两种 API

**方案 A：FlagEmbedding（官方推荐，依赖较多）**

```python
from FlagEmbedding import FlagReranker

reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
scores = reranker.compute_score(
    [(query, doc) for doc in documents],
    normalize=True,
    max_length=512,
    batch_size=8,
)
```

FlagEmbedding 1.4.2 的 `setup.py` 声明依赖：`torch>=1.6.0`、`transformers>=4.44.2,<6.0.0`、`datasets>=2.19.0`、`accelerate>=0.20.1`、`sentence_transformers`、`peft`、`ir-datasets`、`sentencepiece`、`protobuf`。这些是运行库依赖，不只是微调依赖。[setup.py](https://github.com/FlagOpen/FlagEmbedding/blob/master/setup.py)

**方案 B：Transformers 直接推理（依赖更少）**

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "BAAI/bge-reranker-v2-m3"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()
device = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(device)

pairs = [(query, doc) for doc in documents]
inputs = tokenizer(
    pairs,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt",
).to(device)
with torch.no_grad():
    logits = model(**inputs).logits.view(-1).float()
```

这条路径至少需要 `torch`、`transformers`、`sentencepiece`。用 `device_map="auto"` 时再加 `accelerate`；手动 `.to(device)` 可以不加。

本机项目环境当前没有 `torch`、`transformers`、`FlagEmbedding`、`sentence_transformers`、`sentencepiece` 或 `accelerate`。要本地跑，必须新增依赖并下载模型；本次调研没有安装。

### 4.3 默认长度和批大小

`FlagReranker` 的默认值来自源码：

- `max_length=512`，这是默认的输入 token 上限，不是模型只能处理 512。
- `query_max_length` 默认是 `max_length * 3 // 4`，即 384。
- `batch_size=128`。
- `normalize=False`，默认返回原始 logit。
- CPU 上会自动关闭 `use_fp16`；Mac 有 MPS 时会自动选 MPS。

来源：[FlagEmbedding reranker base.py](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/inference/reranker/encoder_only/base.py)  [AbsReranker.py](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/abc/inference/AbsReranker.py)

当前知识块很短，默认 512 足够。若要处理长文档，可以调大 `max_length`，但注意力和内存开销会上升；模型上限是 8192 token。本地 24 GB 内存的 Mac 建议把 `batch_size` 降到 8–16，不要直接用 128。

### 4.4 分数含义

模型输出的是 query–passage 对的原始相关性 logit。分数越高越相关，可以为负数，没有固定上限。

模型卡示例：

- 不相关：`-5.65234375`，sigmoid 后 `0.003497...`
- 相关：`5.26171875`，sigmoid 后 `0.994840...`

`normalize=True` 只做 sigmoid，把分数压到 0–1，保持排序不变。它不会把分数变成“校准过的概率”。0.3 这个阈值不是官方值，要用带人工标注的评估集校准。

来源：[Hugging Face 模型卡](https://huggingface.co/BAAI/bge-reranker-v2-m3)  [BGE-Reranker-v2](https://bge-model.com/bge/bge_reranker_v2.html)

### 4.5 与当前远端 /rerank 的差异

当前代码调用 SiliconFlow 的 `POST /v1/rerank`，模型名相同，响应字段是 `results[].relevance_score`。官方文档示例值为 0.85，并说明结果按 relevance 排序，但没有把它定义为校准概率。[SiliconFlow Create Rerank](https://docs.siliconflow.cn/docs/api/rerank-post)

因此：

- 远端返回 0–1 时，当前代码的 0–1 校验和 `rerank_min_score=0.3` 能工作。
- 本地 `FlagReranker` 默认返回 raw logit；不加 `normalize=True`，当前代码会因分数为负或大于 1 抛错。
- 本地 raw logit 的 0.3 不等于 sigmoid 后的 0.3。raw 0.3 约等于 sigmoid 0.574，判断会明显更宽松。
- 远端和本地的分数不能混用同一个阈值；换实现时要重新校准。

### 4.6 本地推理的取舍

| 方案 | 本地依赖 | 权重/网络 | 分数 | 适用 |
| --- | --- | --- | --- | --- |
| SiliconFlow `/rerank` | 无 | 远端 | `relevance_score`，示例 0–1 | 本章采用 |
| FlagEmbedding | torch、transformers、datasets、accelerate、sentence_transformers、peft、ir-datasets、sentencepiece、protobuf | 约 2.27 GB，首次下载 | raw logit，可 `normalize=True` | 完全本地、可离线 |
| Transformers | torch、transformers、sentencepiece | 约 2.27 GB，首次下载 | raw logit，自己 sigmoid | 想减少依赖 |

本章已采用远端接口，本地方案只作为后续备选；它不改变当前交付。若以后要求不依赖外部服务或按调用量计费，选 Transformers 直连更轻；FlagEmbedding 的依赖面更大，但 API 更贴近官方示例。

## 5. 四种策略的分数口径

| 策略 | 返回的 `score` | 范围/量级 | 能不能用阈值 |
| --- | --- | --- | --- |
| `dense` | COSINE 相似度 | [-1, 1] | 可以，但 0.55 只对当前嵌入模型有效，换模型要重标 |
| `bm25` | BM25 分数 | 0 到无上限 | 不能套 0.55；按排名取 top-k，或用标注集校准 |
| `hybrid` | RRF 融合分 | 约 0.016–0.033（两路、k=60） | 不能套 0.55；只表示排名 |
| `hybrid_rerank` | 重排分 | 远端 0–1；本地 raw logit | 0.3 只对归一化后的分数有意义 |

评估报告要把这四种分数分开写。把 RRF 分或 BM25 分和余弦分放在同一张阈值表里，会得出错误结论。

## 6. 对当前实现的直接结论

1. 新建 `knowledge_hybrid_v1` 的方向正确。不要尝试给旧 `knowledge` 原地加 BM25 Function。
2. 保留 `analyzer_params={"type": "chinese"}`；写入新集合的 `text` 和查询文本在进入 Milvus 前统一 `str.casefold()`。MySQL 原文、引用和页面展示保持原样，不新增第二份 MySQL 原文。
3. 过滤表达式建议从内联 JSON 改成 `expr="category == {category}"` + `expr_params`，两路都传；这能避开 CJK 转义和解析开销。
4. 混合模式的 `eligible` 不要用固定分数阈值；RRF 分只用于排序。重排模式才用 `rerank_min_score`，而且要先确认分数已经归一化。
5. 首次建新集合后，核对 Milvus 行数和 MySQL `done` 数；注意“集合已存在但为空”不会自动触发全量 reset。
6. 本地重排未安装依赖，当前不能跑。若切换本地，必须加 `normalize=True` 或放宽 0–1 校验，并重新校准 0.3。

## 7. 来源

Milvus：

- [BM25 Function](https://milvus.io/docs/bm25-function.md)
- [Full Text Search v2.6](https://blog.milvus.io/docs/v2.6.x/full-text-search.md)
- [Chinese analyzer](https://milvus.io/docs/chinese-analyzer.md)
- [Cnalphanumonly filter](https://milvus.io/docs/cnalphanumonly-filter.md)
- [RRF Ranker](https://milvus.io/docs/rrf-ranker.md)
- [hybrid_search API v2.6](https://milvus.io/api-reference/pymilvus/v2.6.x/MilvusClient/Vector/hybrid_search.md)
- [Search Patterns v2.6](https://blog.milvus.io/docs/v2.6.x/search_patterns.md)
- [Filter Templating v2.6](https://blog.milvus.io/docs/v2.6.x/filtering-templating.md)
- [Add Fields to an Existing Collection v2.6](https://milvus.io/docs/v2.6.x/add-fields-to-an-existing-collection.md)
- [Alter Collection Schema](https://milvus.io/docs/add-fields-to-an-existing-collection.md)
- [Manage Aliases](https://milvus.io/docs/manage-aliases.md)
- [VarChar Field](https://milvus.io/docs/string.md)
- [Milvus Limits](https://milvus.io/docs/limitations.md)
- [pymilvus issue #3407](https://github.com/milvus-io/pymilvus/issues/3407)

BGE reranker：

- [BAAI/bge-reranker-v2-m3 模型卡](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- [模型 config.json](https://huggingface.co/BAAI/bge-reranker-v2-m3/raw/main/config.json)
- [BGE-Reranker-v2 文档](https://bge-model.com/bge/bge_reranker_v2.html)
- [FlagEmbedding reranker 示例](https://github.com/FlagOpen/FlagEmbedding/blob/master/examples/inference/reranker/README.md)
- [FlagEmbedding setup.py](https://github.com/FlagOpen/FlagEmbedding/blob/master/setup.py)
- [FlagEmbedding reranker base.py](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/inference/reranker/encoder_only/base.py)
- [FlagEmbedding AbsReranker.py](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/abc/inference/AbsReranker.py)

远端重排：

- [SiliconFlow Create Rerank](https://docs.siliconflow.cn/docs/api/rerank-post)

本机实测环境：Milvus 2.6.25、pymilvus 2.6.17；临时集合用完已删除，未改动项目实现文件。
