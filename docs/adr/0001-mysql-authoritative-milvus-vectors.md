# 知识块以 MySQL 为权威源，Milvus 只存向量

> 第四章起，Milvus 集合新增检索文本与品类副本以支持原生 BM25，见 [ADR 0003](0003-milvus-hybrid-search.md)。MySQL 作为原文权威源的结论不变。

知识块的原文和元数据只存在 MySQL 的 `knowledge_chunks` 表，Milvus 集合 `knowledge` 只存与 MySQL 主键相同的 id 和向量。检索时先在 Milvus 取 id 和相似度，再按 id 回 MySQL 读原文。原文只有一份，可以直接用 SQL 审核、修改和溯源；Milvus 数据丢了，把状态回退为“待向量化”就能从 MySQL 全量重建。代价是每次检索多一次按主键查 MySQL，双写一致靠“待向量化 / 已向量化”状态和内容指纹保证。原 `faq` 表随之退役，其中的常见问题改写为知识文档，和其他知识走同一条建库流程。

## Considered Options

- 用 langchain-milvus 把原文、元数据和向量一起存进 Milvus：写入代码最少，但原文出现两份，审核修改要改两处，Milvus 会变成事实上的权威源。

## Consequences

- 删除知识块时先删 MySQL 再删 Milvus。中途失败只会在 Milvus 留下孤儿向量；检索按 id 回 MySQL 查不到原文，会直接跳过它。
- 建库发现 Milvus 集合是新建的（例如数据卷被清空），先把全部“已向量化”的知识块回退为“待向量化”，再统一补齐。
