# Milvus 保存可重建的全文检索副本

> 本文记录第四章的检索与生成方案。第五章调整了聊天生成和证据闸，见 [ADR 0004](0004-workflow-react-agent.md)；MySQL 原文权威源和 Milvus 检索副本的分工不变。

第四章按用户指定的原生 BM25 方案，调整 ADR 0001 的“Milvus 只存向量”约束。MySQL 仍是原文和元数据的权威源；Milvus 新集合保存 id、向量、检索文本、category，文本用于 BM25，category 用于召回前过滤。答案与引用仍从 MySQL 读取。

默认使用 knowledge_hybrid_v1 新集合，保留旧 knowledge 集合。新集合首次建立时从 MySQL 重建，沿用 pending/done 补齐流程；不自动删除旧集合。更改检索文本或过滤字段后须重新向量化，保证两路看到相同数据。

重排使用现有服务商兼容的 /rerank 接口，模型为 BAAI/bge-reranker-v2-m3。RRF 分数只作排序，不用余弦阈值判定置信度；在线混合模式使用重排分数下限及生成模型的证据充分性判断。
