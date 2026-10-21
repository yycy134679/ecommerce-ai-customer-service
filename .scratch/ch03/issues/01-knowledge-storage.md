# 01：知识库存储与双写

**What to build:** 知识块先写 MySQL、再写 Milvus，状态从 pending 变为 done；中途失败重跑能补齐，不产生重复向量。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [x] compose.yaml 增加 Milvus Standalone：`quay.io/coreos/etcd:v3.5.25`、`milvusdb/minio:RELEASE.2024-12-18T13-15-44Z`、`milvusdb/milvus:v2.6.25`，带健康检查和命名数据卷，端口只绑定 127.0.0.1
- [x] 新增依赖 `pymilvus==2.6.17`
- [x] Alembic 0004：按给定 DDL 建 knowledge_chunks（加 content_hash 唯一索引）和 qa_extraction_staging（加 category），删除 faq 表
- [x] 删除 Faq 模型、faq 仓储和演示数据中的 FAQ 部分；seed 输出去掉 faq 计数
- [x] 配置新增嵌入、Milvus、检索、挖掘相关项；EMBEDDING_API_KEY 必填
- [x] 嵌入用 `OpenAIEmbeddings`，设置 `check_embedding_ctx_length=False`
- [x] 向量库接口：确保集合存在（返回是否新建）、upsert、按 id 删除、按向量搜索；Milvus 实现懒连接
- [x] 向量化：按批取 pending、嵌入、upsert、回填 vector_id 并改为 done
- [x] 集合新建时把 done 全部回退为 pending
- [x] 测试：向量写入中途失败后重跑补齐；Milvus 写完未回填后重跑不重复；集合新建后全量回退

## 执行记录

2026-10-21 已完成并验收。Milvus 新建集合显式关闭动态字段，seed 只依赖数据库配置；真实 MySQL 迁移和 Milvus 双写通过，结果见 [05 验收记录](05-acceptance.md)。
