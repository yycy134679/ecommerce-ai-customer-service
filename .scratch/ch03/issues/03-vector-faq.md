# 03：query_faq 改向量检索

**What to build:** 顾客问“邮费是多少”，query_faq 用语义检索找到运费规定；工具的名称、入参和出参与第二章完全一致。

**Blocked by:** [01](01-knowledge-storage.md)

**Status:** ready-for-agent

- [x] 检索：关键词向量化、Milvus Top-K、阈值过滤、按 id 回 MySQL 读原文并保持顺序
- [x] question 取 questions 第一行；MySQL 中不存在的 id 跳过
- [x] 工具执行器通过新的依赖接缝拿到知识库，参数 Schema 不暴露注入字段
- [x] 嵌入服务或 Milvus 连接失败按“系统暂时不可用”处理，沿用只读工具的重试规则
- [x] 原 FAQ 测试改为向量检索与知识文档验证：`tests/test_tools.py` 的 `test_faq_tool_uses_vector_search_and_supports_miss`、`test_seed_is_idempotent_and_knowledge_docs_avoid_postage_synonym`、`test_faq_round_hit_and_miss`；辅助函数改为 `tests/helpers.py` 的 `index_chunks`、`knowledge_rows`
- [x] 测试：返回结构不变、低分过滤、空结果、上游失败、聊天一轮中工具结果回灌

## 执行记录

2026-10-21 已完成并验收。真实嵌入服务和 Milvus 已通过口语召回、无关问题过滤及浏览器会话验证，结果见 [05 验收记录](05-acceptance.md)。
