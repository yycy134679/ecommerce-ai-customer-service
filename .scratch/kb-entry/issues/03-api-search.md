# 03：管理接口与检索自测

**What to build:** 提供 `/api/kb` 接口组和带分数的检索结果。

**Blocked by:** [01：材料解析与文件存储](01-material-store.md)、[02：增量入库与后台向量化](02-index-vectorize.md)

**Status:** ready-for-agent

- [x] 材料清单、详情、预览、保存、重试接口
- [x] 状态、启动补齐、补齐进度接口
- [x] 检索自测接口返回排名、分数、阈值判断、原文和路径
- [x] 自测与 `query_faq` 共用检索核心；低分不进入客服结果
- [x] 错误返回中文且不暴露密钥或上游堆栈

## 执行记录

2026-10-22 完成 `/api/kb` 接口组和带分数检索，`query_faq` 三字段契约保持不变。真实验收：补齐前新问题仅低分；补齐后青禾取件点问法 top1 0.784418 可用，低分 0.535316/0.51935 不可用；刻字问法 top1 0.646437；天气问法全低分；聊天 `query_faq(keyword=取件点)` 返回 5 天规则。证据：[results.json](../acceptance/results.json)、[chat-new-knowledge.json](../acceptance/chat-new-knowledge.json)。
