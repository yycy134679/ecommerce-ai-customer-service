# 05：自动化测试与文档

**What to build:** 用临时目录验证全部契约，并同步工程文档和真实验收证据。

**Blocked by:** [03：管理接口与检索自测](03-api-search.md)、[04：录入页与聊天导航](04-frontend.md)

**Status:** ready-for-agent

- [x] 解析、BOM、大小、路径、预览无副作用测试
- [x] 保存、重复保存、入库失败重试、增量不误删测试
- [x] 单任务、重复启动、失败恢复、集合重建测试
- [x] 检索排名、阈值、未入库排除和 `query_faq` 契约测试
- [x] 页面与静态资源优先级测试；统一编译与 `pytest`
- [x] README、AGENTS、术语表和开发记录同步
- [x] 最终 pytest `106 passed in 3.23s`
- [x] 桌面/手机截图、tab 键盘和预览竞态检查通过
- [x] 三份演示材料预览、保存、补齐与聊天回归通过
- [x] build 幂等、重复上传、`qa_mined` 和现场材料保留通过

## 真实验收证据

- [preview-no-side-effects.json](../acceptance/preview-no-side-effects.json)
- [saved-pending.json](../acceptance/saved-pending.json)
- [results.json](../acceptance/results.json)
- [duplicate-save.json](../acceptance/duplicate-save.json)
- [chat-regression.json](../acceptance/chat-regression.json)
- [chat-new-knowledge.json](../acceptance/chat-new-knowledge.json)
- [saved-pending.png](../acceptance/saved-pending.png)
- [search-desktop.png](../acceptance/search-desktop.png)
- [search-mobile.png](../acceptance/search-mobile.png)
- [chat-new-knowledge.png](../acceptance/chat-new-knowledge.png)

## 执行记录

2026-10-22 完成开发自测和最终真实验收：`compileall`、`node --check`、最终 `pytest` 通过，真实 MySQL/Milvus、页面、检索和聊天回归通过。
