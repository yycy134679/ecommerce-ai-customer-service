# 01：材料解析与文件存储

**What to build:** 读取和校验知识文档，提供无副作用预览，并以服务端文件名安全保存新增材料。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [x] 新增 `knowledge_dir` 配置和材料存储依赖接缝
- [x] 重构文档解析，支持从字符串解析并保留原文件解析行为
- [x] 支持 Markdown front matter、TXT/无 front matter 包装、BOM 与换行归一化
- [x] 限制 UTF-8、1 MiB、标题、内容类型和空正文
- [x] 服务端生成文件名，校验直属路径，不覆盖已有文件
- [x] 材料清单、原文、切块和异常状态；预览不写文件不写数据库
- [x] 相同内容复用已有材料

## 执行记录

2026-10-22 完成材料存储、解析重构和接口测试。真实验收通过 Markdown/TXT/手工预览与保存、重复保存复用，预览不改变已有文档和数据库。证据：[preview-no-side-effects.json](../acceptance/preview-no-side-effects.json)、[saved-pending.json](../acceptance/saved-pending.json)、[duplicate-save.json](../acceptance/duplicate-save.json)。
