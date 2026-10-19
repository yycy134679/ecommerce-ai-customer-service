# 06：真实环境验收与文档

**What to build:** 新接手的人按 README 从零跑起服务：起 MySQL、建表、写演示数据、填 .env、打开聊天页。三条验收在浏览器里全部走通，过程和结果留痕。

**Blocked by:** 03、04、05

**Status:** ready-for-agent

- [x] README 给出完整运行四步：docker compose 起库、Alembic 升级、写演示数据、启动服务；并说明模型必须支持工具调用
- [x] .env.example 包含 DATABASE_URL、TOOL_TIMEOUT_SECONDS、TOOL_MAX_RETRIES 及说明，不含密钥
- [x] 浏览器问“订单 1001 的物流到哪了”：出现“查物流 · 1001”徽章，回答内容与工具返回一致
- [x] 浏览器问“退货政策是什么”：出现查常见问题徽章，回答依据 FAQ 条目
- [x] 浏览器问“邮费是多少”：记录模型实际关键词和查询结果，确认漏召回现象，写下下一章引入检索的依据
- [x] 在 MySQL 中核对 conversations、messages、tickets，确认本轮记录完整、工具调用与结果对应
- [x] 重启服务后，用同一会话 ID 能接上上文
- [x] 全部自动化测试通过，且不依赖 Docker、网络或真实模型
- [x] dev-notes/ch02.md 记录验收命令、观察到的工具关键词、漏召回结果和遗留问题
- [x] 对照 spec 的 50 条用户故事与范围外清单，确认没有遗漏或越界

## 执行记录

已完成。自动化测试 46 passed；三条浏览器验收完成；README、AGENTS.md 和 dev-notes/ch02.md 已同步。完整证据见 [dev-notes/ch02.md](../../../dev-notes/ch02.md)。
