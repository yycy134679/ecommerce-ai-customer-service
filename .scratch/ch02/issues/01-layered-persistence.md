# 01：分层骨架与持久化

**What to build:** 开发者启动全新的本机环境，用一条命令起 MySQL、升级表结构、写入演示数据，再打开聊天页正常对话。聊天记录改存数据库：服务重启后，用同一个会话 ID 继续发消息，客服仍记得上文；中途失败的这一轮不会留下半截记录。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [x] 代码分为 api、services、repositories、db 四层；数据库访问和仓储逻辑不再混在路由里
- [x] 配置新增必填项 DATABASE_URL，缺少时启动即报错并指出缺哪项；`.env.example` 给出与 compose 一致的示例值
- [x] docker compose 一条命令启动 MySQL 8.4，带数据卷、utf8mb4 和健康检查；账号密码与示例 DATABASE_URL 对应
- [x] Alembic 从空库升级后建出 conversations 和 messages 两张表，字段与 spec 一致，messages 的会话外键带索引
- [x] 演示数据命令可重复执行而不产生重复数据；写入一个示例会话和一轮完整消息
- [x] 每轮开始读取会话历史，先在 conversations 中创建会话壳（user_id=guest，status=进行中），推送 session 事件
- [x] 历史从 messages 表还原为 LangChain 消息，按 HISTORY_MAX_TOKENS 裁剪后交给模型；模型收到的消息与第一章多轮行为一致
- [x] 一轮成功后，在同一个事务里写入 user 和 assistant 两条消息；模型或数据库出错时推送 error，本轮不写入
- [x] 同一个数据库上新建应用实例（模拟重启）后，同一会话 ID 能接上之前的上下文
- [x] `POST /chat/stream` 请求格式、事件顺序、空消息 422、`GET /health`、`POST /aftersales/extract` 保持第一章契约
- [x] 自动化测试改用内存 SQLite，不需要 Docker 和网络；现有测试全部通过
- [x] 数据库会话依赖作为新的测试接缝，测试夹具能按需建表并注入

## 执行记录

已完成。四张表分三次迁移建出；同一 SQLite 文件上新建应用实例后会话可接续；失败轮不写消息。完整证据见 [dev-notes/ch02.md](../../../dev-notes/ch02.md)。
