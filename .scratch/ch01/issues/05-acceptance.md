# 05：验收与演示

**What to build:** 开发者照着 README 的三条 curl 命令，对 `.env` 里配置的真实模型完成三条验收：看到流式回复、第二轮续上第一轮、拿到售后结构化 JSON。

**Blocked by:** [03：token 预算裁剪](03-token-budget.md)、[04：售后信息提取](04-aftersales-extraction.md)

**Status:** ready-for-agent

- [x] README 写明安装、配置 `.env`、启动、跑测试的命令，以及三条验收 curl 命令和预期输出
- [x] README 写明四家上游的 `.env` 填法和各自适用的 `STRUCTURED_OUTPUT_METHOD`；说明服务不带认证，只在本机或可信内网运行
- [x] 全部自动化测试通过
- [x] 三条 curl 命令对真实上游跑通，输出记入 dev-notes

## 执行记录

- 2026-10-19：README、自动化测试和本地 OpenAI 兼容假上游演示已完成；真实上游 curl 已通过。
- 2026-10-19：真实模型验收通过：流式对话、多轮上下文、售后结构化 JSON 均返回 200，结果见 `dev-notes/ch01.md` 阶段 6。
