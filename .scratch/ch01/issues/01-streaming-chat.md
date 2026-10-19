# 01：单轮流式对话

**What to build:** 开发者填好 `.env` 启动服务，用 curl 向对话接口发一句话，能看到客服以 SSE 逐 token 回复；上游出错时流以 error 事件结束。这张 ticket 同时建立项目骨架和唯一的测试接缝（模型依赖），后面所有 ticket 都复用它。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [x] 用 uv 管理依赖，fastapi、langchain-core、langchain-openai、pydantic-settings、uvicorn 及测试依赖锁定精确版本
- [x] 配置从 `.env` 读取；缺 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` 任一项时启动即报错并指出缺哪项；仓库提供不含密钥的 `.env.example`
- [x] 模型由一个依赖函数用 `ChatOpenAI(base_url, api_key, model)` 构造，路由通过依赖注入获取
- [x] 对话提示词用 `ChatPromptTemplate` 组成：System Prompt（含 `{shop_name}`）+ 历史占位 + 本轮输入；System Prompt 写全 spec 中的角色设定和行为约束
- [x] `POST /chat/stream` 用 `EventSourceResponse` 返回，事件顺序为 `session` → 多个 `token` → `done`；本张打通事件顺序，会话续接由 02 完成
- [x] 上游抛错时发出 `error` 事件后结束，事件内容不含密钥和原始堆栈
- [x] 空消息返回 422；`GET /health` 返回 `{"status": "ok"}`
- [x] 测试用依赖覆盖注入假模型，验证事件顺序、token 拼接等于完整回复、出错时的 error 事件、422

## 执行记录

- 2026-10-19：已完成；自动化测试通过，本地 OpenAI 兼容假上游端到端验证通过。
