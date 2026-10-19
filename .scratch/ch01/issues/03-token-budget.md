# 03：token 预算裁剪

**What to build:** 长对话不会撑爆模型上下文：每次调用模型前，历史按 `HISTORY_MAX_TOKENS` 裁剪，优先保留最近的消息，System Prompt 和本轮问题始终在。

**Blocked by:** [02：多轮会话](02-multi-turn.md)

**Status:** ready-for-agent

- [x] 用 `trim_messages`（`strategy="last"`、`count_tokens_approximately`、`start_on="human"`）裁剪历史，本轮用户消息不参与裁剪
- [x] `HISTORY_MAX_TOKENS` 可在 `.env` 配置并有默认值
- [x] 会话存储里的完整历史不因裁剪而丢失
- [x] 测试构造超长历史，验证：模型收到的历史 token 数不超过预算；System Prompt 和本轮消息都在；裁剪后第一条非系统消息是用户消息；最近一轮被保留

## 执行记录

- 2026-10-19：已完成；自动化测试通过，本地 OpenAI 兼容假上游端到端验证通过。
