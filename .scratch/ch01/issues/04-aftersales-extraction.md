# 04：售后信息提取

**What to build:** 售后运营把一段顾客原话 POST 给提取接口，拿回 `order_id`、`request_type`、`expected_solution` 三个字段的 JSON；描述里没有的信息为 null。

**Blocked by:** [01：单轮流式对话](01-streaming-chat.md)

**Status:** ready-for-agent

- [x] 用 Pydantic 定义售后诉求模型，`request_type` 为 spec 中的固定枚举
- [x] 独立的提取提示词模板，强调"没提到就填 null，不要推测"
- [x] 用 `with_structured_output(售后诉求模型, method=STRUCTURED_OUTPUT_METHOD)` 实现，方式默认 `function_calling`，可在 `.env` 改为 `json_schema` 或 `json_mode`
- [x] `POST /aftersales/extract` 返回契约中的 JSON；模型输出无法解析或校验失败返回 502，上游失败返回 502 或 504
- [x] 测试用支持工具调用的假模型，验证正常提取、缺失字段为 null、非法枚举返回 502

## 执行记录

- 2026-10-19：已完成；自动化测试通过，本地 OpenAI 兼容假上游端到端验证通过。
