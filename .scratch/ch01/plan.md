# 第一章实现计划：纯对话客服

依据：[第一章需求规范](spec.md)

**当前状态：** 01–05 已完成；19 个自动化测试通过，真实模型的三条验收通过。验收后追加了[聊天演示页](../ch01-web/spec.md)。结果见 [05：验收与演示](issues/05-acceptance.md) 和 [dev-notes/ch01.md](../../dev-notes/ch01.md)。

按 tracer bullet 拆成 5 张 ticket：第 01 张先把"配置 → 模型 → 提示词 → SSE → 测试"整条链路打通，后面每张在这条链路上加一项能力，每张做完都能用 curl 或测试看到效果。

按项目约定，全部 ticket 实现完后统一跑测试和验收；各 ticket 的验收标准在那时逐条核对。涉及 FastAPI、LangChain 的写法，动手前先用 Context7 查当前文档。

## 依赖关系

```mermaid
flowchart LR
    T01["01 单轮流式对话"] --> T02["02 多轮会话"]
    T02 --> T03["03 token 预算裁剪"]
    T01 --> T04["04 售后信息提取"]
    T03 --> T05["05 验收与演示"]
    T04 --> T05
```

01 完成后，02 和 04 互不依赖，可以并行。


## 任务卡

- [01：单轮流式对话](issues/01-streaming-chat.md)
- [02：多轮会话](issues/02-multi-turn.md)
- [03：token 预算裁剪](issues/03-token-budget.md)
- [04：售后信息提取](issues/04-aftersales-extraction.md)
- [05：验收与演示](issues/05-acceptance.md)
