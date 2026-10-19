# 第二章实现计划：聊天里调用业务工具

依据：[第二章需求规范](spec.md)

按 tracer bullet 拆成 6 张 ticket。01 先把数据库和分层骨架打通，现有聊天在没有工具的情况下改从 MySQL 读写历史；02 把"模型选工具 → 执行 → 回灌 → 流式回答 → 页面徽章"整条链路一次打通；03、04 在 02 的链路上分别加健壮性和 FAQ 查询；05 加工单；06 在真实 MySQL 和真实模型上完成三条验收并留下记录。

**当前状态：** 01–06 已实现。41 个自动化测试通过；Docker MySQL + 真实模型的查物流、查 FAQ、邮费漏召回、转人工验收通过。结果见 [dev-notes/ch02.md](../../dev-notes/ch02.md)。

按项目约定，全部 ticket 实现完后统一运行测试和真实验收；各 ticket 的验收标准在那时逐条核对。涉及 SQLAlchemy、Alembic 和 LangChain 工具调用的写法，动手前先查当前版本文档。

## 依赖关系

~~~mermaid
flowchart LR
    T01["01 分层骨架与持久化"] --> T02["02 三个查询工具的完整链路"]
    T02 --> T03["03 工具出错处理"]
    T02 --> T04["04 查常见问题"]
    T03 --> T05["05 建人工工单"]
    T03 --> T06["06 真实环境验收与文档"]
    T04 --> T06
    T05 --> T06
~~~

03 和 04 互不依赖，可以并行；05 需要 03 的重试规则，因此排在 03 之后。

## 任务卡

- [01：分层骨架与持久化](issues/01-layered-persistence.md)
- [02：三个查询工具的完整链路](issues/02-query-tools-pipeline.md)
- [03：工具出错处理](issues/03-tool-resilience.md)
- [04：查常见问题](issues/04-faq.md)
- [05：建人工工单](issues/05-ticket.md)
- [06：真实环境验收与文档](issues/06-acceptance.md)

