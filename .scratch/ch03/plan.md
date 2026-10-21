# 第三章实现计划：知识库与向量语义检索

依据：[第三章需求规范](spec.md)

按依赖拆成 5 张任务卡。01 打通存储：MySQL 表、Milvus、双写和向量化；02 在 01 上做文档切分和建库命令；03 把 query_faq 换成向量检索；04 做对话挖知识；05 在真实 Milvus、嵌入服务和真实模型上完成验收。按项目约定，全部实现后统一测试和验收。

## 依赖关系

~~~mermaid
flowchart LR
    T01["01 知识库存储与双写"] --> T02["02 文档切分与建库"]
    T01 --> T03["03 query_faq 改向量检索"]
    T01 --> T04["04 对话挖知识"]
    T02 --> T05["05 真实环境验收与文档"]
    T03 --> T05
    T04 --> T05
~~~

## 任务卡

- [01：知识库存储与双写](issues/01-knowledge-storage.md)
- [02：文档切分与建库](issues/02-document-build.md)
- [03：query_faq 改向量检索](issues/03-vector-faq.md)
- [04：对话挖知识](issues/04-history-mining.md)
- [05：真实环境验收与文档](issues/05-acceptance.md)

## 执行记录

2026-10-21，01–05 全部完成并通过验收，结果见 [05 验收记录](issues/05-acceptance.md)。
