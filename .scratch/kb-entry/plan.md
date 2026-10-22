# 知识库录入页实现计划

依据：[需求规范](spec.md)

全部功能完成后统一编译和测试。实现不新增数据库表，不修改 `query_faq` 对外契约。

## 依赖关系

```mermaid
flowchart LR
    T01["01 材料解析与存储"] --> T02["02 增量入库与后台向量化"]
    T01 --> T03["03 管理接口与检索自测"]
    T02 --> T03
    T03 --> T04["04 录入页与聊天导航"]
    T03 --> T05["05 自动化测试与文档"]
    T04 --> T05
```

## 任务卡

- [01：材料解析与文件存储](issues/01-material-store.md)
- [02：增量入库与后台向量化](issues/02-index-vectorize.md)
- [03：管理接口与检索自测](issues/03-api-search.md)
- [04：录入页与聊天导航](issues/04-frontend.md)
- [05：自动化测试与文档](issues/05-tests-docs.md)

## 关键实现决定

- 新增 `Settings.knowledge_dir`，默认 `knowledge`；应用暴露 `get_material_store_dep`，测试用 `tmp_path` 覆盖。
- 材料身份来自文件名，知识块状态通过内容指纹关联，不新增材料表或迁移。
- 新增服务只做单材料增量写入，不调用会删除其他文档知识块的全量同步。
- 后台补齐使用应用内单线程任务管理器，首次启动时检查 Milvus 集合并执行现有的 pending 回退规则。
- 检索核心增加带分数的内部结果；`query_faq` 继续过滤低分并返回原三字段。
- `/kb` 页面和 `app/web/kb.*` 使用零构建静态资源；路由和静态资源在根托管之前装配。

## 执行记录

2026-10-22，01–05 的开发、自动化测试和真实验收完成。最终 pytest `106 passed in 3.23s`；真实 MySQL/Milvus 均为 42 个知识块/向量，`qa_mined` 13 个保留。桌面/手机页面、材料保存、补齐、检索和聊天回归通过，证据见 [acceptance/results.json](acceptance/results.json)。
