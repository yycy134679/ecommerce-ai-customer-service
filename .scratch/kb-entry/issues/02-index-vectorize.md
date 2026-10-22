# 02：增量入库与后台向量化

**What to build:** 单份材料增量写入 MySQL，补齐任务单实例运行且可恢复。

**Blocked by:** [01：材料解析与文件存储](01-material-store.md)

**Status:** ready-for-agent

- [x] 内容指纹复用已有知识块，不重置 done、不改写已有指针
- [x] 只给本材料新增知识块建立前后指针
- [x] 增量入库不删除其他文档或 `qa_mined` 知识块
- [x] 数据库失败保留已保存文件，材料可重试
- [x] 全库 pending 后台任务：单任务、重复启动复用、进度、失败保留
- [x] 集合新建时回退 done，并从 pending 恢复
- [x] 任务中拒绝材料保存和重试

## 执行记录

2026-10-22 完成增量仓储和 `VectorizationTasks`。真实验收：补齐 total4、processed4、remaining0、error null，MySQL42/Milvus42 全部 done，`qa_mined` 13 保留；build 新增 0、跳过 29、删除 0、向量化 0。证据：[results.json](../acceptance/results.json)。
