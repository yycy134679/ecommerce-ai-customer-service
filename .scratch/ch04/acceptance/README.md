# 第四章验收证据

- `bm25-model.json`：LY-JK2026 型号问题在纯 BM25 策略下排名第一、Recall@1 为 1。
- `source-dialog.png`：聊天页点击引用后显示回答、章节路径、知识块原文和原文页入口。
- `feedback-locked.png`：点击 👍 后按钮点亮、显示“已反馈”，两个按钮锁定。
- `refusal.png`：库外问题得到明确拒答。
- `low-confidence.json`：同一条库外问题的原话、会话、入口、原因和 UTC 时间已写入 MySQL。

校准前完整报告在 `../evaluation-full/`；校准后逐题记录在 `../evaluation-calibrated/`，全量评测按用户要求暂停。
