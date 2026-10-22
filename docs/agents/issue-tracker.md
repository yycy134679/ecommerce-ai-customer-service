# 本地 Markdown 任务跟踪

## 文件位置

- 每个功能一个目录：`.scratch/<feature-slug>/`。
- 需求规范：`spec.md`。
- 实现计划及依赖图：`plan.md`。
- 任务卡：`issues/<NN>-<slug>.md`，从 `01` 开始按依赖顺序编号，每张任务卡一个文件。
- 现有规格目录为 `.scratch/ch01/`、`.scratch/ch01-web/`、`.scratch/ch02/`、`.scratch/ch03/` 和 `.scratch/kb-entry/`；后续章节按 `.scratch/<chapter>/` 新建。
- 需要过程留痕时，按章节追加至 `dev-notes/<chapter>.md`；现有记录为 `dev-notes/ch01.md`、`dev-notes/ch02.md`、`dev-notes/ch03.md` 和 `dev-notes/kb-entry.md`。

## 创建与读取

技能要求“发布”时，在本地创建文件，不调用远程 issue 跟踪器。读取任务时使用用户提供的路径，或按编号在对应功能目录中查找。

Spec、计划和任务卡各保留一份正文；计划通过相对链接引用 spec 和任务卡。

## 分类与依赖

- `Status:` 记录分类，取值见 [分类词汇表](triage-labels.md)。
- `Status:` 只表示分类，不表示完成；完成情况以 `## 执行记录` 和验收勾选为准。
- `Blocked by:` 列出阻塞任务的编号、标题及相对链接；无依赖写 `None (can start immediately)`。
- 分类为 `ready-for-agent` 表示任务描述已充分；只有阻塞项全部完成，任务才能开始。
- 执行记录使用 `## 执行记录`，注明未开始、进行中或已完成；验收通过后勾选相应标准。
- 评论追加在任务卡末尾的 `## Comments` 下。

## Wayfinding

`wayfinder` 的探索地图使用 `.scratch/<effort>/map.md`，子任务使用 `issues/NN-<slug>.md`。

- `Type:` 为 `research`、`prototype`、`grilling` 或 `task`。
- 开始工作前将 `Status:` 设为 `claimed`；完成后在 `## Answer` 下记录答案并设为 `resolved`。
- 所有阻塞任务均为 `resolved` 时解除阻塞；从未认领、未阻塞任务中按编号选择下一项。
- 解决任务后，在地图的 Decisions-so-far 中追加摘要和链接。
