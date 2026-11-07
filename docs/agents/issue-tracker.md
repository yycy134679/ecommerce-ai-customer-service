# Issue 跟踪器：GitHub

新需求和 spec 以 GitHub issue 的形式保存，使用 `gh` CLI 读写。实现计划和任务可以保存在本地文件或 GitHub issue 中。

目标仓库：[`yycy134679/ecommerce-ai-customer-service`](https://github.com/yycy134679/ecommerce-ai-customer-service/issues)。在本仓库目录外操作时，加上 `--repo yycy134679/ecommerce-ai-customer-service`。

## 历史资料

已有 `.scratch/` 目录及其中的 spec、计划、任务卡和探索地图保留原路径，不批量迁移。用户提供本地历史任务路径时，继续按该文件原有格式读取和更新。需要在 issue 中引用历史资料时，注明仓库相对路径。

开发与验收记录继续写入 `dev-notes/<chapter-or-feature-slug>.md`，相关 issue 链接到这份记录。

## 分类与完成

- 分类使用 [分类词汇表](triage-labels.md) 中的 GitHub 标签。
- `ready-for-agent` 表示描述充分；开始任务前还需确认所有阻塞项已完成。
- 标签表示分类，完成情况由验收结果和 issue 的打开／关闭状态表示。验收通过后，记录结果并关闭 issue。

## 产物位置

- spec：一个 issue，正文写完整 spec，带 `ready-for-agent` 标签。
- plan：可以保存为本地计划文件。使用 `to-tickets` 时，计划可以拆成子 issue，一张 ticket 一个 issue，阻塞关系用 GitHub 原生依赖。
- 实现和验收记录：写入 `dev-notes/<chapter-or-feature-slug>.md`，在相关 issue 中链接。
- 长期产品设计、ADR 和术语表仍在 `docs/`、`GLOSSARY.md`，不放进 issue。

## 约定

- **创建 issue**：`gh issue create --title "..." --body "..."`。多行正文用 heredoc。
- **读取 issue**：`gh issue view <number> --json number,title,body,labels,comments`。
- **列出 issue**：`gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'` 并配合适当的 `--label` 和 `--state` 过滤。
- **将 issue 设为父 issue 的子 issue**：`gh issue create --parent <parent> ...`，或之后运行 `gh issue edit <parent> --add-sub-issue <child>`（`gh` 2.94+）。旧版 `gh`：`gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>`（数据库 ID，如下文 **阻塞** 所述）。若不支持 sub-issues，则在子 issue 正文顶部写 `Part of #<parent>`。
- **评论 issue**：短评论可用 `gh issue comment <number> --body "..."`。正文有多行、反引号或引号时，先写到临时文件，再运行 `gh issue comment <number> --body-file <file>`；不要把带反引号的正文直接塞进双引号参数，shell 会先执行反引号里的内容。
- **编辑已有评论**：`gh issue view <number> --json comments` 返回的是 GraphQL id，不能直接用于 REST。先用 `gh api repos/<owner>/<repo>/issues/comments --jq '.[-1].id'` 取数字 id，再用 `gh api --method PATCH repos/<owner>/<repo>/issues/comments/<id> --input <json-file>` 更新。
- **应用 / 移除标签**：`gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **关闭**：`gh issue close <number> --comment "..."`。多行说明按评论规则先写文件，再运行 `gh issue close <number> --comment "$(cat <file>)"`。

从 `git remote -v` 推断仓库——在克隆内运行时 `gh` 会自动这么做。

## 把拉取请求作为分类入口

**把 PR 当作请求入口：否。** _（如果本仓库把外部 PR 视为功能请求，设为 `yes`；`/triage` 读取此标志。）_

设为 `yes` 时，PR 与 issue 走同样的标签和状态，使用对应的 `gh pr` 命令：

- **读取 PR**：`gh pr view <number> --comments`，diff 用 `gh pr diff <number>`。
- **列出供分类的外部 PR**：`gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`。
- **评论 / 打标签 / 关闭**：`gh pr comment`、`gh pr edit --add-label`/`--remove-label`、`gh pr close`。

GitHub 的 issue 和 PR 共用一个编号空间，所以裸的 `#42` 可能是其中任何一种——用 `gh pr view 42` 解析，失败则回退到 `gh issue view 42`。

## 当技能说"发布到 issue 跟踪器"

创建一个 GitHub issue。

## 当技能说"获取相关 ticket"

按上文 **读取 issue** 的说明读取。

## Wayfinding 操作

由 `/wayfinder` 使用。**地图**是一个单独的 issue，**子** issue 是 ticket。

- **地图**：一个标记为 `wayfinder:map` 的 issue，承载 Notes / Decisions-so-far / Fog 正文。`gh issue create --label wayfinder:map`。
- **子 ticket**：作为 GitHub 子 issue 链接到地图的 issue（参见 **将 issue 设为父 issue 的子 issue**）。在未启用 sub-issues 时，把子项加进地图正文的任务列表，并在子项正文顶部放 `Part of #<map>`。标签：`wayfinder:<type>`（`research`/`prototype`/`grilling`/`task`）。一旦被认领，ticket 就分配给驱动的开发者。
- **阻塞**：GitHub 的**原生 issue 依赖**——规范、UI 可见的表示。用 `gh api --method POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>` 添加边，其中 `<blocker-db-id>` 是阻塞者的数字**数据库 id**（`gh api repos/<owner>/<repo>/issues/<n> --jq .id`，*不是* `#number` 或 `node_id`）。GitHub 报告 `issue_dependencies_summary.blocked_by`（只含未关闭的阻塞者——即实时闸门）。在依赖不可用之处，回退到子项正文顶部的 `Blocked by: #<n>, #<n>` 行。当每个阻塞者都被关闭时，ticket 即解除阻塞。
- **前沿查询**：列出地图未关闭的子项（`gh issue list --state open`，限定在地图的子 issue / 任务列表），丢弃任何有未关闭阻塞者（`issue_dependencies_summary.blocked_by > 0`，或 `Blocked by` 行中有未关闭 issue）或有指派人的；按地图顺序取第一个。
- **认领**：`gh issue edit <n> --add-assignee @me` — 会话的第一次写入。
- **解决**：`gh issue comment <n> --body "<answer>"`，然后 `gh issue close <n>`，然后把上下文指针（gist + 链接）追加到地图的 Decisions-so-far。
