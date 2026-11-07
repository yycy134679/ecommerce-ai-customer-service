# 业务数据路径的 FAQ 引用

任务：[Issue #34](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/34)。

## 问题与修复

“运费怎么算”进入物流意图的业务数据路径。`query_faq` 已返回并编号来源，但该路径没有引用要求，也没有最终回答的漏引检查，模型省略编号时页面就没有来源按钮。

修复在业务数据路径补齐引用提示和编号校验，复用现有受控重写与兜底。来源合并、编号规则与校验条件见 [ADR 0004](../docs/adr/0004-workflow-react-agent.md#主力-react-agent)。

## 2026-10-27 离线验收

- `uv run pytest -q --tb=short`：610 项通过，使用假模型、临时 SQLite 和内存向量库。
- 运费回归覆盖正确引用、漏引、错误编号、重写成功和失败；检查来源事件先于正文、来源原文入口可访问，失败兜底不发布来源。
- `uv run python -m compileall -q app`、`git diff --check` 通过。
- `tests/browser/citation-popover.cjs` 通过，检查桌面、平板和手机的来源映射、键盘操作、原文入口、长原文滚动和关闭。测试补齐主题资源，等待浮层绘制完成后测量；手机开新会话前先展开导航。

## 使用

应用加载修改后的代码后，重新提问即可显示新回答的引用。旧回答保留原文，不追补引用。
