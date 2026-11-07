# 对话页引用来源浮层

关联任务：[GitHub Issue #1](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/1)。

## 使用方式

点击回答中的 `[编号]`，可在引用附近查看来源编号、章节路径和知识块原文。点击“打开原文知识块”会在新标签页打开原文页面。

浮层优先出现在引用下方；空间不足时选择上方或空间较大的一侧。下方空间只算到消息区底部，浮层不会盖住输入框。宽度最多 400px，左右至少留 16px，高度最多 480px。长原文在浮层内滚动。

再次点击当前引用、点击外部、点击“关闭”或按 Esc 可收起。点击其他引用会切换来源。滚动对话、调整窗口或开始新对话时自动收起。键盘可打开引用、滚动原文和访问链接，按 Esc 或点击关闭后焦点回到引用按钮。

## 数据与接口

浮层使用当前回答携带的 `sources` 数据，不额外请求原文。不同回答里的同一编号分别对应各自的来源。业务数据路径的 FAQ 引用修复见 [验收记录](faq-citations.md)，来源编号与校验规则见 [ADR 0004](../docs/adr/0004-workflow-react-agent.md#主力-react-agent)。

## 验收记录

2026-10-24：相关 pytest 测试 30 项通过；Playwright 浏览器交互测试通过。浏览器使用本机 Chrome 和独立静态测试服务器，回复由固定 SSE 数据提供，不调用真实模型。

覆盖来源映射、重复引用、未知编号保持纯文本、单浮层切换、各关闭方式、键盘 Enter/空格/Esc、焦点返回、原文链接、新对话清理、满意度反馈、内部滚动与文字选择。视口包含 1280、768、390、320px，检查浮层边界、上下位置和长原文。浏览器未记录脚本错误。

截图：[桌面](../.scratch/citation-popover/acceptance/desktop.png)、[平板](../.scratch/citation-popover/acceptance/tablet.png)、[手机](../.scratch/citation-popover/acceptance/mobile.png)、[手机长原文](../.scratch/citation-popover/acceptance/mobile-long.png)、[320px 窄屏](../.scratch/citation-popover/acceptance/mobile-small.png)。

自动化检查命令：

```bash
uv run pytest -q tests/test_web.py tests/test_chat_stream.py tests/test_hybrid_quality.py
# 需要本机 Chrome，以及已有的 Playwright；不增加应用运行依赖。
NODE_PATH=<含 playwright 的 node_modules 绝对路径> node --test tests/browser/citation-popover.cjs
# 设置 CITATION_SCREENSHOTS=<输出目录> 可保存浏览器截图。
```
