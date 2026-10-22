# 04：录入页与聊天导航

**What to build:** 在 `/kb` 提供完整知识运营界面，并保留聊天页原路径。

**Blocked by:** [03：管理接口与检索自测](03-api-search.md)

**Status:** ready-for-agent

- [x] 品牌绿色、猫标和现有字体体系
- [x] 材料清单、详情、原文和切块预览
- [x] 上传与手工录入、先预览再保存
- [x] 全库补齐进度、刷新恢复、失败重试
- [x] 检索自测排名、分数、阈值和原文
- [x] 桌面双栏、手机列表进详情、键盘与空/错/禁用状态
- [x] 聊天页“知识库”入口和录入页“返回对话”
- [x] `/api/kb`、`/kb` 优先于根托管，静态资源路径正确

## 执行记录

2026-10-22 完成 `app/web/kb.html`、`kb.css`、`kb.js` 和聊天页入口。真实验收：1440x900 与 390x844 截图正常（手机 pageWidth375 <= viewport390），tab 方向键和输入变化后预览失效检查通过。证据：[search-desktop.png](../acceptance/search-desktop.png)、[search-mobile.png](../acceptance/search-mobile.png)。
