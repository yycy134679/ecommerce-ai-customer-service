# 第五章任务卡 #11：裸 ReAct 循环演示

## 结论

已提供独立的只读 ReAct 命令行演示。循环直接调用现有聊天模型和 `query_order`、`query_product`、`query_logistics`，执行工具后把结果回灌模型，不需要 LangGraph、FastAPI、Milvus 或 MySQL 服务。正式应用不导入该脚本。

真实模型冒烟未验证：本卡没有获得模型调用授权，下面的验收使用假模型驱动、真实只读工具函数。

## 入口

```bash
uv run python -m scripts.bare_react_demo "订单 1001 的物流到哪了？" --max-steps 6
```

`--max-steps` 可设为 1–6。命令需要现有 `.env` 中的聊天模型配置，并会调用真实模型。

## 停止条件

- 模型不再调用工具：自然收敛，保留模型回答或追问。
- 缺少编号：模型直接追问，本轮结束。
- 连续两轮请求完全相同的工具和参数：执行前停止，并打印重复调用。
- 达到步数上限：执行最后一轮工具，打印上限原因，返回固定兜底。

## 订单 1001 离线证据

以下输出由假模型依次请求 `query_order`、`query_logistics`，再给出最终回答；工具本身是项目现有实现。

```text
[第 1 轮]
模型输出：（无文字，直接选择工具）
工具调用：query_order
参数（query_order）：{"order_id": "1001"}
工具结果（query_order）：{"ok": true, "data": {"order_id": "1001", "status": "已发货", "created_at": "2026-10-11 23:30", "amount": 459.0, "currency": "CNY", "product_id": "P1001", "product_name": "轻羽冲锋衣", "spec": "雾灰 / L", "quantity": 1, "shipping_city": "成都", "tracking_no": "TRKc2hpcG1lbnQ6MTAwMQ"}}
状态：继续（工具结果已回灌模型，继续判断）
[第 2 轮]
模型输出：（无文字，直接选择工具）
工具调用：query_logistics
参数（query_logistics）：{"tracking_no": "TRKc2hpcG1lbnQ6MTAwMQ"}
工具结果（query_logistics）：{"ok": true, "data": {"order_id": "1001", "carrier": "京东物流", "tracking_no": "TRKc2hpcG1lbnQ6MTAwMQ", "status": "运输中", "current_location": "成都市", "estimated_delivery": "2026-10-18", "traces": [{"time": "10-17 23:00", "location": "成都市", "description": "运输中，正在派送"}, {"time": "10-17 09:00", "location": "成都分拨中心", "description": "到达分拨中心"}, {"time": "10-16 17:00", "location": "杭州转运中心", "description": "快件已发出"}]}}
状态：继续（工具结果已回灌模型，继续判断）
[第 3 轮]
模型输出：订单 1001 当前在成都市运输中，承运商是京东物流。
工具调用：无
工具结果：无（直接回答或追问）
状态：停止（模型未调用工具，已收敛）
最终回答：订单 1001 当前在成都市运输中，承运商是京东物流。
停止原因：no_tool_calls
```

## 验证

```text
uv run pytest -q tests/test_bare_react_demo.py
10 passed

uv run pytest -q
288 passed

uv run python -m compileall -q app scripts
通过
```

