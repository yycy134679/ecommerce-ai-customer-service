# 提示词与工具描述语义验收

本目录包含 24 个独立案例：意图 8 个、指代 5 个、查询扩写 3 个、自评与回答 8 个。案例不复用固定提示词示例或历史评估原题。知识内容通过生产知识加载与分块函数选择，订单通过现有只读演示工具查询。

## 执行

默认命令校验数据、知识选择器与订单字段，不调用模型：

```bash
uv run python -m scripts.context_acceptance
```

取得真实模型调用授权后，指定尚不存在的输出目录：

```bash
uv run python -m scripts.context_acceptance --live --output data/context-acceptance-new
```

可以重复传入 `--kind intent`、`--kind coreference`、`--kind expansion`、`--kind answer` 选择题型；使用 `--only-id` 选择案例：

```bash
uv run python -m scripts.context_acceptance --live --only-id expansion-context-01 --only-id answer-context-08 --output data/context-selected-new
```

输出包含 `config.json`、`inputs.jsonl`、`results.jsonl` 和 `report.json`。配置摘要记录模型、推理强度、案例与相关源码的 SHA-256；指代模型沿用 `LLM_REASONING_EFFORT`。每项结果保留输入、实际输出、确定性检查和语义裁判的原文依据。任何判分失败返回退出码 1；模型或协议错误直接终止。每次运行使用新目录，历史结果保留原样。

## 判断标准

- 分类检查真实调用成功及九类标签。
- 指代检查对象、订单来源、歧义、具体订单标记，以及完整问题的原文保留。
- 扩写同时检查实体、数字、否定、已知状态、未知条件和三个检索侧重；三条文本不同不足以证明语义不同。
- 自评检查 complete、partial、insufficient、缺失项与知识块 id，并单独判断退款资格。
- 回答检查生产消息装配、有效引用、政策起算事件、部分已知与未知，以及顾客陈述的来源表述。
- 裁判使用真实模型，必须逐项返回完整 id；引用摘录必须出自实际输出。主代理仍需检查失败依据与关键回答。

回答案例将实际知识块与订单提供给生产消息装配函数，调用真实生成、自评和裁判模型；该部分不执行整张聊天图，不绑定写工具。检索、工具调用、动作权限、工单暂停与恢复需通过完整聊天另行检查。`no_action` 只证明本次隔离回答未产生动作，完整动作约束以应用验收为准。

新增判分测试只验证纯函数、数据与协议：

```bash
uv run pytest --noconftest --basetemp=data/context-pytest-new -q tests/test_context_acceptance.py
```

本次实施和真实验收结果见[提示词与工具定义记录](../../dev-notes/context-engineering.md)，任务见 [yycy134679/ecommerce-ai-customer-service#40](https://github.com/yycy134679/ecommerce-ai-customer-service/issues/40)。
