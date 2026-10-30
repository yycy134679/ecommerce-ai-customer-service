# 用 300 个问题对比四种策略

打开 http://localhost:8000/rag-eval 查看报告。当前题目来自[原项目的 300 题](original/eval_ch04.jsonl)，A27、A28 的评分要点按[当前政策](current-shipping-20261029.json)调整。原始题目和标注保留。页面与 CLI 共用评估引擎；新建运行会调用真实模型并产生费用，需要先取得用户授权。

页面默认“检索 + 生成评估”，CLI 默认只跑检索，传 `--mode end_to_end` 才增加混合重排生成与裁判。生成段使用独立的证据回答流程，与当前聊天图的区别、历史运行进度和续跑条件见 [评估与验收](../docs/评估与验收.md#rag-检索与生成质量评估)。

用 `--ids B1` 运行单题，用 `--buckets B_model` 运行一个桶，用 `--resume RUN_ID` 继续同一配置的运行。结果保存在 `data/rag-eval`，页面可导出逐题 JSON 和分桶 Markdown 报告。

`dataset.json` 和 `corpus/` 是上一轮 20 题演示材料，[pet300-v2](pet300/README.md) 是迁移前的 300 题及修正标注；它们保留供历史记录引用。当前入口使用更新后的运费标注和运行时在线知识快照。

第九章的 `eval-flywheel` 命令复用同一评估引擎，完整成功后将汇总写入 MySQL `eval_runs`。原项目题集的 `calibrate-confidence` 只使用人工确认、未标记冲突的拒答标注；迁移后原有阈值尚未重新校准。该命令默认读取 `evaluations/original/calibration-review.json`，该文件当前不存在，未建立前会直接报错。命令和续跑方式见[运行指南](../docs/运行指南.md#观测与数据飞轮)。

意图分流、指代补全和退款扩写使用独立标注集与脚本，见[意图评估说明](intents/README.md)。

原项目的知识抽取、挖知识、独立召回、工具选择和摘要样例见[辅助评估说明](original/AUXILIARY.md)。
