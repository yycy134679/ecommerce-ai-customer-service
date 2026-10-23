# 校准前评估

这轮结果使用 `RERANK_MIN_SCORE=0.3` 和逐条绝对阈值。它暴露了可答问题被过度拒答：hybrid_rerank 可答覆盖率 0.812，口语退款问题与“电子报销”问题被拒。最终验收使用相邻目录 `../evaluation-calibrated/` 的相对候选下限。
