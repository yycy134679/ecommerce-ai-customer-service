"""证据分数与阈值扫描；不把组合分解释为概率。"""

import math
from dataclasses import dataclass

VERSION = "ch09-linear-v2"
# 四项信号的权重；改权重时必须同时改 VERSION，旧校准报告会因此标记为过期。
# 阈值选择规则单独记在报告的 selection 字段，不影响信号公式版本。
WEIGHTS = {"top1": 0.5, "valid_count": 0.2, "margin": 0.2, "key_clause": 0.1}


@dataclass(frozen=True)
class EvidenceConfidence:
    score: float
    signals: dict


def compute_evidence_confidence(
    hits: list[dict], valid_line: float = 0.05
) -> EvidenceConfidence:
    def score(hit):
        value = hit.get("rerank_score", hit.get("score", 0))
        try:
            value = float(value)
            return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0
        except (ValueError, TypeError):
            return 0.0

    ordered = sorted(hits, key=score, reverse=True)
    top = score(ordered[0]) if ordered else 0.0
    margin = top - score(ordered[1]) if len(ordered) > 1 else top
    count = sum(score(hit) >= valid_line for hit in ordered)
    key = any(hit.get("is_key_clause") and score(hit) >= valid_line for hit in ordered)
    signals = {
        "top1_score": top,
        "valid_count": count,
        "margin": margin,
        "key_clause_hit": key,
        "version": VERSION,
    }
    return EvidenceConfidence(
        WEIGHTS["top1"] * top
        + WEIGHTS["valid_count"] * min(count / 3, 1)
        + WEIGHTS["margin"] * margin
        + WEIGHTS["key_clause"] * key,
        signals,
    )


# 可答题误拒的上限。误放靠阈值压不下去时（应拒题检索到相近条款、得分与可答题重叠），
# 再压误放只会成片误拒；先保住能答的问题，剩余误放交给生成前自评拦截。
MAX_FALSE_REFUSAL_RATE = 0.05


def calibrate(samples: list[dict], max_false_refusal_rate: float = MAX_FALSE_REFUSAL_RATE) -> dict:
    """在可答题误拒率不超过上限的阈值中取应拒题误放率最低者；误放相同时取放行率更高者。"""
    positives = [x for x in samples if not x["should_refuse"]]
    negatives = [x for x in samples if x["should_refuse"]]
    if not positives or not negatives:
        raise ValueError("校准必须同时包含可答题和应拒答题")
    curve = []
    for threshold in sorted(
        {
            0.0,
            1.0,
            *(x["score"] for x in samples),
            *(min(1.0, math.nextafter(x["score"], 1.0)) for x in samples),
        }
    ):
        tpr = sum(x["score"] >= threshold for x in positives) / len(positives)
        fpr = sum(x["score"] >= threshold for x in negatives) / len(negatives)
        curve.append(
            {
                "threshold": threshold,
                "true_positive_rate": tpr,
                "false_positive_rate": fpr,
                "youden_j": tpr - fpr,
            }
        )
    # 阈值 0 放行全部可答题，误拒为 0，因此候选集合不会为空；容差避免 1 - 19/20 这类浮点误差卡掉恰好在上限上的阈值。
    allowed = [x for x in curve if 1 - x["true_positive_rate"] <= max_false_refusal_rate + 1e-9]
    best = min(allowed, key=lambda x: (x["false_positive_rate"], -x["true_positive_rate"], -x["threshold"]))
    return {
        "version": VERSION,
        "selection": "min_fpr_under_frr_cap",
        "max_false_refusal_rate": max_false_refusal_rate,
        "training_false_refusal_rate": 1 - best["true_positive_rate"],
        "training_false_positive_rate": best["false_positive_rate"],
        "recommended_threshold": best["threshold"],
        "curve": curve,
        "samples": samples,
    }
