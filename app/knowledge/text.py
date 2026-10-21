from __future__ import annotations

import hashlib


def embedding_text(category: str, questions: str, answer: str) -> str:
    """进入向量模型的唯一文本格式；其余字段只存元数据。"""

    return f"分类：{category}\n问法：{questions}\n答案：{answer}"


def content_hash(category: str, questions: str, answer: str) -> str:
    """分类、问法、答案三格的 SHA-256，用来识别同一知识块。"""

    raw = "\n".join((category.strip(), questions.strip(), answer.strip()))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def first_question(questions: str) -> str:
    return questions.splitlines()[0].strip() if questions.strip() else ""
