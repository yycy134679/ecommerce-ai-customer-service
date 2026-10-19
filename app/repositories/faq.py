from __future__ import annotations

from sqlalchemy import or_, select

from ..db.database import Database
from ..db.models import Faq


def search_faq(database: Database, keyword: str, limit: int = 5) -> list[dict[str, str]]:
    """参数化 LIKE 匹配问题和分类；没有命中时返回空列表。"""

    pattern = f"%{keyword}%"
    with database.session() as session:
        rows = session.scalars(
            select(Faq)
            .where(or_(Faq.question.like(pattern), Faq.category.like(pattern)))
            .order_by(Faq.id)
            .limit(limit)
        ).all()
        return [
            {
                "question": row.question,
                "answer": row.answer,
                "category": row.category,
            }
            for row in rows
        ]
