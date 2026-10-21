import pytest
from sqlalchemy import CHAR
from sqlalchemy.exc import IntegrityError

from app.db.models import KnowledgeChunk, QaExtractionStaging
from tests.fakes import FakeChatModel


def test_content_hash_column_is_char_64():
    column = KnowledgeChunk.__table__.c.content_hash
    assert isinstance(column.type, CHAR)
    assert column.type.length == 64


def test_sqlite_rejects_invalid_vectorize_status(make_app):
    app = make_app(FakeChatModel())
    with app.state.database.session() as session:
        session.add(
            KnowledgeChunk(
                category="退货",
                questions="可以退吗？",
                answer="七天内可以退。",
                content_hash="b" * 64,
                section_path="退货",
                content_type="faq",
                is_key_clause=False,
                vectorize_status="broken",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_sqlite_rejects_invalid_staging_status(make_app):
    app = make_app(FakeChatModel())
    with app.state.database.session() as session:
        session.add(
            QaExtractionStaging(
                batch_no="demo#1-1",
                source_ref="demo#h-1",
                question="可以退吗？",
                answer="七天内可以退。",
                category="退货",
                status="broken",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()
