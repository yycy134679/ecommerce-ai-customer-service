from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import func, or_, select

from ..db.database import Database
from ..db.models import KnowledgeChunk, QaExtractionStaging
from ..knowledge.chunking import ChunkDraft


@dataclass(frozen=True)
class SyncResult:
    created: list[int]
    deleted: list[int]
    updated: int
    unchanged: int


@dataclass(frozen=True)
class PendingChunk:
    id: int
    category: str
    questions: str
    answer: str


@dataclass(frozen=True)
class KnowledgeRow:
    id: int
    category: str
    questions: str
    answer: str


@dataclass(frozen=True)
class KnowledgeDetailRow:
    id: int
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool


@dataclass(frozen=True)
class MaterialInsertResult:
    created: list[int]
    reused: int


@dataclass(frozen=True)
class StagingRow:
    id: int
    batch_no: str
    source_ref: str | None
    question: str
    answer: str
    category: str
    status: str


def _document_condition():
    return or_(
        KnowledgeChunk.content_type.is_(None),
        KnowledgeChunk.content_type != "qa_mined",
    )


def sync_document_chunks(
    database: Database, drafts: list[ChunkDraft]
) -> SyncResult:
    """一个事务内把本次文档切分结果同步到 MySQL。"""

    unique: list[ChunkDraft] = []
    seen: set[str] = set()
    for draft in drafts:
        if draft.content_hash in seen:
            continue
        seen.add(draft.content_hash)
        unique.append(draft)
    desired = {draft.content_hash for draft in unique}
    order = {draft.content_hash: index for index, draft in enumerate(unique)}
    document_key = {
        draft.content_hash: draft.document_key
        or (draft.section_path.split(" > ")[0] if draft.section_path else draft.category)
        for draft in unique
    }

    with database.session() as session:
        document_rows = session.scalars(
            select(KnowledgeChunk).where(_document_condition())
        ).all()
        existing_hashes = set(
            session.scalars(select(KnowledgeChunk.content_hash)).all()
        )
        document_by_hash = {row.content_hash: row for row in document_rows}
        stale = [row for row in document_rows if row.content_hash not in desired]

        # 先断开本批文档知识块的指针，避免删除时被自引用外键挡住。
        for row in document_rows:
            row.prev_chunk_id = None
            row.next_chunk_id = None
        session.flush()

        deleted_ids = [row.id for row in stale]
        for row in stale:
            session.delete(row)
        session.flush()

        created_rows: list[KnowledgeChunk] = []
        for draft in unique:
            if draft.content_hash in existing_hashes:
                continue
            row = KnowledgeChunk(
                category=draft.category,
                questions=draft.questions,
                answer=draft.answer,
                content_hash=draft.content_hash,
                section_path=draft.section_path,
                content_type=draft.content_type,
                is_key_clause=draft.is_key_clause,
                vectorize_status="pending",
            )
            session.add(row)
            created_rows.append(row)
            existing_hashes.add(draft.content_hash)
        session.flush()

        updated = 0
        unchanged = 0
        for draft in unique:
            row = document_by_hash.get(draft.content_hash)
            if row is None:
                continue
            changed = (
                row.section_path != draft.section_path
                or row.content_type != draft.content_type
                or bool(row.is_key_clause) != draft.is_key_clause
            )
            if changed:
                row.section_path = draft.section_path
                row.content_type = draft.content_type
                row.is_key_clause = draft.is_key_clause
                updated += 1
            else:
                unchanged += 1
        session.flush()

        rows = session.scalars(
            select(KnowledgeChunk).where(_document_condition())
        ).all()
        groups: dict[str, list[KnowledgeChunk]] = defaultdict(list)
        for row in rows:
            group_key = document_key.get(
                row.content_hash,
                (row.section_path or row.category).split(" > ")[0],
            )
            groups[group_key].append(row)
        for group in groups.values():
            group.sort(
                key=lambda row: (order.get(row.content_hash, 10**9), row.id)
            )
            for index, row in enumerate(group):
                row.prev_chunk_id = group[index - 1].id if index > 0 else None
                row.next_chunk_id = (
                    group[index + 1].id if index + 1 < len(group) else None
                )

        session.commit()
        return SyncResult(
            created=[row.id for row in created_rows],
            deleted=deleted_ids,
            updated=updated,
            unchanged=unchanged,
        )


def reset_done_to_pending(database: Database) -> int:
    """Milvus 集合新建时，把已向量化状态回退，等待全量重建。"""

    with database.session() as session:
        rows = session.scalars(
            select(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "done")
        ).all()
        for row in rows:
            row.vectorize_status = "pending"
            row.vector_id = None
        session.commit()
        return len(rows)


def insert_material_chunks(
    database: Database, drafts: list[ChunkDraft]
) -> MaterialInsertResult:
    """只增量写入一份材料，不删除任何已有知识块。"""

    unique: list[ChunkDraft] = []
    seen: set[str] = set()
    for draft in drafts:
        digest = draft.content_hash
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(draft)

    with database.session() as session:
        existing_hashes = set(
            session.scalars(select(KnowledgeChunk.content_hash)).all()
        )
        created: list[KnowledgeChunk] = []
        reused = 0
        for draft in unique:
            if draft.content_hash in existing_hashes:
                reused += 1
                continue
            row = KnowledgeChunk(
                category=draft.category,
                questions=draft.questions,
                answer=draft.answer,
                content_hash=draft.content_hash,
                section_path=draft.section_path,
                content_type=draft.content_type,
                is_key_clause=draft.is_key_clause,
                vectorize_status="pending",
            )
            session.add(row)
            created.append(row)
            existing_hashes.add(draft.content_hash)
        session.flush()
        for index, row in enumerate(created):
            row.prev_chunk_id = created[index - 1].id if index else None
            row.next_chunk_id = (
                created[index + 1].id if index + 1 < len(created) else None
            )
        ids = [row.id for row in created]
        session.commit()
        return MaterialInsertResult(created=ids, reused=reused)


def statuses_for_hashes(
    database: Database, digests: list[str]
) -> dict[str, str]:
    if not digests:
        return {}
    with database.session() as session:
        rows = session.execute(
            select(KnowledgeChunk.content_hash, KnowledgeChunk.vectorize_status).where(
                KnowledgeChunk.content_hash.in_(digests)
            )
        ).all()
        return {str(digest): str(status) for digest, status in rows}


def list_pending(
    database: Database, after_id: int, limit: int
) -> list[PendingChunk]:
    with database.session() as session:
        rows = session.scalars(
            select(KnowledgeChunk)
            .where(
                KnowledgeChunk.vectorize_status == "pending",
                KnowledgeChunk.id > after_id,
            )
            .order_by(KnowledgeChunk.id)
            .limit(limit)
        ).all()
        return [
            PendingChunk(
                id=row.id,
                category=row.category,
                questions=row.questions,
                answer=row.answer,
            )
            for row in rows
        ]


def mark_vectorized(database: Database, entries: list[tuple[int, str]]) -> None:
    with database.session() as session:
        for item_id, vector_id in entries:
            row = session.get(KnowledgeChunk, item_id)
            if row is None:
                continue
            row.vector_id = vector_id
            row.vectorize_status = "done"
        session.commit()


def list_done_by_ids(database: Database, ids: list[int]) -> dict[int, KnowledgeRow]:
    if not ids:
        return {}
    with database.session() as session:
        rows = session.scalars(
            select(KnowledgeChunk).where(
                KnowledgeChunk.id.in_(ids),
                KnowledgeChunk.vectorize_status == "done",
            )
        ).all()
        return {
            row.id: KnowledgeRow(
                id=row.id,
                category=row.category,
                questions=row.questions,
                answer=row.answer,
            )
            for row in rows
        }


def list_done_details_by_ids(
    database: Database, ids: list[int]
) -> dict[int, KnowledgeDetailRow]:
    if not ids:
        return {}
    with database.session() as session:
        rows = session.scalars(
            select(KnowledgeChunk).where(
                KnowledgeChunk.id.in_(ids),
                KnowledgeChunk.vectorize_status == "done",
            )
        ).all()
        return {
            row.id: KnowledgeDetailRow(
                id=row.id,
                category=row.category,
                questions=row.questions,
                answer=row.answer,
                section_path=row.section_path,
                content_type=row.content_type,
                is_key_clause=bool(row.is_key_clause),
            )
            for row in rows
        }


def count_chunks(database: Database) -> int:
    with database.session() as session:
        return session.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0


def count_pending(database: Database) -> int:
    with database.session() as session:
        return (
            session.scalar(
                select(func.count())
                .select_from(KnowledgeChunk)
                .where(KnowledgeChunk.vectorize_status == "pending")
            )
            or 0
        )


def status_counts(database: Database) -> dict[str, int]:
    with database.session() as session:
        rows = session.execute(
            select(KnowledgeChunk.vectorize_status, func.count()).group_by(
                KnowledgeChunk.vectorize_status
            )
        ).all()
    pending = sum(int(total) for status, total in rows if str(status) == "pending")
    done = sum(int(total) for status, total in rows if str(status) == "done")
    return {"total": pending + done, "pending": pending, "done": done}


def hash_exists(database: Database, digest: str) -> bool:
    with database.session() as session:
        return (
            session.scalar(
                select(func.count())
                .select_from(KnowledgeChunk)
                .where(KnowledgeChunk.content_hash == digest)
            )
            or 0
        ) > 0


def batch_exists(database: Database, batch_no: str) -> bool:
    with database.session() as session:
        return (
            session.scalar(
                select(func.count())
                .select_from(QaExtractionStaging)
                .where(QaExtractionStaging.batch_no == batch_no)
            )
            or 0
        ) > 0


def insert_staging_rows(
    database: Database,
    batch_no: str,
    rows: list[dict[str, str | None]],
    status: str = "extracted",
) -> int:
    with database.session() as session:
        session.add_all(
            [
                QaExtractionStaging(
                    batch_no=batch_no,
                    source_ref=row.get("source_ref"),
                    question=str(row.get("question") or ""),
                    answer=str(row.get("answer") or ""),
                    category=str(row.get("category") or "其他"),
                    status=status,
                )
                for row in rows
            ]
        )
        session.commit()
        return len(rows)


def list_extracted(database: Database) -> list[StagingRow]:
    with database.session() as session:
        rows = session.scalars(
            select(QaExtractionStaging)
            .where(QaExtractionStaging.status == "extracted")
            .order_by(QaExtractionStaging.id)
        ).all()
        return [
            StagingRow(
                id=row.id,
                batch_no=row.batch_no,
                source_ref=row.source_ref,
                question=row.question,
                answer=row.answer,
                category=row.category,
                status=row.status,
            )
            for row in rows
        ]


def apply_mining_results(
    database: Database,
    kept: list[ChunkDraft],
    statuses: dict[int, str],
) -> list[int]:
    """保留项入库与暂存状态更新在同一个事务里。"""

    with database.session() as session:
        created: list[KnowledgeChunk] = []
        for draft in kept:
            row = KnowledgeChunk(
                category=draft.category,
                questions=draft.questions,
                answer=draft.answer,
                content_hash=draft.content_hash,
                section_path=f"历史对话 > {draft.category}",
                content_type="qa_mined",
                is_key_clause=False,
                vectorize_status="pending",
            )
            session.add(row)
            created.append(row)
        for item_id, status in statuses.items():
            row = session.get(QaExtractionStaging, item_id)
            if row is not None:
                row.status = status
        session.flush()
        ids = [row.id for row in created]
        session.commit()
        return ids


def list_staging(database: Database) -> list[StagingRow]:
    with database.session() as session:
        rows = session.scalars(
            select(QaExtractionStaging).order_by(QaExtractionStaging.id)
        ).all()
        return [
            StagingRow(
                id=row.id,
                batch_no=row.batch_no,
                source_ref=row.source_ref,
                question=row.question,
                answer=row.answer,
                category=row.category,
                status=row.status,
            )
            for row in rows
        ]


def list_chunk_rows(database: Database) -> list[KnowledgeRow]:
    with database.session() as session:
        rows = session.scalars(
            select(KnowledgeChunk).order_by(KnowledgeChunk.id)
        ).all()
        return [
            KnowledgeRow(
                id=row.id,
                category=row.category,
                questions=row.questions,
                answer=row.answer,
            )
            for row in rows
        ]


def get_chunk(database: Database, chunk_id: int) -> KnowledgeChunk | None:
    with database.session() as session:
        row = session.get(KnowledgeChunk, chunk_id)
        if row is not None:
            session.expunge(row)
        return row
