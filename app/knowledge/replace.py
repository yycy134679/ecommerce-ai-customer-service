"""可恢复的全库替换；先建新索引，核对后切换，不删除旧集合。"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy import delete, select, update

from ..config import load_settings
from ..db.base import Base
from ..db.database import Database
from ..db.models import KnowledgeChunk, QaExtractionStaging
from ..model import build_embedding_model
from .build import build_knowledge
from .vector_store import MilvusVectorStore

TYPES = {"product-specs.md": "manual", "product-faq.md": "faq", "after-sales-manual.md": "manual",
         "returns-policy.md": "policy", "billing-shipping.md": "policy", "member-benefits.md": "policy"}


def rows(database, model):
    with database.session() as session:
        return [{c.name: getattr(row, c.name) for c in model.__table__.columns}
                for row in session.scalars(select(model)).all()]


def restore_rows(database, chunks, staging):
    with database.session() as session:
        session.execute(update(KnowledgeChunk).values(prev_chunk_id=None, next_chunk_id=None))
        session.execute(delete(KnowledgeChunk))
        session.execute(delete(QaExtractionStaging))
        # 先插入全部主键，再恢复同表外键。
        links = {r["id"]: (r.get("prev_chunk_id"), r.get("next_chunk_id"), r["updated_at"]) for r in chunks}
        for row in chunks:
            session.add(KnowledgeChunk(**{**row, "prev_chunk_id": None, "next_chunk_id": None}))
        session.flush()
        for item_id, (prev, nxt, updated_at) in links.items():
            session.execute(update(KnowledgeChunk).where(KnowledgeChunk.id == item_id).values(prev_chunk_id=prev, next_chunk_id=nxt, updated_at=updated_at))
        session.add_all(QaExtractionStaging(**r) for r in staging)
        session.commit()


def set_collection(path: Path, collection: str):
    set_config(path, "MILVUS_COLLECTION", collection)


def set_config(path: Path, key: str, value: str):
    text = path.read_text() if path.exists() else ""
    lines = text.splitlines()
    found = False
    for n, line in enumerate(lines):
        if line.startswith(key + "="):
            lines[n] = key + "=" + value
            found = True
    if not found:
        lines.append(key + "=" + value)
    path.write_text("\n".join(lines) + "\n")


def trash(path: Path):
    # 使用系统文件API移入废纸篓，不调用物理删除。
    script = 'import Foundation; for p in CommandLine.arguments.dropFirst() { try FileManager.default.trashItem(at: URL(fileURLWithPath:p), resultingItemURL:nil) }'
    subprocess.run(["swift", "-e", script, str(path.resolve())], check=True, capture_output=True)


def decode_rows(data):
    for row in data:
        for key in ("created_at", "updated_at"):
            if row.get(key):
                row[key] = datetime.fromisoformat(row[key])
    return data


def restore(backup: Path, database, target: Path, env: Path):
    manifest = json.loads((backup / "manifest.json").read_text())
    data = json.loads((backup / "knowledge.json").read_text())
    restore_rows(database, decode_rows(data["chunks"]), decode_rows(data["staging"]))
    for current in target.glob("*.md"):
        trash(current)
    for old in (backup / "documents").glob("*.md"):
        shutil.copy2(old, target / old.name)
    set_collection(env, manifest["previous_collection"])
    if "previous_embedding_text_format" in manifest:
        set_config(env, "EMBEDDING_TEXT_FORMAT", manifest["previous_embedding_text_format"])


def replace(source: Path, settings, env: Path = Path(".env")):
    target = settings.knowledge_dir.resolve()
    if source.resolve() == target:
        raise ValueError("来源目录不能与在线知识目录相同")
    if {p.name for p in source.glob("*.md")} != set(TYPES):
        raise ValueError("来源应为已确认的六份文档")
    database = Database(settings.database_url)
    old_chunks, old_staging = rows(database, KnowledgeChunk), rows(database, QaExtractionStaging)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    backup = Path("data/kb-backups") / stamp
    (backup / "documents").mkdir(parents=True)
    for path in target.glob("*.md"):
        shutil.copy2(path, backup / "documents" / path.name)
    (backup / "knowledge.json").write_text(json.dumps({"chunks": old_chunks, "staging": old_staging},
                                                    ensure_ascii=False, default=lambda v: v.isoformat(), indent=2))
    collection = "knowledge_pet_" + stamp.replace("-", "_")
    manifest = {"previous_collection": settings.milvus_collection, "new_collection": collection,
                "previous_embedding_text_format": settings.embedding_text_format,
                "source": str(source.resolve()), "target": str(target), "created_at": stamp}
    (backup / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    staged_docs = backup / "new-documents"
    staged_docs.mkdir()
    for filename, content_type in TYPES.items():
        text = (source / filename).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        title = next(line[2:].strip() for line in text.splitlines() if line.startswith("# "))
        (staged_docs / filename).write_text(f"---\ntitle: {title}\ncontent_type: {content_type}\n---\n\n" + text)
    stage_db = Database(f"sqlite+pysqlite:///{(backup / 'new-knowledge.sqlite').resolve()}")
    Base.metadata.create_all(stage_db.engine)
    # 新知识主键高于旧主键，避免旧引用误指向另一条新知识。
    maximum = max((r["id"] for r in old_chunks), default=0)
    if maximum:
        with stage_db.engine.begin() as connection:
            from sqlalchemy import text
            connection.execute(text("INSERT INTO knowledge_chunks (id,category,questions,answer,content_hash,content_type,is_key_clause,vectorize_status,created_at,updated_at) VALUES (:id,'reserve','','','reserve','qa_mined',0,'pending',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"), {"id": maximum})
    store = MilvusVectorStore(settings.milvus_uri, collection, hybrid=True)
    build_knowledge(stage_db, staged_docs, store, build_embedding_model(settings))
    if maximum:
        with stage_db.session() as session:
            session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.id == maximum))
            session.commit()
        store.delete([maximum])
    new_chunks = rows(stage_db, KnowledgeChunk)
    ids = {r["id"] for r in new_chunks}
    indexed = store._get_client().query(collection, filter="", output_fields=["id"], limit=16384)
    if ids != {int(r["id"]) for r in indexed} or any(r["vectorize_status"] != "done" for r in new_chunks):
        raise ValueError("新索引主键或向量化状态校验失败；在线数据未切换")
    model_hits = store.retrieve([], "MH-LP100", "bm25", limit=10)
    model_id = next(r["id"] for r in new_chunks if "MH-LP100" in (r["section_path"] or ""))
    if model_id not in {i for i, _ in model_hits}:
        raise ValueError("型号 BM25 验收失败；在线数据未切换")
    try:
        restore_rows(database, new_chunks, [])
        for path in target.glob("*.md"):
            trash(path)
        for path in staged_docs.glob("*.md"):
            shutil.copy2(path, target / path.name)
        set_collection(env, collection)
        set_config(env, "EMBEDDING_TEXT_FORMAT", "standard")
    except Exception:
        restore(backup, database, target, env)
        raise
    manifest.update(chunks=len(new_chunks), pending=0, verified_ids=sorted(ids), bm25_model_id=model_id)
    (backup / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"backup": str(backup.resolve()), **manifest}, ensure_ascii=False, indent=2))
    stage_db.engine.dispose()


def main():
    parser = argparse.ArgumentParser(description="备份后完整替换知识库，或恢复备份")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--restore", type=Path)
    args = parser.parse_args()
    settings = load_settings()
    if args.restore:
        restore(args.restore, Database(settings.database_url), settings.knowledge_dir, Path(".env"))
    elif args.source:
        replace(args.source, settings)
    else:
        parser.error("需要 --source 或 --restore")


if __name__ == "__main__":
    main()
