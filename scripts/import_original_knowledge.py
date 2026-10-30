"""把原项目的知识原文和既有向量迁入新集合，保留原集合和可恢复备份。"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.config import load_settings
from app.db.database import Database
from app.db.models import KnowledgeChunk, QaExtractionStaging
from app.knowledge.replace import TYPES, restore, restore_rows, rows, set_collection, set_config, trash
from app.knowledge.text import content_hash
from app.knowledge.vector_store import MilvusVectorStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--backup", required=True, type=Path)
    args = parser.parse_args()
    settings = load_settings()
    source = json.loads(args.snapshot.read_text(encoding="utf-8"))
    if source["embedding_model"] != settings.embedding_model or source["embedding_base_url"] != settings.embedding_base_url:
        raise ValueError("原项目向量模型或服务不同，不能直接复用向量")
    old = json.loads((args.backup / "knowledge.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.backup / "manifest.json").read_text(encoding="utf-8"))
    manifest.setdefault("previous_embedding_text_format", settings.embedding_text_format)
    (args.backup / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    database = Database(settings.database_url)
    current = {"chunks": rows(database, KnowledgeChunk), "staging": rows(database, QaExtractionStaging)}
    if json.loads(json.dumps(current, default=lambda v: v.isoformat())) != old:
        raise ValueError("在线知识或暂存数据在备份后发生变化，请重新备份")
    if settings.milvus_collection != manifest["previous_collection"]:
        raise ValueError("在线集合在备份后发生变化，请重新备份")
    if {p.name for p in args.documents.glob("*.md")} != set(TYPES):
        raise ValueError("来源必须是六份知识文档")

    original = source["rows"]
    vectors = {int(row["id"]): row for row in source["vectors"]}
    if len(original) != len(vectors) or {int(row["id"]) for row in original} != set(vectors):
        raise ValueError("来源知识和向量主键不一致")
    if any(row["vectorize_status"] != "done" or row["answer"] != vectors[row["id"]]["answer"]
           or row["questions"] != vectors[row["id"]]["question"] for row in original):
        raise ValueError("来源索引与知识原文不一致")

    maximum = max((row["id"] for row in current["chunks"]), default=0)
    ids = {int(row["id"]): maximum + index for index, row in enumerate(original, 1)}
    new_rows = []
    for item in original:
        row = dict(item)
        old_id = int(row["id"])
        row["id"] = ids[old_id]
        for key in ("prev_chunk_id", "next_chunk_id"):
            row[key] = ids[row[key]] if row[key] is not None else None
        for key in ("created_at", "updated_at"):
            row[key] = datetime.fromisoformat(row[key]) if row[key] else None
        row["content_hash"] = content_hash(row["category"], row["questions"], row["answer"])
        row["vector_id"] = str(row["id"])
        new_rows.append(row)
    if len({row["content_hash"] for row in new_rows}) != len(new_rows):
        raise ValueError("来源包含重复知识块，不能写入当前数据库")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    collection = "knowledge_original_" + stamp
    store = MilvusVectorStore(settings.milvus_uri, collection, hybrid=True, embedding_text_format="python-original")
    if not store.ensure_collection():
        raise ValueError("新集合已存在，拒绝覆盖")
    store.upsert_documents([ids[row["id"]] for row in original],
                           [vectors[row["id"]]["dense"] for row in original],
                           [vectors[row["id"]]["text"] for row in original],
                           [row["category"] for row in original])
    indexed = store._get_client().query(collection, filter="", output_fields=["id"], limit=16384)
    if {int(row["id"]) for row in indexed} != set(ids.values()):
        raise ValueError("新集合主键不一致；在线数据未切换")

    target = settings.knowledge_dir
    staged = args.backup / "import-documents"
    staged.mkdir()
    for filename, kind in TYPES.items():
        if filename == "product-specs.md":
            kind = "spec"
        text = (args.documents / filename).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        title = next(line[2:].strip() for line in text.splitlines() if line.startswith("# "))
        (staged / filename).write_text(f"---\ntitle: {title}\ncontent_type: {kind}\nsource_format: python-original\n---\n\n" + text, encoding="utf-8")
    try:
        restore_rows(database, new_rows, [])
        for path in target.glob("*.md"):
            trash(path)
        for path in staged.glob("*.md"):
            shutil.copy2(path, target / path.name)
        set_collection(Path(".env"), collection)
        set_config(Path(".env"), "EMBEDDING_TEXT_FORMAT", "python-original")
    except Exception:
        restore(args.backup, database, target, Path(".env"))
        raise
    manifest.update(new_collection=collection, imported_chunks=len(new_rows), source=str(args.snapshot.resolve()), id_mapping=ids)
    (args.backup / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"collection": collection, "chunks": len(new_rows), "backup": str(args.backup.resolve())}, ensure_ascii=False))
    database.engine.dispose()


if __name__ == "__main__":
    main()
