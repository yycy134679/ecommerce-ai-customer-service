from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..db.database import Database
from ..repositories import knowledge as repo
from .chunking import (
    SUPPORTED_CONTENT_TYPES,
    ParsedDocument,
    parse_document,
    parse_markdown,
)
from .errors import DocumentError


MAX_MATERIAL_BYTES = 1024 * 1024
MAX_TITLE_CHARS = 100


class MaterialError(ValueError):
    """材料内容不符合录入约定。"""


class MaterialNotFound(MaterialError):
    """材料文件不存在或不在允许的目录中。"""


class MaterialIndexError(RuntimeError):
    """材料文件已保存，但知识块入库失败。"""

    def __init__(self, name: str) -> None:
        super().__init__("材料文件已保存，但知识块入库失败")
        self.name = name


@dataclass(frozen=True)
class NormalizedMaterial:
    markdown: str
    parsed: ParsedDocument
    uploaded_name: str


@dataclass(frozen=True)
class MaterialSaveResult:
    name: str
    created: int
    reused: int
    reused_file: bool


def _validate_title(value: str) -> str:
    title = value.strip().strip('"\'')
    if not title:
        raise MaterialError("标题不能为空")
    if len(title) > MAX_TITLE_CHARS:
        raise MaterialError(f"标题最多 {MAX_TITLE_CHARS} 个字")
    if any(character in title for character in ("\n", "\r", "\x00")):
        raise MaterialError("标题不能包含换行或控制字符")
    return title


def _validate_type(value: str) -> str:
    content_type = value.strip().lower()
    if content_type not in SUPPORTED_CONTENT_TYPES:
        raise MaterialError("内容类型必须是：" + "、".join(sorted(SUPPORTED_CONTENT_TYPES)))
    return content_type


def _wrap_markdown(title: str, content_type: str, body: str) -> str:
    title = _validate_title(title)
    content_type = _validate_type(content_type)
    body = body.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not body:
        raise MaterialError("正文不能为空")
    return f"---\ntitle: {title}\ncontent_type: {content_type}\n---\n\n{body}\n"


def _decode_upload(filename: str, data: bytes) -> str:
    if len(data) > MAX_MATERIAL_BYTES:
        raise MaterialError("文件不能超过 1 MiB")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".md", ".txt"}:
        raise MaterialError("只支持 .md 和 .txt 文件")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise MaterialError("文件必须是 UTF-8 编码") from None


class MaterialStore:
    """知识文档文件的读取、预览和增量保存。"""

    def __init__(self, docs_dir: Path, database: Database) -> None:
        self.docs_dir = Path(docs_dir)
        self._database = database

    def _root(self) -> Path:
        return self.docs_dir.expanduser().resolve()

    def _path(self, name: str) -> Path:
        if (
            not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or "\x00" in name
            or not name.endswith(".md")
        ):
            raise MaterialNotFound("材料文件不存在")
        root = self._root()
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise MaterialNotFound("材料文件不存在")
        return path

    def _normalize_markdown(self, text: str, source: str) -> ParsedDocument:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        try:
            parsed = parse_markdown(text, source)
        except DocumentError as exc:
            raise MaterialError(str(exc)) from None
        if len(parsed.title) > MAX_TITLE_CHARS:
            raise MaterialError(f"标题最多 {MAX_TITLE_CHARS} 个字")
        if any(character in parsed.title for character in ("\n", "\r", "\x00")):
            raise MaterialError("标题不能包含换行或控制字符")
        if not parsed.drafts:
            raise MaterialError("正文没有可切分的内容")
        return parsed

    def prepare_manual(
        self, title: str, content_type: str, body: str
    ) -> NormalizedMaterial:
        title = _validate_title(title)
        content_type = _validate_type(content_type)
        if not body.strip():
            raise MaterialError("正文不能为空")
        try:
            body_bytes = len(body.encode("utf-8"))
        except UnicodeEncodeError:
            raise MaterialError("正文不是有效的 UTF-8 文本") from None
        if body_bytes > MAX_MATERIAL_BYTES:
            raise MaterialError("正文不能超过 1 MiB（按 UTF-8 字节计算）")
        markdown = _wrap_markdown(title, content_type, body)
        return NormalizedMaterial(
            markdown=markdown,
            parsed=self._normalize_markdown(markdown, "preview.md"),
            uploaded_name="手工录入",
        )

    def prepare_upload(self, filename: str, data: bytes) -> NormalizedMaterial:
        text = _decode_upload(filename, data).replace("\r\n", "\n").replace(
            "\r", "\n"
        )
        suffix = Path(filename).suffix.lower()
        if suffix == ".md" and text.startswith("---\n"):
            markdown = text.replace("\r\n", "\n").replace("\r", "\n")
            parsed = self._normalize_markdown(markdown, filename)
        else:
            fallback_title = _validate_title(Path(filename).stem)
            markdown = _wrap_markdown(fallback_title, "manual", text)
            parsed = self._normalize_markdown(markdown, filename)
        if not markdown.endswith("\n"):
            markdown += "\n"
        return NormalizedMaterial(
            markdown=markdown,
            parsed=parsed,
            uploaded_name=filename,
        )

    def _chunk_payload(self, document: ParsedDocument) -> list[dict[str, object]]:
        hashes = [draft.content_hash for draft in document.drafts]
        statuses = repo.statuses_for_hashes(self._database, hashes)
        chunks: list[dict[str, object]] = []
        for index, draft in enumerate(document.drafts, start=1):
            chunks.append(
                {
                    "index": index,
                    "category": draft.category,
                    "questions": draft.questions,
                    "answer": draft.answer,
                    "section_path": draft.section_path,
                    "content_type": draft.content_type,
                    "is_key_clause": draft.is_key_clause,
                    "chars": len(draft.answer),
                    "content_hash": draft.content_hash,
                    "status": statuses.get(draft.content_hash, "new"),
                }
            )
        return chunks

    @staticmethod
    def _counts(chunks: list[dict[str, object]]) -> dict[str, int]:
        return {
            "chunk_count": len(chunks),
            "new_count": sum(item["status"] == "new" for item in chunks),
            "pending_count": sum(item["status"] == "pending" for item in chunks),
            "done_count": sum(item["status"] == "done" for item in chunks),
        }

    @staticmethod
    def _state(counts: dict[str, int]) -> str:
        if counts["new_count"]:
            has_existing = counts["done_count"] + counts["pending_count"] > 0
            return "partial" if has_existing else "unindexed"
        if counts["pending_count"]:
            return "pending" if counts["done_count"] == 0 else "partial"
        return "indexed"

    def _summary(
        self,
        path: Path,
        document: ParsedDocument | None,
        chunks: list[dict[str, object]],
        error: str | None = None,
    ) -> dict[str, object]:
        stat = path.stat()
        counts = self._counts(chunks)
        return {
            "name": path.name,
            "title": document.title if document else path.stem,
            "content_type": document.content_type if document else None,
            "state": "error" if error else self._state(counts),
            "error": error,
            "modified_at": datetime.fromtimestamp(
                stat.st_mtime, timezone.utc
            ).isoformat(),
            **counts,
        }

    def list_materials(self) -> list[dict[str, object]]:
        root = self._root()
        if not root.is_dir():
            return []
        paths = sorted(
            (
                path
                for path in root.glob("*.md")
                if path.is_file() and path.resolve().parent == root
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        materials: list[dict[str, object]] = []
        for path in paths:
            try:
                document = parse_markdown(self._read_text(path), str(path.resolve()))
                if not document.drafts:
                    raise DocumentError("正文没有可切分的内容")
                materials.append(
                    self._summary(path, document, self._chunk_payload(document))
                )
            except (DocumentError, OSError, UnicodeError) as exc:
                materials.append(
                    self._summary(path, None, [], self._file_error(exc))
                )
        return materials

    @staticmethod
    def _read_text(path: Path) -> str:
        return path.read_text(encoding="utf-8-sig")

    @staticmethod
    def _file_error(exc: Exception) -> str:
        if isinstance(exc, UnicodeError):
            return "文件不是 UTF-8 编码，无法读取"
        if isinstance(exc, OSError):
            return "材料文件读取失败"
        return str(exc)

    def material_detail(self, name: str) -> dict[str, object]:
        path = self._path(name)
        try:
            raw = self._read_text(path)
        except (OSError, UnicodeError) as exc:
            summary = self._summary(path, None, [], self._file_error(exc))
            return {**summary, "raw": "", "chunks": []}
        try:
            document = parse_markdown(raw, str(path.resolve()))
            if not document.drafts:
                raise DocumentError("正文没有可切分的内容")
            chunks = self._chunk_payload(document)
            summary = self._summary(path, document, chunks)
        except (DocumentError, UnicodeError) as exc:
            chunks = []
            summary = self._summary(path, None, [], self._file_error(exc))
        return {**summary, "raw": raw, "chunks": chunks}

    def preview_manual(
        self, title: str, content_type: str, body: str
    ) -> dict[str, object]:
        normalized = self.prepare_manual(title, content_type, body)
        return self._preview_payload(normalized)

    def preview_upload(self, filename: str, data: bytes) -> dict[str, object]:
        normalized = self.prepare_upload(filename, data)
        return self._preview_payload(normalized)

    def _preview_payload(self, normalized: NormalizedMaterial) -> dict[str, object]:
        chunks = self._chunk_payload(normalized.parsed)
        counts = self._counts(chunks)
        return {
            "title": normalized.parsed.title,
            "content_type": normalized.parsed.content_type,
            "source_name": normalized.uploaded_name,
            **counts,
            "chunks": chunks,
        }

    def save_manual(
        self, title: str, content_type: str, body: str
    ) -> MaterialSaveResult:
        return self._save(self.prepare_manual(title, content_type, body))

    def save_upload(self, filename: str, data: bytes) -> MaterialSaveResult:
        return self._save(self.prepare_upload(filename, data))

    def _find_identical(self, markdown: str) -> Path | None:
        root = self._root()
        if not root.is_dir():
            return None
        target = markdown.strip()
        for path in sorted(root.glob("*.md")):
            if not path.is_file() or path.resolve().parent != root:
                continue
            try:
                if self._read_text(path).strip() == target:
                    return path
            except (OSError, UnicodeError):
                continue
        return None

    def _new_name(self) -> tuple[Path, str]:
        root = self._root()
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        for _ in range(12):
            name = f"kb-{stamp}-{secrets.token_hex(2)}.md"
            path = root / name
            if not path.exists():
                return path, name
        raise MaterialError("无法生成材料文件名，请稍后重试")

    def _save(self, normalized: NormalizedMaterial) -> MaterialSaveResult:
        identical = self._find_identical(normalized.markdown)
        if identical is not None:
            try:
                document = parse_document(identical)
                inserted = repo.insert_material_chunks(self._database, document)
            except Exception as exc:
                raise MaterialIndexError(identical.name) from exc
            return MaterialSaveResult(
                name=identical.name,
                created=len(inserted.created),
                reused=inserted.reused,
                reused_file=True,
            )

        path, name = self._new_name()
        try:
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(normalized.markdown)
        except FileExistsError:
            raise MaterialError("材料文件名冲突，请重试") from None
        except OSError as exc:
            raise MaterialError("材料文件写入失败") from exc
        try:
            document = parse_document(path)
            inserted = repo.insert_material_chunks(self._database, document)
        except Exception as exc:
            raise MaterialIndexError(name) from exc
        return MaterialSaveResult(
            name=name,
            created=len(inserted.created),
            reused=inserted.reused,
            reused_file=False,
        )

    def retry_index(self, name: str) -> MaterialSaveResult:
        path = self._path(name)
        try:
            drafts = parse_document(path)
            if not drafts:
                raise DocumentError("正文没有可切分的内容")
        except (DocumentError, OSError, UnicodeError) as exc:
            raise MaterialError(str(exc)) from None
        try:
            inserted = repo.insert_material_chunks(self._database, drafts)
        except Exception as exc:
            raise MaterialIndexError(name) from exc
        return MaterialSaveResult(
            name=name,
            created=len(inserted.created),
            reused=inserted.reused,
            reused_file=True,
        )
