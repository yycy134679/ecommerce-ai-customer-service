from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .errors import DocumentError
from .text import content_hash


MAX_CHARS = 500
MAX_OVERLAP = 80
TABLE_ROWS_PER_CHUNK = 10
SUPPORTED_CONTENT_TYPES = {"faq", "policy", "manual", "spec"}

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
KEY_CLAUSE = re.compile(r"\s*【关键条款】\s*$")
SENTENCE = re.compile(r"[^。！？；]*[。！？；]|[^。！？；]+$")
SENTENCE_END = "。！？；"
LONG_SEPARATORS = ("\n", "。！？；", "，,", "")


@dataclass(frozen=True)
class ChunkDraft:
    category: str
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool
    document_key: str = ""

    @property
    def content_hash(self) -> str:
        return content_hash(self.category, self.questions, self.answer)


@dataclass(frozen=True)
class ParsedDocument:
    title: str
    content_type: str
    body: str
    drafts: tuple[ChunkDraft, ...]


def load_documents(docs_dir: Path) -> list[ChunkDraft]:
    """读取目录下全部 Markdown，按出现顺序去重。"""

    if not docs_dir.is_dir():
        raise DocumentError(f"知识文档目录不存在：{docs_dir}")
    documents: list[ChunkDraft] = []
    seen: set[str] = set()
    for path in sorted(docs_dir.glob("*.md")):
        for draft in parse_document(path):
            digest = draft.content_hash
            if digest in seen:
                continue
            seen.add(digest)
            documents.append(draft)
    if not documents:
        raise DocumentError(f"知识文档目录里没有可用的 Markdown：{docs_dir}")
    return documents


def parse_document(path: Path) -> list[ChunkDraft]:
    text = path.read_text(encoding="utf-8").lstrip("\ufeff").replace("\r\n", "\n")
    return list(parse_markdown(text, str(path.resolve())).drafts)


def parse_markdown(text: str, source: str) -> ParsedDocument:
    """从字符串解析一份知识文档；source 只用于稳定身份和报错名称。"""

    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    meta, body = _split_front_matter(text, source)
    title = meta.get("title", "").strip()
    content_type = meta.get("content_type", "").strip().lower()
    if not title:
        raise DocumentError(f"{_source_name(source)} 的 front matter 缺少 title")
    if content_type not in SUPPORTED_CONTENT_TYPES:
        raise DocumentError(
            f"{_source_name(source)} 的 content_type 必须是 "
            f"{'、'.join(sorted(SUPPORTED_CONTENT_TYPES))}"
        )

    if meta.get("source_format") == "python-original":
        from .original_chunking import chunks
        drafts = tuple(ChunkDraft(**item, document_key=source) for item in chunks(body, content_type))
        return ParsedDocument(title=title, content_type=content_type, body=body, drafts=drafts)

    drafts: list[ChunkDraft] = []
    seen: set[str] = set()
    stack: list[tuple[int, str, bool]] = [(0, title, False)]
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        body_text = "\n".join(current).strip()
        current = []
        if not body_text:
            return
        titles = [item[1] for item in stack]
        key_clause = stack[-1][2]
        section_path = " > ".join(titles)
        category = " > ".join(titles[:-1]) or title
        question = titles[-1]
        for piece in split_section(body_text):
            draft = ChunkDraft(
                category=category,
                questions=question,
                answer=piece,
                section_path=section_path,
                content_type=content_type,
                is_key_clause=key_clause,
                document_key=source,
            )
            if draft.content_hash in seen:
                continue
            seen.add(draft.content_hash)
            drafts.append(draft)

    for line in body.split("\n"):
        match = HEADING.match(line.strip())
        if not match:
            current.append(line)
            continue
        flush()
        level = len(match.group(1))
        raw_heading = match.group(2).strip()
        marked = bool(KEY_CLAUSE.search(raw_heading))
        heading = KEY_CLAUSE.sub("", raw_heading).strip()
        if level == 1 and heading == title:
            stack = [(0, title, marked)]
            continue
        while len(stack) > 1 and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading, marked))

    flush()
    return ParsedDocument(
        title=title,
        content_type=content_type,
        body=body,
        drafts=tuple(draft for draft in drafts if draft.answer.strip()),
    )


def _source_name(source: str) -> str:
    return Path(source).name or source


def _split_front_matter(text: str, source: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        raise DocumentError(f"{_source_name(source)} 开头缺少 front matter")
    end = text.find("\n---", 4)
    if end == -1:
        raise DocumentError(f"{_source_name(source)} 的 front matter 没有结束标记")
    header = text[4:end]
    body = text[end + 4 :].lstrip("\n")
    meta: dict[str, str] = {}
    for line in header.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition(":")
        if not separator:
            raise DocumentError(
                f"{_source_name(source)} 的 front matter 行格式不对：{line}"
            )
        meta[key.strip().lower()] = value.strip().strip('"\'')
    return meta, body


def split_section(text: str) -> list[str]:
    """按表格与正文切分，再补不超过 80 字的整句重叠。"""

    pieces: list[tuple[str, str]] = []
    for kind, value in _split_large_tables(text):
        if kind == "table":
            pieces.append((kind, value))
        else:
            pieces.extend(("text", item) for item in _split_prose(value))

    result: list[str] = []
    previous_kind = ""
    previous_text = ""
    for kind, value in pieces:
        value = value.strip()
        if not value:
            continue
        if kind == "text" and previous_kind == "text":
            overlap = _sentence_overlap(previous_text)
            if overlap and not value.startswith(overlap):
                value = overlap + value
        result.append(value)
        previous_kind = kind
        previous_text = value
    return result


def _split_large_tables(text: str) -> list[tuple[str, str]]:
    lines = text.split("\n")
    segments: list[tuple[str, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            segments.append(("text", "\n".join(buffer)))
            buffer.clear()

    index = 0
    while index < len(lines):
        if _is_table_start(lines, index):
            end = index
            while end < len(lines) and lines[end].lstrip().startswith("|"):
                end += 1
            table = lines[index:end]
            data_rows = table[2:]
            table_length = sum(len(line) + 1 for line in table)
            if data_rows and (
                len(data_rows) > TABLE_ROWS_PER_CHUNK or table_length > MAX_CHARS
            ):
                flush()
                header = "\n".join(table[:2])
                for start in range(0, len(data_rows), TABLE_ROWS_PER_CHUNK):
                    rows = data_rows[start : start + TABLE_ROWS_PER_CHUNK]
                    segments.append(("table", "\n".join([header, *rows])))
            else:
                buffer.extend(table)
            index = end
            continue
        buffer.append(lines[index])
        index += 1
    flush()
    return segments


def _is_table_start(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    head = lines[index].strip()
    separator = lines[index + 1].strip()
    if not head.startswith("|") or not separator.startswith("|"):
        return False
    cells = [cell.strip() for cell in separator.strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def _split_prose(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= MAX_CHARS:
        return [text]

    chunks: list[str] = []
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    pending: list[str] = []
    pending_length = 0

    def flush() -> None:
        nonlocal pending, pending_length
        if pending:
            chunks.append("\n\n".join(pending))
            pending = []
            pending_length = 0

    for paragraph in paragraphs:
        if len(paragraph) <= MAX_CHARS:
            extra = len(paragraph) + (2 if pending else 0)
            if pending and pending_length + extra > MAX_CHARS:
                flush()
            pending.append(paragraph)
            pending_length += len(paragraph) + (2 if len(pending) > 1 else 0)
            continue
        flush()
        chunks.extend(_split_long_paragraph(paragraph))
    flush()
    return chunks


def _split_long_paragraph(text: str) -> list[str]:
    return _split_recursive(text, 0)


def _split_recursive(text: str, separator_index: int) -> list[str]:
    """按 spec 的分隔符顺序递归切分，最后才按单字硬切。"""

    if len(text) <= MAX_CHARS:
        return [text] if text else []
    if separator_index >= len(LONG_SEPARATORS):
        return [
            text[start : start + MAX_CHARS]
            for start in range(0, len(text), MAX_CHARS)
        ]

    separator = LONG_SEPARATORS[separator_index]
    if separator == "":
        return [
            text[start : start + MAX_CHARS]
            for start in range(0, len(text), MAX_CHARS)
        ]
    if separator == "\n":
        pieces = re.split(r"(?<=\n)", text)
    else:
        pieces = re.split(rf"(?<=[{re.escape(separator)}])", text)
    pieces = [piece for piece in pieces if piece]

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    def flush() -> None:
        nonlocal current, current_length
        if current:
            chunks.append("".join(current))
            current = []
            current_length = 0

    for piece in pieces:
        if len(piece) > MAX_CHARS:
            flush()
            chunks.extend(_split_recursive(piece, separator_index + 1))
        else:
            if current and current_length + len(piece) > MAX_CHARS:
                flush()
            current.append(piece)
            current_length += len(piece)
    flush()
    return chunks


def _sentence_overlap(previous: str) -> str:
    sentences = [item for item in SENTENCE.findall(previous) if item]
    if not sentences:
        return ""
    chosen: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        if not sentence.rstrip().endswith(tuple(SENTENCE_END)):
            break
        if total + len(sentence) > MAX_OVERLAP:
            break
        chosen.append(sentence)
        total += len(sentence)
    return "".join(reversed(chosen))
