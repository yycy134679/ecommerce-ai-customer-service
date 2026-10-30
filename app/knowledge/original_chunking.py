"""原项目 Markdown 切块规则，用于保留同一套知识原文。"""

import re

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]
SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "!", "?", ";", "，", " ", ""]
KEY_TERMS = ("退款", "退货", "时效", "运费", "邮费", "费用", "保修", "赔偿", "期限", "包邮")
SENTENCES = re.compile(r"[^。！？!?…\n]*[。！？!?…\n]|[^。！？!?…\n]+$")
TABLE_SEPARATOR = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")


def _table_parts(text: str) -> list[str] | None:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    index = next((i for i in range(len(lines) - 1)
                  if lines[i].lstrip().startswith("|") and TABLE_SEPARATOR.match(lines[i + 1]) and "-" in lines[i + 1]), None)
    if index is None:
        return None
    preamble, header, separator, rows = lines[:index], lines[index], lines[index + 1], lines[index + 2:]
    if len(rows) <= 10:
        return [text.strip()]
    return ["\n".join([*(preamble if i == 0 else []), header, separator, *rows[i:i + 10]])
            for i in range(0, len(rows), 10)]


def chunks(text: str, content_type: str) -> list[dict]:
    output = []
    sections = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=True).split_text(text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=0, separators=SEPARATORS,
                                               is_separator_regex=False, length_function=len)
    for section in sections:
        path = [section.metadata[k] for k in ("h1", "h2", "h3", "h4") if section.metadata.get(k)]
        title = path[-1] if path else content_type
        category = " / ".join(path[:-1]) if len(path) > 1 else (path[0] if path else content_type)
        body = section.page_content.strip()
        if not body:
            continue
        pieces = _table_parts(body)
        if pieces is None:
            base = splitter.split_text(body)
            pieces = base[:1]
            for index in range(1, len(base)):
                overlap, length = [], 0
                for sentence in reversed(SENTENCES.findall(base[index - 1])):
                    if overlap and length + len(sentence) > 60:
                        break
                    overlap.insert(0, sentence)
                    length += len(sentence)
                pieces.append("".join(overlap) + base[index])
        for piece in pieces:
            output.append({"category": category, "questions": title, "answer": piece,
                           "section_path": " / ".join(path), "content_type": content_type,
                           "is_key_clause": any(term in title + piece[:40] for term in KEY_TERMS)})
    return output
