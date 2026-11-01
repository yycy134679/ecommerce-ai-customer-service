from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
SKIP_PREFIXES = ("http://", "https://", "mailto:", "tel:", "data:", "#")
SKIP_DIRS = {".scratch", ".venv", "node_modules"}
UNTRACKED_ROOTS = {"data", ".scratch"}


def markdown_files() -> list[Path]:
    result = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    paths = [ROOT / line for line in result.stdout.split("\0") if line]
    result_paths: list[Path] = []
    for path in paths:
        if SKIP_DIRS.intersection(path.parts):
            continue
        # 已删除但尚未提交的文档仍出现在索引里，指向它的链接由引用方报出。
        if not path.exists():
            continue
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "dev-notes" and path.name != "status.md":
            continue
        result_paths.append(path)
    return result_paths


def links(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    tokens = MarkdownIt().parse(text)
    result: list[tuple[int, str]] = []
    for token in tokens:
        if token.type != "inline":
            continue
        for child in token.children or []:
            if child.type == "link_open":
                href = child.attrs.get("href")
                if isinstance(href, str):
                    result.append((token.map[0] + 1 if token.map else 0, href))
    return result


def missing_links() -> list[str]:
    failures: list[str] = []
    for path in markdown_files():
        for line, href in links(path):
            if not href or href.startswith(SKIP_PREFIXES):
                continue
            target = unquote(href.split("#", 1)[0].split("?", 1)[0])
            if not target:
                continue
            resolved = ROOT / target.lstrip("/") if target.startswith("/") else path.parent / target
            if not resolved.resolve().is_relative_to(ROOT):
                failures.append(f"{path.relative_to(ROOT)}:{line}: 链接指向仓库外部：{href}")
                continue
            relative = resolved.resolve().relative_to(ROOT)
            if relative.parts and relative.parts[0] in UNTRACKED_ROOTS:
                failures.append(f"{path.relative_to(ROOT)}:{line}: 链接指向未纳入版本库的目录：{href}")
            elif not resolved.exists():
                failures.append(f"{path.relative_to(ROOT)}:{line}: 链接目标不存在：{href}")
    return failures


def main() -> None:
    failures = missing_links()
    for failure in failures:
        print(failure)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
