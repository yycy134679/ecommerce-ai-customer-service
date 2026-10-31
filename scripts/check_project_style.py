from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS = ("app", "scripts", "tests")


def python_files(paths: list[str]) -> list[Path]:
    result: list[Path] = []
    for value in paths or DEFAULT_PATHS:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        if path.is_file():
            if path.suffix == ".py":
                result.append(path)
            continue
        result.extend(sorted(path.rglob("*.py")))
    return [path for path in result if "__pycache__" not in path.parts]


def try_except_import(node: ast.Try | ast.TryStar) -> bool:
    return bool(node.body) and all(
        isinstance(item, (ast.Import, ast.ImportFrom)) for item in node.body
    )


def check_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    failures: list[str] = []
    if text.startswith("#!"):
        failures.append(f"{path.relative_to(ROOT)}:1: 不允许 shebang")
    tree = ast.parse(text, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Try, ast.TryStar)) and try_except_import(node):
            failures.append(
                f"{path.relative_to(ROOT)}:{node.lineno}: 不允许 try-except 导入"
            )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="检查项目特有的 Python 风格规则")
    parser.add_argument("paths", nargs="*", help="要检查的文件或目录，默认 app scripts tests")
    args = parser.parse_args()
    failures: list[str] = []
    for path in python_files(args.paths):
        failures.extend(check_file(path))
    for failure in failures:
        print(failure)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
