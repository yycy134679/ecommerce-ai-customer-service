from scripts import check_project_style


def test_check_file_flags_shebang_and_try_except_import(tmp_path, monkeypatch):
    monkeypatch.setattr(check_project_style, "ROOT", tmp_path)
    path = tmp_path / "bad.py"
    path.write_text(
        "#!/usr/bin/env python\n"
        "try:\n"
        "    import json\n"
        "except ImportError:\n"
        "    json = None\n",
        encoding="utf-8",
    )
    failures = check_project_style.check_file(path)
    assert any("shebang" in failure for failure in failures)
    assert any("try-except 导入" in failure for failure in failures)
