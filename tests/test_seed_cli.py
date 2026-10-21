from sqlalchemy import create_engine

from app.db import seed as seed_module
from app.db.base import Base
from app.db.database import Database


def test_seed_cli_only_requires_database_url(tmp_path, monkeypatch, capsys):
    database_url = f"sqlite+pysqlite:///{tmp_path}/seed.sqlite"
    Base.metadata.create_all(create_engine(database_url))
    monkeypatch.setenv("DATABASE_URL", database_url)
    for name in (
        "EMBEDDING_API_KEY",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    seed_module.main()

    output = capsys.readouterr().out
    assert "会话 1 个" in output
    assert "消息 4 条" in output
    counts = seed_module.seed(Database(database_url))
    assert counts == {"conversations": 1, "messages": 4, "tickets": 1}
