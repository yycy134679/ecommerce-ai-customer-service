from .base import Base


def create_all(database) -> None:
    """测试与本地快速开始时直接建表；正式环境使用 Alembic。"""

    Base.metadata.create_all(database.engine)
