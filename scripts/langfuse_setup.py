"""首次生成本机 Langfuse 凭证；已有文件保持不变。"""

import os
import secrets
from pathlib import Path


def main():
    target = Path(".env.langfuse")
    if target.exists():
        print("沿用已有 .env.langfuse")
        return
    token = lambda: secrets.token_hex(24)
    pg, redis, click, minio = token(), token(), token(), token()
    values = {
        "LF_NEXTAUTH_SECRET": token(),
        "LF_SALT": token(),
        "LF_ENCRYPTION_KEY": secrets.token_hex(32),
        "LF_POSTGRES_PASSWORD": pg,
        "LF_DATABASE_URL": f"postgresql://postgres:{pg}@postgres:5432/postgres",
        "LF_REDIS_AUTH": redis,
        "LF_CLICKHOUSE_PASSWORD": click,
        "LF_MINIO_ROOT_PASSWORD": minio,
        "LF_LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY": minio,
        "LF_LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY": minio,
        "LF_LANGFUSE_S3_BATCH_EXPORT_SECRET_ACCESS_KEY": minio,
        "LF_LANGFUSE_INIT_ORG_ID": "mewhelp",
        "LF_LANGFUSE_INIT_ORG_NAME": "MewHelp",
        "LF_LANGFUSE_INIT_PROJECT_ID": "mewhelp-ch09",
        "LF_LANGFUSE_INIT_PROJECT_NAME": "MewHelp 客服",
        "LF_LANGFUSE_INIT_PROJECT_PUBLIC_KEY": "pk-lf-" + token(),
        "LF_LANGFUSE_INIT_PROJECT_SECRET_KEY": "sk-lf-" + token(),
        "LF_LANGFUSE_INIT_USER_EMAIL": "admin@mewhelp.local",
        "LF_LANGFUSE_INIT_USER_NAME": "MewHelp管理员",
        "LF_LANGFUSE_INIT_USER_PASSWORD": token(),
    }
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(
            "\n".join(f"{key}={value}" for key, value in values.items()) + "\n"
        )
    print("已创建 .env.langfuse（仅当前用户可读，未加入Git）")


if __name__ == "__main__":
    main()
