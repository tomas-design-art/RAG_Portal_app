"""
db/config.py — DB / Redis / S3 接続設定。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import make_url

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "storage" / "portal_app.db"


def resolve_database_url(raw_url: str | None = None) -> str:
    """環境差分を吸収した SQLAlchemy 用 URL を返す。"""
    value = raw_url
    if value is None:
        value = os.getenv("DATABASE_URL", "")
    value = value.strip()

    if not value:
        return f"sqlite:///{DEFAULT_SQLITE_PATH.resolve().as_posix()}"

    if value.startswith("postgres://"):
        value = f"postgresql://{value[len('postgres://'):]}"

    if value.startswith("postgresql://"):
        value = value.replace("postgresql://", "postgresql+psycopg://", 1)

    return value


DATABASE_URL = resolve_database_url()
DATABASE_DIALECT = make_url(DATABASE_URL).get_backend_name()
DATABASE_IS_SQLITE = DATABASE_DIALECT == "sqlite"
DATABASE_IS_POSTGRES = DATABASE_DIALECT == "postgresql"

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", REDIS_URL)
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", REDIS_URL)

S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "portal")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "portal_dev_pw")
S3_REGION = os.getenv("S3_REGION", "us-east-1")
S3_BUCKET_CORPUS = os.getenv("S3_BUCKET_CORPUS", "portal-corpus")
S3_BUCKET_ANALYSIS = os.getenv("S3_BUCKET_ANALYSIS", "portal-analysis")

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536"))
