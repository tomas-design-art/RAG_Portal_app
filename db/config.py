"""
db/config.py — DB / Redis / S3 接続設定。
"""
from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://portal:portal_dev_pw@localhost:5432/portal",
)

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
