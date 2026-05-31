"""
workers/celery_app.py — Celery アプリ定義。

起動:
    celery -A workers.celery_app worker -l info
"""
from __future__ import annotations

from celery import Celery

from db.config import CELERY_BROKER_URL, CELERY_RESULT_BACKEND

celery_app = Celery(
    "portal",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
    include=["workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    broker_connection_retry_on_startup=True,
)
