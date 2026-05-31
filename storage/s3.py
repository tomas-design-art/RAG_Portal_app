"""
storage/s3.py — S3 互換オブジェクトストレージ クライアント。
MinIO（dev） / AWS S3 / Azure Blob（S3 互換ゲートウェイ）に対応。
"""
from __future__ import annotations

import logging
from typing import BinaryIO, Optional

import boto3
from botocore.client import Config

from db.config import (
    S3_ACCESS_KEY,
    S3_BUCKET_ANALYSIS,
    S3_BUCKET_CORPUS,
    S3_ENDPOINT_URL,
    S3_REGION,
    S3_SECRET_KEY,
)

logger = logging.getLogger("storage.s3")


def _client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        region_name=S3_REGION,
        config=Config(signature_version="s3v4"),
    )


def upload_corpus(key: str, body: bytes | BinaryIO, content_type: str | None = None) -> str:
    extra = {"ContentType": content_type} if content_type else {}
    _client().put_object(Bucket=S3_BUCKET_CORPUS, Key=key, Body=body, **extra)
    return f"s3://{S3_BUCKET_CORPUS}/{key}"


def upload_analysis(key: str, body: bytes | BinaryIO, content_type: str | None = None) -> str:
    extra = {"ContentType": content_type} if content_type else {}
    _client().put_object(Bucket=S3_BUCKET_ANALYSIS, Key=key, Body=body, **extra)
    return f"s3://{S3_BUCKET_ANALYSIS}/{key}"


def presign_corpus_put(key: str, expires_in: int = 900) -> str:
    return _client().generate_presigned_url(
        "put_object", Params={"Bucket": S3_BUCKET_CORPUS, "Key": key}, ExpiresIn=expires_in
    )


def presign_analysis_put(key: str, expires_in: int = 900) -> str:
    return _client().generate_presigned_url(
        "put_object", Params={"Bucket": S3_BUCKET_ANALYSIS, "Key": key}, ExpiresIn=expires_in
    )


def download_bytes(bucket: str, key: str) -> bytes:
    obj = _client().get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()


def delete_object(bucket: str, key: str) -> None:
    _client().delete_object(Bucket=bucket, Key=key)
