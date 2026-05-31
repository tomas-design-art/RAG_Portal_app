"""
api/otel.py — OpenTelemetry セットアップ（任意・本番向け）
=========================================================
環境変数:
    OTEL_ENABLED=true            — 有効化
    OTEL_EXPORTER_OTLP_ENDPOINT  — 例: http://otel-collector:4318
    OTEL_SERVICE_NAME            — 例: portal-api

依存（pip）:
    opentelemetry-api opentelemetry-sdk
    opentelemetry-exporter-otlp-proto-http
    opentelemetry-instrumentation-fastapi
これらは requirements_otel.txt に分離（本体には含めない）。
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("otel")


def setup_otel(app) -> bool:
    """OpenTelemetry を FastAPI に適用する。失敗時は False。"""
    if os.getenv("OTEL_ENABLED", "false").lower() not in {"1", "true", "yes"}:
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        resource = Resource.create(
            {"service.name": os.getenv("OTEL_SERVICE_NAME", "portal-api")}
        )
        provider = TracerProvider(resource=resource)
        endpoint = os.getenv(
            "OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318"
        )
        exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor.instrument_app(app)
        logger.info(f"OpenTelemetry initialised endpoint={endpoint}")
        return True
    except Exception as e:
        logger.warning(f"OpenTelemetry setup skipped: {e}")
        return False
