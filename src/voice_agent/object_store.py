"""Object storage for tenant documents — MinIO/S3 or local filesystem."""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger

from voice_agent.settings import PROJECT_ROOT


def object_store_root() -> Path:
    raw = (os.getenv("OBJECT_STORE_ROOT") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return PROJECT_ROOT / "data" / "object_store"


def minio_configured() -> bool:
    return bool(
        (os.getenv("MINIO_ENDPOINT") or "").strip()
        and (os.getenv("MINIO_ACCESS_KEY") or "").strip()
        and (os.getenv("MINIO_SECRET_KEY") or "").strip()
    )


def minio_bucket() -> str:
    return (os.getenv("MINIO_BUCKET") or "voice-agent-docs").strip() or "voice-agent-docs"


def _s3_client():
    import boto3
    from botocore.client import Config

    endpoint = (os.getenv("MINIO_ENDPOINT") or "").strip()
    if not endpoint.startswith("http"):
        endpoint = f"http://{endpoint}"
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.getenv("MINIO_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("MINIO_SECRET_KEY"),
        config=Config(signature_version="s3v4"),
        region_name=(os.getenv("MINIO_REGION") or "us-east-1").strip() or "us-east-1",
    )


def ensure_bucket() -> None:
    if not minio_configured():
        object_store_root().mkdir(parents=True, exist_ok=True)
        return
    client = _s3_client()
    bucket = minio_bucket()
    try:
        client.head_bucket(Bucket=bucket)
    except Exception:
        try:
            client.create_bucket(Bucket=bucket)
            logger.info("minio_bucket_created bucket={}", bucket)
        except Exception as exc:  # noqa: BLE001
            logger.warning("minio_bucket_ensure_failed bucket={} err={}", bucket, exc)


def put_bytes(object_key: str, data: bytes, *, content_type: str = "") -> str:
    ensure_bucket()
    if minio_configured():
        extra = {"ContentType": content_type} if content_type else {}
        _s3_client().put_object(
            Bucket=minio_bucket(),
            Key=object_key,
            Body=data,
            **extra,
        )
        return f"s3://{minio_bucket()}/{object_key}"
    path = object_store_root() / object_key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def get_bytes(object_key: str) -> bytes:
    if minio_configured():
        resp = _s3_client().get_object(Bucket=minio_bucket(), Key=object_key)
        return resp["Body"].read()
    path = object_store_root() / object_key
    if not path.is_file():
        raise FileNotFoundError(object_key)
    return path.read_bytes()


def delete_object(object_key: str) -> None:
    if minio_configured():
        try:
            _s3_client().delete_object(Bucket=minio_bucket(), Key=object_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("minio_delete_failed key={} err={}", object_key, exc)
        return
    path = object_store_root() / object_key
    if path.is_file():
        path.unlink()
