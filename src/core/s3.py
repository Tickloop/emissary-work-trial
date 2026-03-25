import io
from typing import BinaryIO

from minio import Minio

from src.core.config import settings


def get_s3_client() -> Minio:
    return Minio(
        settings.s3_endpoint,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        secure=settings.s3_secure,
    )


def _ensure_bucket(client: Minio) -> None:
    if not client.bucket_exists(settings.s3_bucket):
        client.make_bucket(settings.s3_bucket)


def upload_file(key: str, data: BinaryIO, size: int, content_type: str) -> str:
    client = get_s3_client()
    _ensure_bucket(client)
    client.put_object(
        settings.s3_bucket,
        key,
        data,
        size,
        content_type=content_type,
    )
    return key


def download_file(key: str) -> tuple[BinaryIO, int, str]:
    client = get_s3_client()
    response = client.get_object(settings.s3_bucket, key)
    data = io.BytesIO(response.read())
    size = data.getbuffer().nbytes
    content_type = response.headers.get("Content-Type", "application/octet-stream")
    response.close()
    response.release_conn()
    data.seek(0)
    return data, size, content_type


def delete_file(key: str) -> None:
    client = get_s3_client()
    client.remove_object(settings.s3_bucket, key)
