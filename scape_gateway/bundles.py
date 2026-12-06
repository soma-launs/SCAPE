"""Where per-session world bundles live until the pod downloads them.

S3 in deployment (durable, and the session's exact inputs stay auditable
after the pod is gone); a local directory for development and tests.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Protocol

_SAFE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")


class BundleStore(Protocol):
    async def put(self, session_id: str, data: bytes) -> str: ...

    async def get(self, key: str) -> bytes: ...


def _check(session_id: str) -> str:
    if not _SAFE.match(session_id):
        raise ValueError("unsafe session id for bundle key")
    return session_id


class LocalBundleStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    async def put(self, session_id: str, data: bytes) -> str:
        key = f"sessions/{_check(session_id)}/bundle.tar.gz"
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_bytes, data)
        return key

    async def get(self, key: str) -> bytes:
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("bundle key escapes the store")
        return await asyncio.to_thread(path.read_bytes)

    async def put_recording(self, recording_id: str, data: bytes) -> str:
        key = f"recordings/{_check(recording_id)}.mp4"
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_bytes, data)
        return key

    async def recording_url(self, key: str) -> str | None:
        return None  # served by the gateway itself (see app.recording_video)

    async def delete_recording(self, key: str) -> None:
        path = (self.root / key).resolve()
        if self.root.resolve() in path.parents:
            await asyncio.to_thread(path.unlink, True)


class S3BundleStore:
    def __init__(self, bucket: str, *, prefix: str = "scape-gateway", region: str | None = None, client=None):
        if client is None:
            import boto3

            client = boto3.client("s3", region_name=region)
        self.client = client
        self.bucket = bucket
        self.prefix = prefix.strip("/")

    async def put(self, session_id: str, data: bytes) -> str:
        key = f"{self.prefix}/sessions/{_check(session_id)}/bundle.tar.gz"
        await asyncio.to_thread(
            self.client.put_object,
            Bucket=self.bucket,
            Key=key,
            Body=data,
            ContentType="application/gzip",
            ServerSideEncryption="AES256",
        )
        return key

    async def get(self, key: str) -> bytes:
        response = await asyncio.to_thread(self.client.get_object, Bucket=self.bucket, Key=key)
        return await asyncio.to_thread(response["Body"].read)

    # Play recordings live outside sessions/ so the 30-day bundle expiry
    # does not remove them.
    async def put_recording(self, recording_id: str, data: bytes) -> str:
        key = f"{self.prefix}/recordings/{_check(recording_id)}.mp4"
        await asyncio.to_thread(
            self.client.put_object, Bucket=self.bucket, Key=key, Body=data,
            ContentType="video/mp4", ServerSideEncryption="AES256")
        return key

    async def recording_url(self, key: str, expires: int = 3600) -> str | None:
        return await asyncio.to_thread(
            self.client.generate_presigned_url, "get_object",
            Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=expires)

    async def delete_recording(self, key: str) -> None:
        await asyncio.to_thread(self.client.delete_object, Bucket=self.bucket, Key=key)
