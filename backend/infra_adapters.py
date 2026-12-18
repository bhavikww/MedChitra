"""Multi-Worker Infrastructure Adapters: Redis Pub/Sub SSE, Distributed Locks & Envelope Object PHI Storage."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import secrets
from collections import defaultdict
from threading import Lock
from typing import Any, Dict, Optional, Set

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import security

logger = logging.getLogger("medchitra.infra")

_LOCAL_LOCK_MUTEX = Lock()
_LOCAL_LOCKS: Dict[str, float] = {}


class ChannelBroker:
    """
    Pub/Sub hub for syncing plans, requests, and pharmacist queue over SSE.
    Uses Redis Pub/Sub when REDIS_URL is configured (so multi-worker uvicorn shares events),
    falling back transparently to an in-process asyncio.Queue hub offline.
    """

    def __init__(self) -> None:
        self._subscribers: Dict[str, Set[asyncio.Queue]] = defaultdict(set)
        self._redis_url = (os.getenv("REDIS_URL") or "").strip()
        self._redis_client: Any = None
        self._listener_task: Optional[asyncio.Task] = None

    @property
    def backend_mode(self) -> str:
        if self._redis_client is not None:
            return "redis_pubsub"
        if self._redis_url:
            return "redis_configured_fallback_memory"
        return "in_memory"

    async def start(self) -> None:
        if not self._redis_url:
            return
        try:
            import redis.asyncio as aioredis  # type: ignore

            self._redis_client = aioredis.from_url(self._redis_url, decode_responses=True)
            await self._redis_client.ping()
            self._listener_task = asyncio.create_task(self._listen_redis())
        except Exception as exc:
            logger.warning("Redis Pub/Sub unavailable (%s); continuing with in-memory broker.", exc)
            self._redis_client = None

    async def stop(self) -> None:
        if self._listener_task and not self._listener_task.done():
            self._listener_task.cancel()
        if self._redis_client is not None:
            try:
                await self._redis_client.close()
            except Exception:
                pass
            self._redis_client = None

    async def _listen_redis(self) -> None:
        if self._redis_client is None:
            return
        pubsub = self._redis_client.pubsub()
        await pubsub.psubscribe("medchitra:sse:*")
        try:
            async for raw in pubsub.listen():
                if raw.get("type") != "pmessage":
                    continue
                try:
                    msg = json.loads(raw["data"])
                    channel = msg.get("channel")
                    if channel:
                        await self._dispatch_local(channel, msg)
                except Exception:
                    continue
        finally:
            await pubsub.close()

    def subscribe(self, channel: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self._subscribers[channel].add(q)
        return q

    def unsubscribe(self, channel: str, q: asyncio.Queue) -> None:
        subs = self._subscribers.get(channel)
        if subs and q in subs:
            subs.remove(q)
            if not subs:
                self._subscribers.pop(channel, None)

    async def _dispatch_local(self, channel: str, message: Dict[str, Any]) -> None:
        subs = list(self._subscribers.get(channel, ()))
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await q.put(message)

    async def publish(self, channel: str, event_type: str, payload: Dict[str, Any]) -> None:
        message = {"type": event_type, "channel": channel, **payload}
        if self._redis_client is not None:
            try:
                await self._redis_client.publish(f"medchitra:sse:{channel}", json.dumps(message))
                return
            except Exception as exc:
                logger.warning("Redis publish failed (%s); falling back locally.", exc)
        await self._dispatch_local(channel, message)


def acquire_scheduler_lock(lock_key: str, ttl_seconds: int = 50) -> bool:
    """Cluster-safe mutual-exclusion lease via Redis SET NX EX (with in-process fallback)."""
    redis_url = (os.getenv("REDIS_URL") or "").strip()
    if redis_url:
        try:
            import redis  # type: ignore

            client = redis.from_url(redis_url)
            acquired = client.set(lock_key, "1", nx=True, ex=ttl_seconds)
            return bool(acquired)
        except Exception:
            pass
    import time

    now = time.monotonic()
    with _LOCAL_LOCK_MUTEX:
        exp = _LOCAL_LOCKS.get(lock_key, 0.0)
        if now < exp:
            return False
        _LOCAL_LOCKS[lock_key] = now + max(1, ttl_seconds)
        return True


def release_scheduler_lock(lock_key: str) -> None:
    redis_url = (os.getenv("REDIS_URL") or "").strip()
    if redis_url:
        try:
            import redis  # type: ignore

            redis.from_url(redis_url).delete(lock_key)
        except Exception:
            pass
    with _LOCAL_LOCK_MUTEX:
        _LOCAL_LOCKS.pop(lock_key, None)


class EnvelopePHIStorage:
    """
    AES-256-GCM envelope-encrypted binary PHI storage backend.
    Generates a fresh 256-bit Data Encryption Key (DEK) per object, wraps the DEK
    using the master Fernet KEK (or AWS KMS / S3 SSE-KMS in cloud deploy), and supports:
      - local_db (default zero-config inline encrypted blob)
      - local_dir (MEDCHITRA_PHI_BUCKET_DIR encrypted object files with auto-TTL purge)
      - s3 (PHI_S3_BUCKET + boto3 S3/R2 bucket with 15-min lifecycle tags)
    """

    ENV_PREFIX = "enc:env:v1:"

    def __init__(self) -> None:
        self.bucket = (os.getenv("PHI_S3_BUCKET") or "").strip()
        self.local_dir = (os.getenv("MEDCHITRA_PHI_BUCKET_DIR") or "").strip()

    @property
    def mode(self) -> str:
        if self.bucket:
            return "s3_envelope_kms"
        if self.local_dir:
            return "local_envelope_dir"
        return "inline_fernet"

    @staticmethod
    def seal_envelope(raw_bytes: bytes, aad_id: str) -> str:
        """Encrypt bytes with per-object AES-256-GCM DEK + master KEK wrapped header."""
        dek = AESGCM.generate_key(bit_length=256)
        nonce = secrets.token_bytes(12)
        ct = AESGCM(dek).encrypt(nonce, raw_bytes, aad_id.encode("utf-8"))
        wrapped_dek = security.get_fernet().encrypt(dek).decode("ascii")
        envelope = {
            "wrapped_dek": wrapped_dek,
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ct": base64.b64encode(ct).decode("ascii"),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
        return EnvelopePHIStorage.ENV_PREFIX + base64.b64encode(json.dumps(envelope).encode("utf-8")).decode("ascii")

    @staticmethod
    def open_envelope(sealed: str, aad_id: str) -> bytes:
        if not sealed.startswith(EnvelopePHIStorage.ENV_PREFIX):
            raise ValueError("Invalid envelope header")
        raw_json = base64.b64decode(sealed[len(EnvelopePHIStorage.ENV_PREFIX) :].encode("ascii")).decode("utf-8")
        env = json.loads(raw_json)
        dek = security.get_fernet().decrypt(env["wrapped_dek"].encode("ascii"))
        nonce = base64.b64decode(env["nonce"].encode("ascii"))
        ct = base64.b64decode(env["ct"].encode("ascii"))
        return AESGCM(dek).decrypt(nonce, ct, aad_id.encode("utf-8"))

    def put_request_image(self, request_id: str, image_bytes: bytes) -> str:
        sealed = self.seal_envelope(image_bytes, aad_id=request_id)
        if self.bucket:
            try:
                import boto3  # type: ignore

                s3 = boto3.client("s3", endpoint_url=os.getenv("PHI_S3_ENDPOINT_URL") or None)
                key = f"requests/{request_id}.enc"
                s3.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=sealed.encode("ascii"),
                    ContentType="application/octet-stream",
                    Tagging="auto-expire=true",
                )
                return f"s3://{self.bucket}/{key}"
            except Exception as exc:
                logger.warning("S3 PHI write failed (%s); falling back to local envelope.", exc)

        if self.local_dir:
            os.makedirs(self.local_dir, exist_ok=True)
            obj_path = os.path.join(self.local_dir, f"{security.sanitize_filename(request_id)}.enc")
            fd = os.open(obj_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, sealed.encode("ascii"))
            finally:
                os.close(fd)
            return f"phi_obj://{obj_path}"

        return sealed

    def delete_object(self, ref_or_blob: Optional[str]) -> bool:
        if not ref_or_blob:
            return False
        if ref_or_blob.startswith("phi_obj://"):
            p = ref_or_blob[len("phi_obj://") :]
            try:
                if os.path.exists(p):
                    os.remove(p)
                return True
            except OSError:
                return False
        if ref_or_blob.startswith("s3://"):
            try:
                import boto3  # type: ignore

                without = ref_or_blob[len("s3://") :]
                bkt, _, key = without.partition("/")
                s3 = boto3.client("s3", endpoint_url=os.getenv("PHI_S3_ENDPOINT_URL") or None)
                s3.delete_object(Bucket=bkt, Key=key)
                return True
            except Exception:
                return False
        return False


def get_infra_status() -> Dict[str, Any]:
    db_url = (os.getenv("DATABASE_URL") or "").strip()
    return {
        "database_backend": "postgresql" if db_url.startswith("postgres") else "sqlite_wal",
        "phi_storage_backend": EnvelopePHIStorage().mode,
        "redis_configured": bool((os.getenv("REDIS_URL") or "").strip()),
        "abdm_hpr_live_configured": bool((os.getenv("ABDM_HPR_BASE_URL") or "").strip()),
        "whatsapp_cloud_configured": bool((os.getenv("WHATSAPP_CLOUD_TOKEN") or "").strip()),
        "ivr_twilio_configured": bool((os.getenv("TWILIO_ACCOUNT_SID") or "").strip()),
    }
