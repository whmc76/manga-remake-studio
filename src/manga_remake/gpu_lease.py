"""Cooperative FIFO GPU lease client compatible with local-inference coordinator."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from typing import Any

import httpx


class GpuLeaseError(RuntimeError):
    """Raised when a GPU lease is denied, expired, lost, or times out waiting."""


class CooperativeGpuLease:
    """Async context manager acquiring a local-inference GPU lease when available.

    Degrades gracefully to a no-op when no local-inference coordinator is running,
    keeping standalone open-source installations zero-config.
    """

    def __init__(
        self,
        coordinator_url: str = "http://127.0.0.1:30500",
        owner: str = "manga-remake-comfy",
        ttl_seconds: int = 90,
        heartbeat_seconds: float = 20.0,
        max_wait_seconds: float = 300.0,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        self.coordinator_url = coordinator_url.rstrip("/")
        self.owner = owner
        self.ttl_seconds = ttl_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.max_wait_seconds = max(1.0, float(max_wait_seconds))
        self.cancel_event = cancel_event
        self.lease_id: str | None = None
        self.status: str = ""
        self.lost: bool = False
        self._heartbeat_task: asyncio.Task | None = None
        self._client: httpx.AsyncClient | None = None

    def ensure_active(self) -> None:
        if self.lost:
            raise GpuLeaseError(f"GPU lease {self.lease_id} lost during execution.")

    async def _coordinator_online(self, client: httpx.AsyncClient) -> bool:
        try:
            resp = await client.get(f"{self.coordinator_url}/health", timeout=2.0)
            if resp.status_code != 200:
                return False
            data = resp.json()
            return isinstance(data, dict) and data.get("service") == "local-inference"
        except Exception:
            return False

    async def _heartbeat_loop(self) -> None:
        assert self._client is not None and self.lease_id is not None
        consecutive_failures = 0
        while True:
            await asyncio.sleep(self.heartbeat_seconds)
            try:
                resp = await self._client.post(
                    f"{self.coordinator_url}/gpu/leases/{self.lease_id}/heartbeat",
                    json={"ttl_seconds": self.ttl_seconds},
                    timeout=5.0,
                )
                if resp.status_code in (404, 410):
                    self.lost = True
                    return
                if resp.status_code >= 400:
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
            except Exception:
                consecutive_failures += 1
            if consecutive_failures >= 3:
                self.lost = True
                return

    async def __aenter__(self) -> "CooperativeGpuLease":
        if os.environ.get("MANGA_REMAKE_SKIP_GPU_LEASE") == "1":
            return self
        client = httpx.AsyncClient(timeout=httpx.Timeout(10.0))
        if not await self._coordinator_online(client):
            await client.aclose()
            return self

        self._client = client
        payload: dict[str, Any] = {
            "owner": self.owner,
            "resource": "gpu",
            "ttl_seconds": self.ttl_seconds,
            "holder_pid": os.getpid(),
        }
        try:
            resp = await client.post(f"{self.coordinator_url}/gpu/leases", json=payload)
            if resp.status_code not in (200, 201, 202):
                raise GpuLeaseError(
                    f"GPU lease request rejected (HTTP {resp.status_code}): {resp.text[:200]}"
                )
            body = resp.json()
            self.lease_id = str(body.get("id") or "")
            status = str(body.get("status") or "").lower()
            if not self.lease_id:
                raise GpuLeaseError("GPU coordinator did not return a lease id.")

            deadline = time.monotonic() + self.max_wait_seconds
            while status == "queued":
                if self.cancel_event and self.cancel_event.is_set():
                    await self._release()
                    raise asyncio.CancelledError("Cancelled while waiting for GPU lease.")
                if time.monotonic() >= deadline:
                    raise GpuLeaseError(
                        f"Timed out waiting for GPU lease {self.lease_id} after {self.max_wait_seconds:.0f}s."
                    )
                await asyncio.sleep(2.0)
                hb = await client.post(
                    f"{self.coordinator_url}/gpu/leases/{self.lease_id}/heartbeat",
                    json={"ttl_seconds": self.ttl_seconds},
                    timeout=5.0,
                )
                if hb.status_code in (404, 410):
                    raise GpuLeaseError(f"GPU lease {self.lease_id} disappeared while queued.")
                poll = await client.get(
                    f"{self.coordinator_url}/gpu/leases/{self.lease_id}",
                    timeout=5.0,
                )
                poll.raise_for_status()
                status = str(poll.json().get("status") or "").lower()

            if status not in ("active", "granted"):
                raise GpuLeaseError(
                    f"GPU lease {self.lease_id} was not granted (status='{status or 'unknown'}')."
                )

            self.status = status
            self.lost = False
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        except Exception:
            await self._release()
            raise
        return self

    async def _release(self) -> None:
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._heartbeat_task
            self._heartbeat_task = None

        if self._client is not None and self.lease_id:
            with contextlib.suppress(Exception):
                await self._client.delete(
                    f"{self.coordinator_url}/gpu/leases/{self.lease_id}",
                    timeout=5.0,
                )
        self.lease_id = None
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aclose()
            self._client = None

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._release()
