"""Async ComfyUI client supporting /object_info probing, image upload, scoped cancel, and WS progress."""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
import websockets
from PIL import Image

from .config import DEFAULT_COMFY_PROBE_URLS

ProgressCallback = Callable[[dict[str, Any]], None]
PromptSubmittedCallback = Callable[[str], None]

_INSPECTED_NODES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "LoraLoaderModelOnly",
    "TextEncodeQwenImage21",
    "QwenImage21Cache",
)


def _normalize_image_bytes_to_rgb_png(source: Path | bytes) -> bytes:
    """Convert any image mode (L, RGBA, P, CMYK) into a clean RGB PNG for ComfyUI."""
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with Image.open(stream) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


def _http_to_ws(base_url: str, client_id: str) -> str:
    parsed = urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return f"{scheme}://{parsed.netloc}/ws?clientId={client_id}"


def _queue_contains_prompt(items: Any, prompt_id: str) -> bool:
    if not isinstance(items, list):
        return False
    for entry in items:
        if isinstance(entry, list) and len(entry) >= 2 and str(entry[1]) == prompt_id:
            return True
        if isinstance(entry, dict) and str(entry.get("prompt_id") or "") == prompt_id:
            return True
    return False


class ComfyUIClient:
    def __init__(self, base_url: str = "", timeout_seconds: int = 600) -> None:
        self.configured_url = base_url.strip().rstrip("/") if base_url else ""
        self.timeout_seconds = timeout_seconds

    async def probe(self) -> dict[str, Any]:
        """Find a live ComfyUI server and inspect available NoctQ_V4 runtime nodes & weights."""
        candidates = [self.configured_url] if self.configured_url else list(DEFAULT_COMFY_PROBE_URLS)
        errors: list[str] = []
        async with httpx.AsyncClient(timeout=httpx.Timeout(6.0)) as client:
            for url in candidates:
                try:
                    stats_resp = await client.get(f"{url}/system_stats")
                    if stats_resp.status_code != 200:
                        errors.append(f"{url}: HTTP {stats_resp.status_code}")
                        continue
                    stats = stats_resp.json()
                    object_info: dict[str, Any] = {}
                    for node_name in _INSPECTED_NODES:
                        try:
                            info_resp = await client.get(f"{url}/object_info/{node_name}")
                            if info_resp.status_code == 200:
                                data = info_resp.json()
                                if node_name in data:
                                    object_info[node_name] = data[node_name]
                        except Exception:
                            continue

                    def _opts(node: str, inp: str) -> list[str]:
                        spec = object_info.get(node, {}).get("input", {}).get("required", {}).get(inp)
                        return [str(x) for x in spec[0]] if (isinstance(spec, list) and spec and isinstance(spec[0], list)) else []

                    return {
                        "ok": True,
                        "url": url,
                        "version": stats.get("system", {}).get("comfyui_version", "unknown"),
                        "has_qwen21_node": "TextEncodeQwenImage21" in object_info,
                        "has_qwen21_cache": "QwenImage21Cache" in object_info,
                        "has_edit_plus_node": "TextEncodeQwenImageEditPlus" in object_info,
                        "unets": _opts("UNETLoader", "unet_name"),
                        "clips": _opts("CLIPLoader", "clip_name"),
                        "vaes": _opts("VAELoader", "vae_name"),
                        "loras": _opts("LoraLoaderModelOnly", "lora_name"),
                        "object_info": object_info,
                        "error": None,
                    }
                except Exception as exc:
                    errors.append(f"{url}: {exc}")

        return {
            "ok": False,
            "url": self.configured_url,
            "version": "",
            "has_qwen21_node": False,
            "has_qwen21_cache": False,
            "has_edit_plus_node": False,
            "unets": [],
            "clips": [],
            "vaes": [],
            "loras": [],
            "object_info": {},
            "error": "; ".join(errors) if errors else "No ComfyUI server reachable.",
        }

    async def upload_image(self, base_url: str, source: Path | bytes, filename: str) -> str:
        """Upload an image normalized as RGB PNG into ComfyUI's input directory."""
        png_bytes = _normalize_image_bytes_to_rgb_png(source)
        safe_name = f"{Path(filename).stem}.png"
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
            resp = await client.post(
                f"{base_url}/upload/image",
                files={"image": (safe_name, png_bytes, "image/png")},
                data={"overwrite": "true", "type": "input"},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"ComfyUI image upload failed (HTTP {resp.status_code}): {resp.text[:300]}")
            data = resp.json()
            subfolder = data.get("subfolder", "").strip("/")
            name = data["name"]
            return f"{subfolder}/{name}" if subfolder else name

    async def interrupt(self, base_url: str, prompt_id: str | None = None) -> bool:
        """Cancel a specific ComfyUI prompt when possible, avoiding interrupting unrelated jobs."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                if prompt_id:
                    q_resp = await client.get(f"{base_url}/queue")
                    if q_resp.status_code != 200:
                        return False
                    q_data = q_resp.json()
                    if _queue_contains_prompt(q_data.get("queue_pending"), prompt_id):
                        del_resp = await client.post(f"{base_url}/queue", json={"delete": [prompt_id]})
                        return del_resp.status_code == 200
                    if _queue_contains_prompt(q_data.get("queue_running"), prompt_id):
                        int_resp = await client.post(f"{base_url}/interrupt")
                        return int_resp.status_code == 200
                    # Prompt is neither pending nor running under us — never hit global /interrupt!
                    return False
                resp = await client.post(f"{base_url}/interrupt")
                return resp.status_code == 200
        except Exception:
            return False

    async def free_vram(self, base_url: str) -> bool:
        """Unload all loaded models and clear execution cache in ComfyUI."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
                resp = await client.post(
                    f"{base_url}/free",
                    json={"unload_models": True, "free_memory": True},
                )
                if resp.status_code != 200:
                    return False
                try:
                    q_resp = await client.get(f"{base_url}/queue", timeout=3.0)
                    if q_resp.status_code == 200:
                        q_data = q_resp.json()
                        if q_data.get("queue_running"):
                            return False
                except Exception:
                    pass
                return True
        except Exception:
            return False

    async def execute_workflow(
        self,
        base_url: str,
        workflow: dict[str, Any],
        on_progress: ProgressCallback | None = None,
        cancel_event: asyncio.Event | None = None,
        on_prompt_submitted: PromptSubmittedCallback | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Submit workflow, monitor WS progress until done, and return the output image bytes."""
        client_id = uuid.uuid4().hex
        ws_url = _http_to_ws(base_url, client_id)

        ws_disconnected = False
        prompt_id = ""
        try:
            async with websockets.connect(ws_url, open_timeout=10.0, max_size=16 * 1024 * 1024) as ws:
                async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
                    submit = await client.post(
                        f"{base_url}/prompt",
                        json={"prompt": workflow, "client_id": client_id},
                    )
                    if submit.status_code >= 400:
                        raise RuntimeError(
                            f"ComfyUI /prompt rejected workflow (HTTP {submit.status_code}): {submit.text[:600]}"
                        )
                    sub_data = submit.json()
                    prompt_id = str(sub_data.get("prompt_id") or "")
                    if not prompt_id:
                        raise RuntimeError(f"ComfyUI did not return prompt_id: {sub_data}")
                    if on_prompt_submitted:
                        on_prompt_submitted(prompt_id)

                deadline = asyncio.get_running_loop().time() + self.timeout_seconds
                finished = False
                while not finished:
                    if cancel_event and cancel_event.is_set():
                        await self.interrupt(base_url, prompt_id=prompt_id)
                        raise asyncio.CancelledError("ComfyUI render cancelled by user.")
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        await self.interrupt(base_url, prompt_id=prompt_id)
                        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {self.timeout_seconds}s.")

                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=min(1.0, remaining))
                    except asyncio.TimeoutError:
                        continue
                    except (websockets.exceptions.ConnectionClosed, OSError):
                        ws_disconnected = True
                        break

                    if not isinstance(raw, str):
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    mtype = msg.get("type")
                    mdata = msg.get("data") or {}
                    if mdata.get("prompt_id") and mdata.get("prompt_id") != prompt_id:
                        continue

                    if mtype == "progress" and on_progress:
                        on_progress(
                            {
                                "event": "step",
                                "node": mdata.get("node"),
                                "value": mdata.get("value", 0),
                                "max": mdata.get("max", 0),
                            }
                        )
                    elif mtype == "executing":
                        node_id = mdata.get("node")
                        if node_id is None:
                            finished = True
                        elif on_progress:
                            on_progress({"event": "node", "node": node_id})
                    elif mtype == "execution_error":
                        raise RuntimeError(
                            f"ComfyUI execution error in node {mdata.get('node_type')}: "
                            f"{mdata.get('exception_message', 'unknown error')}"
                        )
                    elif mtype == "execution_interrupted":
                        raise asyncio.CancelledError("ComfyUI execution was interrupted.")

            if ws_disconnected:
                async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            await self.interrupt(base_url, prompt_id=prompt_id)
                            raise asyncio.CancelledError("ComfyUI render cancelled by user.")
                        remaining = deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            await self.interrupt(base_url, prompt_id=prompt_id)
                            raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after WS disconnect.")
                        try:
                            poll = await client.get(f"{base_url}/history/{prompt_id}")
                            if poll.status_code == 200:
                                pdata = poll.json()
                                if prompt_id in pdata:
                                    status_info = (pdata[prompt_id].get("status") or {})
                                    if status_info.get("status_str") == "error":
                                        raise RuntimeError(f"ComfyUI execution error for {prompt_id}: {status_info}")
                                    break
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(min(2.0, max(0.2, remaining)))

            async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
                hist_resp = await client.get(f"{base_url}/history/{prompt_id}")
                hist_resp.raise_for_status()
                history = hist_resp.json().get(prompt_id, {})
                outputs = history.get("outputs", {})
                chosen_image: dict[str, Any] | None = None
                for node_out in outputs.values():
                    imgs = node_out.get("images") or []
                    if imgs:
                        chosen_image = imgs[0]
                        break
                if not chosen_image:
                    raise RuntimeError(f"ComfyUI prompt {prompt_id} finished with no image outputs.")

                view_resp = await client.get(
                    f"{base_url}/view",
                    params={
                        "filename": chosen_image["filename"],
                        "subfolder": chosen_image.get("subfolder", ""),
                        "type": chosen_image.get("type", "output"),
                    },
                )
                view_resp.raise_for_status()
                return view_resp.content, {"prompt_id": prompt_id, "output_meta": chosen_image}
        finally:
            if on_prompt_submitted and prompt_id:
                on_prompt_submitted("")
