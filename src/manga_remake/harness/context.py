"""Reactive context manager with multimodal image pruning, compaction, and JSONL traces."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..llm_client import LocalVLMClient


class ContextManager:
    """Manages bounded working context and persistent JSONL execution traces."""

    def __init__(
        self,
        system_prompt: str,
        *,
        max_active_images: int = 2,
        compact_threshold_chars: int = 28000,
        keep_recent_messages: int = 8,
    ) -> None:
        self.system_prompt = system_prompt
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self.max_active_images = max(1, max_active_images)
        self.compact_threshold_chars = max(4000, compact_threshold_chars)
        self.keep_recent_messages = max(4, keep_recent_messages)
        self.compactions: int = 0

    def append(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    def prune_old_images(self) -> int:
        """Retain only the newest max_active_images inline image_url parts to bound KV-cache."""
        seen = 0
        pruned = 0
        for msg in reversed(self.messages):
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            new_parts: list[Any] = []
            changed = False
            for part in reversed(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    if seen < self.max_active_images:
                        seen += 1
                        new_parts.append(part)
                    else:
                        new_parts.append(
                            {
                                "type": "text",
                                "text": "[Older visual inspection image pruned from context to preserve budget]",
                            }
                        )
                        pruned += 1
                        changed = True
                else:
                    new_parts.append(part)
            if changed:
                msg["content"] = list(reversed(new_parts))
        return pruned

    def estimate_chars(self) -> int:
        """Estimate textual context size (excluding base64 image payloads)."""
        total = 0
        for msg in self.messages:
            content = msg.get("content")
            if isinstance(content, str):
                total += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            total += len(str(part.get("text", "")))
                        elif part.get("type") == "image_url":
                            total += 2000
            for tc in msg.get("tool_calls") or []:
                total += len(json.dumps(tc, ensure_ascii=False))
        return total

    def estimate_tokens(self, image_token_budget: int = 512) -> int:
        """Estimate token usage across text and inline multimodal image parts."""
        text_chars = 0
        images = 0
        for msg in self.messages:
            content = msg.get("content")
            if isinstance(content, str):
                text_chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            text_chars += len(str(part.get("text", "")))
                        elif part.get("type") == "image_url":
                            images += 1
            for tc in msg.get("tool_calls") or []:
                text_chars += len(json.dumps(tc, ensure_ascii=False))
        # Conservative ~2.5 chars/token heuristic covering mixed CJK + English JSON.
        return int(text_chars / 2.5) + images * max(128, image_token_budget)

    def _safe_tail_start(self) -> int:
        """Find a tail cut index that never splits an assistant tool_calls message from its tool results."""
        n = len(self.messages)
        target = max(1, n - self.keep_recent_messages)
        while target < n and self.messages[target].get("role") == "tool":
            target += 1
        while target > 1 and target < n and self.messages[target - 1].get("tool_calls"):
            target -= 1
        return target

    async def compact_if_needed(
        self,
        vlm: LocalVLMClient,
        memory_snapshot: str = "",
    ) -> bool:
        """Compact older working history into a concise summary when over character budget."""
        if self.estimate_chars() <= self.compact_threshold_chars:
            return False
        if len(self.messages) <= self.keep_recent_messages + 2:
            return False

        tail_start = self._safe_tail_start()
        if tail_start <= 2:
            return False

        middle = self.messages[1:tail_start]
        tail = self.messages[tail_start:]

        digest_lines: list[str] = []
        for msg in middle:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(p.get("text", ""))
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            snippet = str(content).replace("\n", " ")[:400]
            tcs = msg.get("tool_calls") or []
            if tcs:
                names = ", ".join(
                    str((tc.get("function") or {}).get("name") or "") for tc in tcs
                )
                digest_lines.append(f"{role} [called: {names}] {snippet}")
            else:
                digest_lines.append(f"{role}: {snippet}")

        raw_digest = "\n".join(digest_lines)
        summary_text = ""
        try:
            resp = await vlm.chat_json(
                [
                    {
                        "role": "system",
                        "content": (
                            "Summarize the agent's completed actions, tool outcomes, verified pages, "
                            "and pending tasks into a concise JSON object: {\"summary\": \"...\"}."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Durable memory snapshot:\n{memory_snapshot[:1200]}\n\n"
                            f"Conversation slice to compact:\n{raw_digest[:8000]}"
                        ),
                    },
                ],
                max_tokens=1536,
                temperature=0.1,
            )
            summary_text = str(resp.get("summary", "")).strip()
        except Exception:
            summary_text = ""

        if not summary_text:
            summary_text = raw_digest[:1800]

        compacted_msg = {
            "role": "user",
            "content": f"[Compacted Working Memory #{self.compactions + 1}]\n{summary_text}",
        }
        self.messages = [self.messages[0], compacted_msg] + tail
        self.compactions += 1
        return True

    @staticmethod
    def append_trace(trace_path: Path, event: dict[str, Any]) -> None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": round(time.time(), 3), **event}
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
