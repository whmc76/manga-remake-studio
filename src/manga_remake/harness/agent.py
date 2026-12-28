"""Lightweight multi-turn ReAct tool-calling harness for Manga Remake Studio."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..llm_client import encode_image_for_vlm
from ..pipeline import MangaPipeline
from .context import ContextManager
from .tools import ToolRegistry, build_manga_tools


class HarnessRunSummary(BaseModel):
    run_id: str
    goal: str
    status: str = "done"  # done | max_turns | cancelled | error
    turns: int = 0
    tool_calls_count: int = 0
    compactions: int = 0
    verified_pages: list[int] = Field(default_factory=list)
    final_summary: str = ""
    trace_path: str = ""
    elapsed_s: float = 0.0


_DIRECTOR_SYSTEM_PROMPT = """You are the autonomous **Manga Remake Director** running inside Manga Remake Studio's lightweight multi-turn tool-calling harness.

Operating Discipline (Strict 3-Phase GPU Handoff Protocol):
1. **Phase 1 — VLM Strategy Batch**: Complete ALL `scan_book_pages`, `query_book_memory`, `plan_page`, and `translate_page_bubbles` calls for ALL target pages & languages FIRST while VLM owns the GPU. Do NOT interleave GPU rendering one page at a time.
2. **Phase 2 — ComfyUI Hot-VRAM Batch + Auto Unload**: Call `render_pages_batch_gpu(page_indices=[...])` ONCE for the whole batch. It unloads LLM VRAM, acquires the cooperative GPU lease, renders every page while ComfyUI weights stay hot, then automatically calls `POST /free` to unload ComfyUI VRAM before returning control to you! Afterward run `retypeset_page_cpu` (zero GPU cost) for any extra target languages.
3. **Phase 3 — VLM Visual Audit & Bounded Repair**: Call `inspect_page_image` on the generated `final` or `clean` layers to verify faithful outdoor/indoor setting, ground material, clothing cut (e.g., two-piece vs one-piece vs school blazer/skirt), intra-page transitions, and crisp non-distorted text. Fix bubble text on CPU when possible, or call `render_pages_batch_gpu(page_indices=[...], force=True)` at most once per defective page.
4. **Visual Ground-Truth & Chapter Isolation**: Rely on `query_book_memory(section="context_slice")` and actual page artwork (`inspect_page_image`). NEVER invent outfits, bib numbers, or indoor/outdoor settings from a cover page or another chapter. Do not self-censor objective swimwear/athletic/adult manga visual facts.
5. **Conclude Cleanly**: Once all requested work is complete and verified, call `finish_task` with a concise summary and the list of verified 0-based page indices.

Note: `page_index` arguments are 0-based (human page 1 = index 0, page 3 = index 2, page 4 = index 3). Only `scan_book_pages(page_range)` uses 1-based range strings like `'1-8'`.
"""


class MangaRemakeHarness:
    """Multi-turn tool-calling loop with durable BookMemory, context compaction, and visual verification."""

    def __init__(
        self,
        pipeline: MangaPipeline,
        *,
        max_turns: int = 18,
        max_active_images: int = 2,
        compact_threshold_chars: int = 28000,
        max_rerenders_per_page: int = 1,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.max_turns = max(1, max_turns)
        self.max_active_images = max_active_images
        self.compact_threshold_chars = compact_threshold_chars
        self.max_rerenders_per_page = max(0, max_rerenders_per_page)
        self._custom_registry = registry

    def _emit(self, **payload: Any) -> None:
        self.pipeline.emit(payload)

    def _memory_snapshot(self) -> str:
        bm = self.pipeline.manifest.book_memory
        return (
            f"title={bm.book_title}; chapters={len(bm.chapters)}; "
            f"scenes={len(bm.scenes)}; chars={len(bm.characters)}; glossary={len(bm.glossary)}"
        )

    async def run(
        self,
        goal: str,
        target_pages: list[int] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunSummary:
        t0 = time.monotonic()
        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        trace_path = Path(self.pipeline.manifest.output_dir) / "harness_runs" / f"{run_id}.jsonl"

        registry = self._custom_registry or build_manga_tools(
            self.pipeline, cancel_event=cancel_event
        )
        schemas = registry.openai_schemas()

        ctx = ContextManager(
            _DIRECTOR_SYSTEM_PROMPT,
            max_active_images=self.max_active_images,
            compact_threshold_chars=self.compact_threshold_chars,
        )

        m = self.pipeline.manifest
        pages_hint = ""
        if target_pages:
            human_list = ", ".join(f"#{i + 1} (index={i}, {m.pages[i].filename})" for i in target_pages if 0 <= i < len(m.pages))
            pages_hint = f"\nTarget pages: {human_list}"

        initial_user = (
            f"Goal: {goal.strip()}{pages_hint}\n"
            f"Active settings: style={m.style_preset}, target_language={m.target_language}, "
            f"text_mode={m.text_mode.value}, total_pages={len(m.pages)}, "
            f"book_memory_scanned={len(m.book_memory.scanned_pages)} pages "
            f"({len(m.book_memory.chapters)} chapters, {len(m.book_memory.scenes)} scenes, "
            f"{len(m.book_memory.glossary)} glossary terms)."
        )
        ctx.append({"role": "user", "content": initial_user})
        ctx.append_trace(
            trace_path,
            {"event": "start", "run_id": run_id, "goal": goal, "target_pages": target_pages or []},
        )

        rerender_counts: dict[int, int] = {}
        total_calls = 0
        turns = 0
        final_summary = ""
        verified_pages: list[int] = []
        status = "max_turns"

        try:
            for turn in range(1, self.max_turns + 1):
                if cancel_event and cancel_event.is_set():
                    status = "cancelled"
                    final_summary = "Cancelled by user."
                    break

                turns = turn
                pruned = ctx.prune_old_images()
                compacted = await ctx.compact_if_needed(
                    self.pipeline.vlm, memory_snapshot=self._memory_snapshot()
                )
                if compacted:
                    ctx.append_trace(
                        trace_path,
                        {"event": "compacted", "turn": turn, "count": ctx.compactions},
                    )
                    self._emit(
                        type="harness_compacted",
                        run_id=run_id,
                        turn=turn,
                        compactions=ctx.compactions,
                        message=f"Harness 上下文已压缩（第 {ctx.compactions} 次）",
                    )

                self._emit(
                    type="harness_turn",
                    run_id=run_id,
                    turn=turn,
                    max_turns=self.max_turns,
                    message=f"Agent 第 {turn}/{self.max_turns} 轮思考中...",
                )

                resp = await self.pipeline.vlm.chat_with_tools(
                    ctx.messages,
                    schemas,
                    max_tokens=1600,
                    temperature=0.2,
                )
                assistant_content = str(resp.get("content") or "")
                tool_calls = resp.get("tool_calls") or []

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_content}
                if tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                            },
                        }
                        for tc in tool_calls
                    ]
                ctx.append(assistant_msg)
                ctx.append_trace(
                    trace_path,
                    {
                        "event": "assistant",
                        "turn": turn,
                        "pruned_images": pruned,
                        "tool_calls": [tc["name"] for tc in tool_calls],
                        "content_preview": assistant_content[:240],
                    },
                )

                if not tool_calls:
                    status = "done"
                    final_summary = assistant_content or "Agent finished without tool calls."
                    break

                finished_now = False
                pending_images: list[tuple[str, str]] = []

                for tc in tool_calls:
                    if cancel_event and cancel_event.is_set():
                        status = "cancelled"
                        final_summary = "Cancelled by user."
                        finished_now = True
                        break

                    tc_name = tc["name"]
                    tc_args = tc["arguments"]
                    tc_id = tc["id"]
                    total_calls += 1

                    # Guard against runaway GPU re-renders of the same page.
                    if tc_name == "render_pages_batch_gpu" and tc_args.get("force"):
                        raw_idxs = tc_args.get("page_indices") or (
                            [tc_args["page_index"]] if "page_index" in tc_args else []
                        )
                        blocked = [
                            int(i)
                            for i in raw_idxs
                            if rerender_counts.get(int(i), 0) >= self.max_rerenders_per_page
                        ]
                        if blocked:
                            result_json = json.dumps(
                                {
                                    "ok": False,
                                    "summary": (
                                        f"Re-render limit ({self.max_rerenders_per_page}) reached for page_indices={blocked}. "
                                        "Proceed with current renders or adjust bubbles/prompt notes."
                                    ),
                                },
                                ensure_ascii=False,
                            )
                            ctx.append({"role": "tool", "tool_call_id": tc_id, "name": tc_name, "content": result_json})
                            continue
                        for i in raw_idxs:
                            rerender_counts[int(i)] = rerender_counts.get(int(i), 0) + 1

                    self._emit(
                        type="harness_tool_call",
                        run_id=run_id,
                        turn=turn,
                        tool=tc_name,
                        arguments=tc_args,
                        message=f"[Turn {turn}] 调用工具: {tc_name}({json.dumps(tc_args, ensure_ascii=False)[:120]})",
                    )

                    result = await registry.call(tc_name, tc_args)
                    obs_payload = {
                        "ok": result.ok,
                        "summary": result.summary,
                        "data": result.data,
                    }
                    obs_text = json.dumps(obs_payload, ensure_ascii=False)
                    if len(obs_text) > 10000:
                        obs_text = obs_text[:10000] + "... [truncated]"

                    ctx.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tc_name,
                            "content": obs_text,
                        }
                    )
                    ctx.append_trace(
                        trace_path,
                        {
                            "event": "tool",
                            "turn": turn,
                            "tool": tc_name,
                            "arguments": tc_args,
                            "ok": result.ok,
                            "summary": result.summary[:300],
                            "images": result.image_paths,
                        },
                    )
                    self._emit(
                        type="harness_tool_result",
                        run_id=run_id,
                        turn=turn,
                        tool=tc_name,
                        ok=result.ok,
                        summary=result.summary,
                        message=f"[Turn {turn}] {tc_name} -> {'OK' if result.ok else 'ERR'}: {result.summary[:140]}",
                    )

                    for img_path in result.image_paths:
                        if Path(img_path).exists():
                            pending_images.append((result.summary, img_path))

                    if result.data.get("__finish__"):
                        status = "done"
                        final_summary = result.summary
                        verified_pages = [
                            int(x) for x in (result.data.get("verified_pages") or [])
                        ]
                        finished_now = True
                        break

                if finished_now:
                    break

                # Inject visual inspection images AFTER all role="tool" messages so tool-call pairing stays valid.
                if pending_images:
                    user_parts: list[dict[str, Any]] = []
                    for label, img_path in pending_images:
                        uri = encode_image_for_vlm(Path(img_path), max_side=1024, quality=88)
                        user_parts.append(
                            {
                                "type": "text",
                                "text": f"[Visual Observation] {label}",
                            }
                        )
                        user_parts.append({"type": "image_url", "image_url": {"url": uri}})
                    ctx.append({"role": "user", "content": user_parts})
        except asyncio.CancelledError:
            status = "cancelled"
            final_summary = "Cancelled by user."
            raise
        except Exception as exc:
            status = "error"
            final_summary = f"Harness error: {exc}"
            ctx.append_trace(trace_path, {"event": "error", "error": str(exc)})
            raise
        finally:
            summary = HarnessRunSummary(
                run_id=run_id,
                goal=goal,
                status=status,
                turns=turns,
                tool_calls_count=total_calls,
                compactions=ctx.compactions,
                verified_pages=verified_pages,
                final_summary=final_summary,
                trace_path=str(trace_path),
                elapsed_s=round(time.monotonic() - t0, 2),
            )
            ctx.append_trace(trace_path, {"event": "finish", **summary.model_dump()})
            self._emit(
                type="harness_done",
                run_id=run_id,
                summary=summary.model_dump(),
                message=f"Agent 完成（{turns} 轮，{total_calls} 次工具调用，{summary.elapsed_s}s）：{final_summary[:120]}",
            )

        return summary
