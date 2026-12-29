"""Lightweight multi-turn ReAct tool-calling harness for Manga Remake Studio."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..director import DirectorRunState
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

Operating Discipline (Code-Enforced 3-Phase GPU Handoff Protocol):
1. **Phase 1 (PREPARE) — VLM Strategy Batch**: Complete ALL `scan_book_pages`, `query_book_memory`, `plan_page`, `validate_page_gate`, and `translate_page_bubbles` calls for ALL target pages & languages FIRST while VLM owns the GPU. Use `update_character_profile` / `update_panel_plan` to resolve any conflict BEFORE rendering.
2. **Phase 2 (RENDER) — ComfyUI Hot-VRAM Batch + Auto Unload**: Call `render_pages_batch_gpu(page_indices=[...])` ONCE for the whole batch. It enforces the Pre-Render Director Gate, unloads LLM VRAM, renders every panel (ComfyUI manages its own GPU lease) while persisting per-panel PNG artifacts, then calls `POST /free` to unload ComfyUI VRAM before returning control to AUDIT phase!
3. **Phase 3 (AUDIT) — Structured Visual Audit & Single-Panel Repair**: Call `audit_page_panels` or `inspect_page_image` / `inspect_panel_crop` on rendered outputs. For pure text defects, call `retypeset_page_cpu` (0 GPU). For defective visual panels, call `repair_panels_gpu(page_index=..., panel_indices=[...])` to re-render ONLY bad panels (bounded by repair budget).
4. **Evidence-Grounded Completion**: `finish_task` verifies real inspected/audited outputs; unverified pages CANNOT be marked done.
5. **Visual Ground-Truth & Chapter Isolation**: Rely on `query_book_memory(section="context_slice")` (exact `char_id` and `scene_id`) and actual artwork (`inspect_panel_crop` / `inspect_page_image`). NEVER invent outfits, attributes, or gender from covers or other chapters.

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
        run_state = DirectorRunState(
            phase="PREPARE",
            target_pages=sorted(set(target_pages or [])),
            max_repairs_per_panel=self.max_rerenders_per_page,
        )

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
                    phase=run_state.phase,
                    message=f"Agent [{run_state.phase}] 第 {turn}/{self.max_turns} 轮思考中...",
                )

                # Phase-scoped tool schemas + authoritative compact state merged into messages[0]
                # (Qwen/llama.cpp Jinja templates strictly forbid system messages after index 0).
                allowed_tools = run_state.allowed_tools()
                schemas = registry.openai_schemas(allowed=allowed_tools)
                status_block = f"\n\n[Director Run State] {json.dumps(run_state.compact_status(), ensure_ascii=False)}"
                turn_messages = list(ctx.messages)
                if turn_messages and turn_messages[0].get("role") == "system":
                    base_sys = str(turn_messages[0].get("content") or "")
                    turn_messages[0] = {"role": "system", "content": base_sys + status_block}
                else:
                    turn_messages.insert(0, {"role": "system", "content": status_block.strip()})

                resp = await self.pipeline.vlm.chat_with_tools(
                    turn_messages,
                    schemas,
                    max_tokens=3072,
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
                    ok_finish, real_verified = run_state.can_finish()
                    status = "done" if ok_finish else "needs_review"
                    verified_pages = real_verified
                    final_summary = assistant_content or (
                        "Agent finished." if ok_finish else "Stopped before target pages were verified."
                    )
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

                    # Scope guard: block write/render calls outside requested target_pages.
                    if run_state.target_pages and tc_name in (
                        "plan_page",
                        "update_page_prompt",
                        "update_panel_plan",
                        "translate_page_bubbles",
                        "update_page_bubbles",
                        "retypeset_page_cpu",
                        "render_pages_batch_gpu",
                        "repair_panels_gpu",
                    ):
                        t_set = set(run_state.target_pages)
                        req_pages: list[int] = []
                        if "page_indices" in tc_args and isinstance(tc_args["page_indices"], list):
                            req_pages.extend(int(i) for i in tc_args["page_indices"])
                        elif "page_index" in tc_args and tc_args["page_index"] is not None:
                            req_pages.append(int(tc_args["page_index"]))
                        out_of_scope = [i for i in req_pages if i not in t_set]
                        if out_of_scope:
                            result_json = json.dumps(
                                {
                                    "ok": False,
                                    "summary": f"Out-of-scope page_index(es) {out_of_scope}; allowed target_pages={run_state.target_pages}.",
                                },
                                ensure_ascii=False,
                            )
                            ctx.append({"role": "tool", "tool_call_id": tc_id, "name": tc_name, "content": result_json})
                            continue

                    # Deduplicate identical calls when run state has not changed.
                    call_sig = f"{run_state.state_version}:{tc_name}:{json.dumps(tc_args, sort_keys=True, ensure_ascii=False)}"
                    if call_sig in run_state.seen_calls and tc_name != "finish_task":
                        result_json = json.dumps(
                            {"ok": False, "summary": f"Duplicate unchanged call '{tc_name}' blocked; proceed to next step."},
                            ensure_ascii=False,
                        )
                        ctx.append({"role": "tool", "tool_call_id": tc_id, "name": tc_name, "content": result_json})
                        continue
                    run_state.seen_calls.append(call_sig)

                    # Guard against runaway single-panel GPU repairs.
                    if tc_name == "repair_panels_gpu":
                        p_idx_arg = int(tc_args.get("page_index", -1))
                        raw_panels = [int(x) for x in (tc_args.get("panel_indices") or [])]
                        blocked_p = [
                            p
                            for p in raw_panels
                            if run_state.repair_counts.get(f"{p_idx_arg}:{p}", 0) >= self.max_rerenders_per_page
                        ]
                        if blocked_p:
                            result_json = json.dumps(
                                {
                                    "ok": False,
                                    "summary": f"Panel repair budget ({self.max_rerenders_per_page}) exhausted for page={p_idx_arg}, panels={blocked_p}.",
                                },
                                ensure_ascii=False,
                            )
                            ctx.append({"role": "tool", "tool_call_id": tc_id, "name": tc_name, "content": result_json})
                            continue
                        for p in raw_panels:
                            k = f"{p_idx_arg}:{p}"
                            run_state.repair_counts[k] = run_state.repair_counts.get(k, 0) + 1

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
                                        "Proceed with current renders or use single-panel repair_panels_gpu."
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
                        message=f"[Turn {turn}/{run_state.phase}] 调用工具: {tc_name}({json.dumps(tc_args, ensure_ascii=False)[:120]})",
                    )

                    if tc_name == "render_pages_batch_gpu":
                        run_state.phase = "RENDER"

                    result = await registry.call(tc_name, tc_args, allowed=run_state.allowed_tools())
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
                            "phase": run_state.phase,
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

                    # Deterministic phase transitions & verification state tracking.
                    if tc_name in ("scan_book_pages", "update_book_memory", "update_character_profile") and result.ok:
                        run_state.bump_state(page_index=None)
                    elif tc_name in (
                        "plan_page",
                        "update_page_prompt",
                        "update_panel_plan",
                        "update_page_bubbles",
                        "translate_page_bubbles",
                        "retypeset_page_cpu",
                        "repair_panels_gpu",
                    ) and result.ok:
                        eff_p = int(tc_args["page_index"]) if tc_args.get("page_index") is not None else None
                        run_state.bump_state(page_index=eff_p)

                    if tc_name == "render_pages_batch_gpu":
                        run_state.phase = "AUDIT" if result.ok else "PREPARE"
                        req_idxs = tc_args.get("page_indices") or (
                            [tc_args["page_index"]] if tc_args.get("page_index") is not None else []
                        )
                        if req_idxs:
                            for ri in req_idxs:
                                run_state.bump_state(page_index=int(ri))
                        else:
                            run_state.bump_state(page_index=None)
                    elif result.ok and tc_name == "inspect_page_image":
                        layer_arg = str(tc_args.get("layer") or "source").lower()
                        if layer_arg in ("clean", "final"):
                            run_state.record_inspected_output(int(tc_args["page_index"]))
                    elif result.ok and tc_name == "inspect_panel_crop":
                        layer_arg = str(tc_args.get("layer") or "rendered").lower()
                        if layer_arg in ("clean", "rendered"):
                            run_state.record_inspected_output(int(tc_args["page_index"]))
                    elif tc_name == "audit_page_panels" and result.data.get("page_index") is not None:
                        p_idx_aud = int(result.data["page_index"])
                        failed_p = list(result.data.get("failed_panels") or [])
                        uncertain_p = list(result.data.get("uncertain_panels") or [])
                        if result.ok and bool(result.data.get("all_passed")):
                            run_state.pending_panels = [
                                x for x in run_state.pending_panels if not x.startswith(f"{p_idx_aud}:")
                            ]
                            run_state.record_verified_page(p_idx_aud)
                        else:
                            run_state.revoke_verified_page(p_idx_aud)
                            other = [x for x in run_state.pending_panels if not x.startswith(f"{p_idx_aud}:")]
                            run_state.pending_panels = other + [
                                f"{p_idx_aud}:{p}" for p in (failed_p or uncertain_p or [0])
                            ]

                    for img_path in result.image_paths:
                        if Path(img_path).exists():
                            pending_images.append((result.summary, img_path))

                    if result.data.get("__finish__"):
                        from ..artifacts import evaluate_page_verification

                        claimed = [int(x) for x in (result.data.get("verified_pages") or [])]
                        ok_finish, real_verified = run_state.can_finish(claimed_pages=claimed)
                        # Cross-check live verification against current disk artifacts & plan hashes.
                        live_verified: list[int] = []
                        m_live = self.pipeline.manifest
                        for pidx in real_verified:
                            if 0 <= pidx < len(m_live.pages):
                                st_live, _reasons = evaluate_page_verification(
                                    m_live.pages[pidx],
                                    m_live,
                                    lang=m_live.target_language,
                                )
                                if st_live == "verified":
                                    live_verified.append(pidx)
                        if len(live_verified) != len(real_verified) or (
                            claimed and set(claimed) - set(live_verified)
                        ):
                            ok_finish = False
                        real_verified = live_verified
                        verified_pages = real_verified
                        if pending_images:
                            status = "needs_review"
                            run_state.phase = "NEEDS_REVIEW"
                            final_summary = (
                                f"[Unviewed images downgraded to needs_review] {result.summary} "
                                f"(pending_images={len(pending_images)})"
                            )
                        elif ok_finish:
                            status = "done"
                            run_state.phase = "DONE"
                            final_summary = result.summary
                        else:
                            status = "needs_review"
                            run_state.phase = "NEEDS_REVIEW"
                            final_summary = (
                                f"[Unverified finish downgraded to needs_review] {result.summary} "
                                f"(claimed={claimed}, evidenced={real_verified})"
                            )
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
