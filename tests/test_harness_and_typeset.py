"""Tests for Agent Harness (multi-turn tool loop, context compaction, image pruning), translator, and Pillow typesetter."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image, ImageChops

from manga_remake.config import AppConfig
from manga_remake.harness import ContextManager, MangaRemakeHarness
from manga_remake.llm_client import LocalVLMClient, PagePlan
from manga_remake.memory import BookMemory, ContextSlice, GlossaryEntry
from manga_remake.pipeline import MangaPipeline, open_or_create_project
from manga_remake.translator import (
    BubbleItem,
    clean_bubbles,
    extract_and_translate_bubbles,
    normalize_bbox,
    translate_existing_bubbles,
)
from manga_remake.typesetter import discover_fonts, render_typeset_page


def _make_base_image(path: Path, size=(900, 1280), color=(40, 80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_normalize_bbox_and_clean_bubbles_dedup_and_sfx() -> None:
    assert normalize_bbox([750, 500, 880, 720]) == [0.75, 0.5, 0.88, 0.72]
    assert normalize_bbox([0.1, 0.2, 0.3, 0.4]) == [0.1, 0.2, 0.3, 0.4]
    assert normalize_bbox([0.0, 0.0, 0.005, 0.2]) is None  # too thin
    assert normalize_bbox([0.0, 0.0, 0.9, 0.9]) is None  # too huge

    raw = [
        {
            "id": "b1",
            "bbox_1000": [700, 100, 850, 350],
            "bubble_type": "speech",
            "source_text": "你好",
            "translated_text": "Hello!",
        },
        {
            "id": "b1_dup",
            "bbox_1000": [705, 105, 845, 345],
            "bubble_type": "speech",
            "source_text": "你好",
        },
        {
            "id": "sfx1",
            "bbox_1000": [100, 100, 260, 220],
            "bubble_type": "sfx",
            "source_text": "砰!",
        },
    ]
    cleaned = clean_bubbles(raw, target_language="en")
    assert len(cleaned) == 2
    assert cleaned[0].translations["en"] == "Hello!"
    assert cleaned[0].render is True
    assert cleaned[1].bubble_type == "sfx"
    assert cleaned[1].render is False


@pytest.mark.asyncio
async def test_glossary_consistent_translation_and_text_only_switch(tmp_path: Path) -> None:
    img = tmp_path / "p.png"
    _make_base_image(img, size=(400, 600))
    vlm = LocalVLMClient()
    sl = ContextSlice(
        page_index=2,
        glossary=[
            GlossaryEntry(
                source_term="西澤高",
                category="org",
                translations={"zh-CN": "西泽高", "en": "Nishizawa High"},
            )
        ],
    )

    with patch.object(vlm, "chat_json", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "bubbles": [
                {
                    "id": "b1",
                    "bbox_1000": [760, 560, 910, 790],
                    "bubble_type": "speech",
                    "orientation": "vertical",
                    "source_text": "西澤高的加瀨晶",
                    "translated_text": "西泽高的加濑晶",
                }
            ]
        }
        bubbles = await extract_and_translate_bubbles(vlm, img, sl, target_language="zh-CN")
        assert len(bubbles) == 1
        assert bubbles[0].translations["zh-CN"] == "西泽高的加濑晶"
        sent_text = mock_chat.call_args.args[0][1]["content"][0]["text"]
        assert "西澤高 => 西泽高" in sent_text

        mock_chat.return_value = {"translations": {"b1": "Akira Kase of Nishizawa High"}}
        switched = await translate_existing_bubbles(vlm, bubbles, sl, target_language="en")
        assert switched[0].translations["en"] == "Akira Kase of Nishizawa High"
        # Text-only call must NOT attach an image_url payload
        assert isinstance(mock_chat.call_args.args[0][1]["content"], str)
        assert "Nishizawa High" in mock_chat.call_args.args[0][1]["content"]


def test_typesetter_renders_vertical_zh_and_rebalanced_horizontal_en(tmp_path: Path) -> None:
    cjk, latin = discover_fonts()
    assert cjk is not None or latin is not None

    base = tmp_path / "base.png"
    _make_base_image(base, size=(900, 1280), color=(90, 110, 130))

    bubbles = [
        BubbleItem(
            id="b1",
            bbox=[0.74, 0.56, 0.87, 0.78],
            bubble_type="speech",
            orientation="vertical",
            source_text="西澤高的加瀨晶真是漂亮的一球",
            translations={
                "zh-CN": "西泽高的加濑晶真是漂亮的一球！",
                "en": "What an amazing shot by Akira Kase of Nishizawa High!",
            },
        ),
        BubbleItem(
            id="b2",
            bbox=[0.12, 0.14, 0.25, 0.36],
            bubble_type="narration",
            orientation="vertical",
            source_text="比賽繼續",
            translations={
                "zh-CN": "不管怎么说，这位选手的未来都值得期待。",
                "en": "Either way, this player has a very bright future ahead.",
            },
        ),
    ]

    t0 = time.monotonic()
    zh_out = render_typeset_page(base, bubbles, "zh-CN", tmp_path / "zh.png")
    en_out = render_typeset_page(base, bubbles, "en", tmp_path / "en.png")
    elapsed = time.monotonic() - t0

    assert zh_out.exists() and en_out.exists()
    assert elapsed < 2.0

    with Image.open(base) as im_b, Image.open(zh_out) as im_zh, Image.open(en_out) as im_en:
        assert im_zh.size == im_b.size
        assert im_en.size == im_b.size
        assert ImageChops.difference(im_b.convert("RGB"), im_zh.convert("RGB")).getbbox() is not None
        assert ImageChops.difference(im_b.convert("RGB"), im_en.convert("RGB")).getbbox() is not None
        assert ImageChops.difference(im_zh.convert("RGB"), im_en.convert("RGB")).getbbox() is not None


@pytest.mark.asyncio
async def test_context_manager_image_pruning_and_compaction() -> None:
    ctx = ContextManager(
        "sys prompt",
        max_active_images=2,
        compact_threshold_chars=4000,
        keep_recent_messages=4,
    )
    for i in range(4):
        ctx.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"image {i} " + ("x" * 1100)},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,img{i}"}},
                ],
            }
        )
        ctx.append({"role": "assistant", "content": f"observed {i}"})

    pruned = ctx.prune_old_images()
    assert pruned == 2
    img_count = sum(
        1
        for msg in ctx.messages
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    )
    assert img_count == 2

    vlm = LocalVLMClient()
    with patch.object(vlm, "chat_json", new_callable=AsyncMock) as mock_sum:
        mock_sum.return_value = {"summary": "Observed images 0 and 1; ready to finish."}
        did_compact = await ctx.compact_if_needed(vlm, memory_snapshot="title=Test")
    assert did_compact is True
    assert ctx.compactions == 1
    assert "Compacted Working Memory" in ctx.messages[1]["content"]
    assert len(ctx.messages) < 9


@pytest.mark.asyncio
async def test_harness_multi_turn_tool_loop_and_jsonl_trace(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out_root = tmp_path / "out"
    _make_base_image(manga / "002.jpg", size=(480, 640))

    manifest = open_or_create_project(manga, out_root)
    manifest.book_memory = BookMemory(book_title="Crystal")
    manifest.save()
    cfg = AppConfig(output_root=str(out_root))
    pipe = MangaPipeline(cfg, manifest)

    # Pre-seed a clean output so render_page_gpu takes the CPU retypeset fast-path in unit test.
    clean_file = Path(manifest.output_dir) / "pages_clean" / "0000_002.png"
    _make_base_image(clean_file, size=(480, 640), color=(200, 180, 140))
    manifest.pages[0].clean_output_path = str(clean_file)
    manifest.pages[0].bubbles = [
        BubbleItem(
            id="b1",
            bbox=[0.6, 0.1, 0.85, 0.3],
            source_text="你好",
            translations={"zh-CN": "你好！", "en": "Hello!"},
        )
    ]
    manifest.save()

    turns_responses = [
        {
            "content": "",
            "tool_calls": [{"id": "c1", "name": "get_project_overview", "arguments": {}}],
        },
        {
            "content": "",
            "tool_calls": [{"id": "c2", "name": "plan_page", "arguments": {"page_index": 0}}],
        },
        {
            "content": "",
            "tool_calls": [
                {"id": "c3", "name": "retypeset_page_cpu", "arguments": {"page_index": 0, "target_language": "en"}},
                {"id": "c4", "name": "inspect_page_image", "arguments": {"page_index": 0, "layer": "final", "target_language": "en"}},
            ],
        },
        {
            "content": "",
            "tool_calls": [
                {"id": "c5", "name": "finish_task", "arguments": {"summary": "Verified page 0 EN output.", "verified_pages": [0]}},
            ],
        },
    ]

    with patch.object(pipe.vlm, "chat_with_tools", new_callable=AsyncMock) as mock_tools, \
         patch.object(pipe.vlm, "plan_page_edit", new_callable=AsyncMock) as mock_plan:
        mock_tools.side_effect = turns_responses
        mock_plan.return_value = PagePlan(
            page_role="story",
            scene_id="beach",
            scene_summary="Beach scene",
            edit_prompt="Convert to sunlit beach still.",
            negative_prompt="anime",
        )
        harness = MangaRemakeHarness(pipe, max_turns=6)
        summary = await harness.run(goal="Remake and verify page 0", target_pages=[0])

    assert summary.status == "done"
    assert summary.turns == 4
    assert summary.tool_calls_count == 5
    assert summary.verified_pages == [0]
    trace_file = Path(summary.trace_path)
    assert trace_file.exists()
    events = [json.loads(line)["event"] for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert "start" in events and "tool" in events and "finish" in events


@pytest.mark.asyncio
async def test_three_phase_vram_unload_in_render_pages(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out_root = tmp_path / "out"
    _make_base_image(manga / "002.jpg", size=(320, 480))
    manifest = open_or_create_project(manga, out_root)
    manifest.pages[0].edit_prompt = "Convert to beach photo."
    manifest.save()
    pipe = MangaPipeline(AppConfig(output_root=str(out_root)), manifest)

    events: list[str] = []

    async def fake_unload() -> bool:
        events.append("vlm_unload")
        return True

    async def fake_free(_url: str) -> bool:
        events.append("comfy_free")
        return True

    async def fake_probe() -> dict:
        return {
            "ok": True,
            "url": "http://127.0.0.1:8510",
            "has_qwen21_node": True,
            "has_qwen21_cache": False,
            "object_info": {
                "UNETLoader": {"input": {"required": {"unet_name": [["qwen-image-2.1.safetensors"]]}}},
                "CLIPLoader": {"input": {"required": {"clip_name": [["qwen3vl_8b_int8_convrot_heretic.safetensors"]]}}},
                "VAELoader": {"input": {"required": {"vae_name": [["qwen_image_2.1_vae.safetensors"]]}}},
                "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}},
            },
        }

    with patch.object(pipe.vlm, "unload_vram", side_effect=fake_unload), \
         patch.object(pipe.comfy, "probe", side_effect=fake_probe), \
         patch.object(pipe.comfy, "upload_image", new_callable=AsyncMock, return_value="u.png"), \
         patch.object(pipe.comfy, "execute_workflow", new_callable=AsyncMock, side_effect=RuntimeError("boom")), \
         patch.object(pipe.comfy, "free_vram", side_effect=fake_free), \
         patch("manga_remake.pipeline.CooperativeGpuLease.__aenter__", new_callable=AsyncMock) as _le, \
         patch("manga_remake.pipeline.CooperativeGpuLease.__aexit__", new_callable=AsyncMock) as _lx:
        await pipe.render_pages([0], force=True)

    # Even when ComfyUI fails mid-batch, LLM VRAM was unloaded first AND ComfyUI /free ran in finally.
    assert events == ["vlm_unload", "comfy_free"]
