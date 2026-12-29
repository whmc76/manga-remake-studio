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
                {"id": "c4b", "name": "audit_page_panels", "arguments": {"page_index": 0}},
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
         patch.object(pipe.vlm, "plan_page_edit", new_callable=AsyncMock) as mock_plan, \
         patch.object(pipe.vlm, "critique_panel", new_callable=AsyncMock) as mock_critique:
        from manga_remake.memory import PanelAudit

        mock_tools.side_effect = turns_responses
        mock_plan.return_value = PagePlan(
            page_role="story",
            scene_id="beach",
            scene_summary="Beach scene",
            edit_prompt="Convert to sunlit beach still.",
            negative_prompt="anime",
        )
        mock_critique.return_value = PanelAudit(panel_index=0, verdict="pass", summary="Verified")
        harness = MangaRemakeHarness(pipe, max_turns=6)
        summary = await harness.run(goal="Remake and verify page 0", target_pages=[0])

    assert summary.status == "done"
    assert summary.turns == 4
    assert summary.tool_calls_count == 6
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
                "UNETLoader": {"input": {"required": {"unet_name": [["NoctQ_V4_int8_convrot.safetensors"]]}}},
                "CLIPLoader": {"input": {"required": {"clip_name": [["qwen3vl_8b_int8_convrot_heretic.safetensors"]]}}},
                "VAELoader": {"input": {"required": {"vae_name": [["qwen_image_2.1_vae.safetensors"]]}}},
                "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}},
            },
        }

    with patch.object(pipe.vlm, "unload_vram", side_effect=fake_unload), \
         patch.object(pipe.comfy, "probe", side_effect=fake_probe), \
         patch.object(pipe.comfy, "upload_image", new_callable=AsyncMock, return_value="u.png"), \
         patch.object(pipe.comfy, "execute_workflow", new_callable=AsyncMock, side_effect=RuntimeError("boom")), \
         patch.object(pipe.comfy, "free_vram", side_effect=fake_free):
        await pipe.render_pages([0], force=True)

    # Even when ComfyUI fails mid-batch, LLM VRAM was unloaded first AND ComfyUI /free ran in finally.
    assert events == ["vlm_unload", "comfy_free"]


def test_panel_detector_and_recompositor(tmp_path: Path) -> None:
    import io
    from manga_remake.panels import composite_panels_to_page, crop_panel, detect_manga_panels

    page = tmp_path / "four_panel.png"
    im = Image.new("RGB", (800, 1100), (255, 255, 255))
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    # Top full panel + bottom right + bottom left upper + bottom left lower
    d.rectangle([20, 20, 780, 480], fill=(120, 140, 160))
    d.rectangle([410, 510, 780, 1080], fill=(140, 120, 160))
    d.rectangle([20, 510, 380, 780], fill=(160, 140, 120))
    d.rectangle([20, 810, 380, 1080], fill=(120, 160, 140))
    im.save(page)

    panels = detect_manga_panels(page)
    assert len(panels) == 4
    rendered = []
    for p in panels:
        raw = crop_panel(page, p)
        with Image.open(io.BytesIO(raw)) as pim:
            buf = io.BytesIO()
            pim.resize((256, 256)).save(buf, format="PNG")
            rendered.append((p, buf.getvalue()))
    out = composite_panels_to_page(page, rendered, tmp_path / "composited.png")
    assert out.exists()
    with Image.open(out) as cim:
        assert cim.size == (800, 1100)


def test_hybrid_content_router() -> None:
    from manga_remake.router import infer_content_rating, is_cloud_refusal_error, resolve_route

    assert infer_content_rating("Cracked Crystal", "Adult (18+)") == "adult_r18"
    assert infer_content_rating("Beach Day", "swimsuit bikini volleyball", has_scanned_content=True) == "mature_ecchi"
    assert infer_content_rating("Yotsuba", "slice of life comedy", has_scanned_content=True) == "all_ages"

    cfg_cloud = AppConfig(
        routing_mode="auto",
        cloud_llm_base_url="https://api.example.com/v1",
        cloud_image_backend="openai_image",
    )
    assert resolve_route(cfg_cloud, "all_ages", purpose="vlm").target == "cloud"
    assert resolve_route(cfg_cloud, "all_ages", purpose="image").target == "cloud"
    # Adult/mature MUST ALWAYS route locally even when cloud keys are set!
    assert resolve_route(cfg_cloud, "adult_r18", purpose="vlm").target == "local"
    assert resolve_route(cfg_cloud, "adult_r18", purpose="image").target == "local"
    assert resolve_route(cfg_cloud, "mature_ecchi", purpose="vlm").target == "local"
    assert resolve_route(cfg_cloud, "mature_ecchi", purpose="image").target == "local"
    assert is_cloud_refusal_error(RuntimeError("HTTP 400 content_policy_violation: blocked")) is True
    assert is_cloud_refusal_error(RuntimeError("timeout")) is False


@pytest.mark.asyncio
async def test_detect_language_and_zero_llm_same_lang_skip() -> None:
    from manga_remake.translator import (
        detect_language_from_texts,
        languages_match,
        translate_existing_bubbles,
    )

    assert detect_language_from_texts(["それはすごいですね！"]) == "ja"
    assert detect_language_from_texts(["정말 멋진 스파이크야!"]) == "ko"
    assert detect_language_from_texts(["這場官方大賽真是太精彩了"]) == "zh-TW"
    assert detect_language_from_texts(["这场官方大赛真是太精彩了"]) == "zh-CN"
    assert detect_language_from_texts(["What a brilliant spike by Akira!"]) == "en"
    assert languages_match("zh-CN", "zh-CN") is True
    assert languages_match("zh-TW", "zh-CN") is False
    assert languages_match("ja", "keep_original") is True

    bubbles = [
        BubbleItem(
            id="b1",
            bbox=[0.1, 0.1, 0.3, 0.3],
            source_text="这场官方大赛真是太精彩了",
            translations={},
        )
    ]
    fake_vlm = LocalVLMClient()
    with patch.object(fake_vlm, "chat_json", new_callable=AsyncMock) as mock_chat:
        out = await translate_existing_bubbles(
            fake_vlm,
            bubbles,
            ContextSlice(page_index=0),
            target_language="zh-CN",
            detected_source_language="zh-CN",
        )
    assert mock_chat.await_count == 0
    assert out[0].translations["zh-CN"] == "这场官方大赛真是太精彩了"


def test_noctq_multi_anchor_workflow_and_prompt_binding() -> None:
    from manga_remake.director import compile_panel_prompt
    from manga_remake.memory import PanelDetail
    from manga_remake.pipeline import _is_portrait_anchor_candidate
    from manga_remake.workflows import ResolvedModels, build_noctq_workflow

    models = ResolvedModels(
        unet_name="NoctQ_V4_int8_convrot.safetensors",
        clip_name="c.safetensors",
        vae_name="v.safetensors",
    )
    wf = build_noctq_workflow(
        models=models,
        prompt="Convert panel",
        negative_prompt="anime",
        page_image_name="p1.png",
        ref_image_name="scene_beach.png",
        extra_ref_image_names=["char_akira.png"],
        seed=7,
        steps=20,
        cfg=2.8,
    )
    enc = wf["8"]["inputs"]
    assert enc["images.image_1"] == ["6", 0]
    assert enc["images.image_2"] == ["7", 0]
    assert enc["images.image_3"] == ["20", 0]
    assert wf["20"]["inputs"]["image"] == "char_akira.png"

    bound_both = compile_panel_prompt("Panel text", has_scene_anchor=True, has_char_anchor=True)
    assert "<image2>" in bound_both and "<image3>" in bound_both

    bound_char = compile_panel_prompt("Office panel", has_scene_anchor=False, has_char_anchor=False, same_role_as_image2="char")
    assert "do NOT copy <image2>'s clothing" in bound_char

    assert _is_portrait_anchor_candidate(PanelDetail(panel_index=2, action="close-up portrait of subject")) is True
    assert _is_portrait_anchor_candidate(PanelDetail(panel_index=1, action="rear view from behind")) is False
