"""Unit and API tests for Manga Remake Studio core modules."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from manga_remake.config import AppConfig, load_config
from manga_remake.llm_client import PagePlan, encode_image_for_vlm, parse_llm_json
from manga_remake.memory import (
    BookMemory,
    ChapterRecord,
    CharacterProfile,
    GlossaryEntry,
    PageScanNote,
    PanelDetail,
    SceneRecord,
    detect_color_page,
    sanitize_negative_prompt,
)
from manga_remake.pipeline import (
    PageRecord,
    ProjectManifest,
    export_project_cbz,
    natural_sort_key,
    open_or_create_project,
    parse_page_range,
    select_scene_anchor_page,
)
from manga_remake.server import create_app
from manga_remake.styles import TextMode
from manga_remake.translator import BubbleItem
from manga_remake.workflows import (
    ResolvedModels,
    auto_select_models,
    build_custom_workflow,
    build_noctq_workflow,
)


def _make_sample_image(path: Path, size=(120, 180), mode="RGB", color=(120, 140, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new(mode, size, color)
    im.save(path)


def test_natural_sort_and_range_parser() -> None:
    names = ["010.jpg", "002.jpg", "000.png", "C134.jpg", "001.jpg"]
    assert sorted(names, key=natural_sort_key) == [
        "000.png",
        "001.jpg",
        "002.jpg",
        "010.jpg",
        "C134.jpg",
    ]
    assert parse_page_range("1-3, 5", 10) == [0, 1, 2, 4]
    assert parse_page_range("4-2", 10) == [1, 2, 3]
    assert parse_page_range("all", 4) == [0, 1, 2, 3]
    assert parse_page_range("none", 4) == []
    with pytest.raises(ValueError):
        parse_page_range("abc", 4)


def test_parse_llm_json_variants() -> None:
    assert parse_llm_json('{"a": 1}') == {"a": 1}
    assert parse_llm_json('<think>hmm {not json}</think>\n```json\n{"edit_prompt": "hi"}\n```') == {
        "edit_prompt": "hi"
    }
    assert parse_llm_json('Here is the result:\n{"page_role": "cover", "edit_prompt": "ok"}\nThanks!') == {
        "page_role": "cover",
        "edit_prompt": "ok",
    }
    with pytest.raises(ValueError):
        parse_llm_json("")
    with pytest.raises(ValueError):
        parse_llm_json("No JSON here at all.")
    with pytest.raises(ValueError):
        parse_llm_json("{bad: json}")


def test_encode_image_for_vlm_handles_rgba_and_grayscale(tmp_path: Path) -> None:
    rgba_path = tmp_path / "cover.png"
    gray_path = tmp_path / "page.jpg"
    _make_sample_image(rgba_path, size=(1200, 1600), mode="RGBA", color=(10, 20, 30, 128))
    _make_sample_image(gray_path, size=(400, 600), mode="L", color=200)
    assert encode_image_for_vlm(rgba_path, max_side=512).startswith("data:image/jpeg;base64,")
    assert encode_image_for_vlm(gray_path, max_side=512).startswith("data:image/jpeg;base64,")


def test_auto_select_models_and_fail_fast() -> None:
    obj_info_qwen_only = {
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [["other.safetensors", "qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors"]]
                }
            }
        },
        "CLIPLoader": {"input": {"required": {"clip_name": [["qwen3vl_8b_int8_convrot_heretic.safetensors"]]}}},
        "VAELoader": {"input": {"required": {"vae_name": [["qwen_image_2.1_vae_bf16.safetensors"]]}}},
        "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["optional.safetensors"]]}}},
    }
    # Must NEVER silently fall back to qwen-image-2.1 when NoctQ is missing!
    with pytest.raises(ValueError, match="No compatible NoctQ"):
        auto_select_models(obj_info_qwen_only, AppConfig())

    # Legacy preset names auto-migrate cleanly to noctq_v4_hq.
    assert AppConfig.model_validate({"workflow_preset": "qwen_image_21_hq"}).workflow_preset == "noctq_v4_hq"
    assert AppConfig.model_validate({"workflow_preset": "qwen_image_21_lightning"}).workflow_preset == "noctq_v4_hq"
    assert AppConfig.model_validate({"workflow_preset": "qwen_image_edit_plus"}).workflow_preset == "noctq_v4_hq"

    # Prefer NoctQ UNET and heretic/uncensored CLIP.
    obj_info = dict(obj_info_qwen_only)
    obj_info["UNETLoader"] = {
        "input": {
            "required": {
                "unet_name": [[
                    "qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors",
                    "NoctQ_V4_int8_convrot.safetensors",
                ]]
            }
        }
    }
    obj_info["CLIPLoader"] = {
        "input": {
            "required": {
                "clip_name": [[
                    "qwen3vl_8b_int8_convrot_standard.safetensors",
                    "qwen3vl_8b_int8_convrot_heretic.safetensors",
                ]]
            }
        }
    }
    resolved = auto_select_models(obj_info, AppConfig())
    assert resolved.unet_name == "NoctQ_V4_int8_convrot.safetensors"
    assert resolved.clip_name == "qwen3vl_8b_int8_convrot_heretic.safetensors"
    assert resolved.vae_name == "qwen_image_2.1_vae_bf16.safetensors"
    assert resolved.lora_name == ""

    with pytest.raises(ValueError, match="not installed"):
        auto_select_models(obj_info, AppConfig(unet_name="does_not_exist.safetensors"))


def test_build_noctq_workflow_and_custom_placeholders(tmp_path: Path) -> None:
    models = ResolvedModels(
        unet_name="NoctQ_V4_int8_convrot.safetensors",
        clip_name="c.safetensors",
        vae_name="v.safetensors",
        lora_name="",
    )
    wf = build_noctq_workflow(
        models=models,
        prompt="Convert to cinema photo",
        negative_prompt="anime",
        page_image_name="p1.png",
        ref_image_name="ref.png",
        seed=123,
        steps=20,
        cfg=2.0,
        resolution=1024,
    )
    assert wf["4"]["inputs"]["type"] == "qwen_image"
    assert wf["8"]["class_type"] == "TextEncodeQwenImage21"
    assert wf["8"]["inputs"]["images.image_1"] == ["6", 0]
    assert wf["8"]["inputs"]["images.image_2"] == ["7", 0]
    assert wf["9"]["inputs"]["latent_image"] == ["8", 2]

    tpl_file = tmp_path / "wf.json"
    tpl_file.write_text(
        json.dumps({"1": {"class_type": "Prompt", "inputs": {"text": "{{PROMPT}}", "seed": "{{SEED}}"}}}),
        encoding="utf-8",
    )
    out = build_custom_workflow(tpl_file, {"{{PROMPT}}": "hello", "{{SEED}}": 99})
    assert out["1"]["inputs"]["text"] == "hello"
    assert out["1"]["inputs"]["seed"] == 99


def test_chapter_isolation_rolling_window_and_lookahead() -> None:
    bm = BookMemory(
        book_title="Anthology",
        is_anthology=True,
        chapters=[
            ChapterRecord(chapter_id="ch1", title="Cracked Crystal", start_page=2, end_page=5),
            ChapterRecord(chapter_id="ch2", title="Runner Girl", start_page=6, end_page=9),
        ],
        scenes=[
            SceneRecord(
                scene_id="ch1_s1_beach",
                chapter_id="ch1",
                start_page=2,
                end_page=3,
                location="outdoor beach volleyball court",
                indoor_or_outdoor="outdoor",
            ),
            SceneRecord(
                scene_id="ch1_s2_office",
                chapter_id="ch1",
                start_page=3,
                end_page=5,
                location="indoor office",
                indoor_or_outdoor="indoor",
            ),
            SceneRecord(
                scene_id="ch2_s1_track",
                chapter_id="ch2",
                start_page=6,
                end_page=9,
                location="running track",
                indoor_or_outdoor="outdoor",
            ),
        ],
        characters=[
            CharacterProfile(
                char_id="akira",
                canonical_name="Akira Kase",
                chapter_ids=["ch1"],
                wardrobe_by_scene={
                    "ch1_s1_beach": "two-piece beach volleyball top and bikini bottoms",
                    "ch1_s2_office": "school blazer and pleated skirt",
                },
            ),
            CharacterProfile(
                char_id="runner",
                canonical_name="Track Rival #115",
                chapter_ids=["ch2"],
                wardrobe_by_scene={"ch2_s1_track": "crimson track singlet #115"},
            ),
        ],
        glossary=[
            GlossaryEntry(source_term="西澤高", category="org", translations={"zh-CN": "西泽高", "en": "Nishizawa High"}),
        ],
        page_notes=[
            PageScanNote(page_index=0, page_role="cover", beat_summary="Anthology cover"),
            PageScanNote(page_index=1, page_role="frontispiece", beat_summary="Color pinup"),
            PageScanNote(page_index=2, page_role="story", scene_hint="ch1_s1_beach", beat_summary="Spike on beach"),
            PageScanNote(page_index=3, page_role="story", scene_hint="ch1_s2_office", is_scene_transition=True, beat_summary="Transition to office"),
            PageScanNote(page_index=4, page_role="story", scene_hint="ch1_s2_office", beat_summary="Office talk"),
            PageScanNote(page_index=5, page_role="story", scene_hint="ch1_s2_office", beat_summary="Next page beat"),
        ],
    )
    pages = [
        PageRecord(index=i, filename=f"{i:03d}.jpg", source_path=f"/tmp/{i}.jpg")
        for i in range(10)
    ]
    pages[2].scene_id = "ch1_s1_beach"
    pages[2].dialogue_read = ["西澤高的加瀨晶"]
    pages[2].color_decisions = {"akira_top": "orange"}
    pages[3].scene_id = "ch1_s2_office"
    pages[3].dialogue_read = ["我也去看了這場比賽"]

    sl2 = bm.build_context_slice(2, pages, window=3)
    text2 = sl2.to_prompt_text("en")
    assert "Akira Kase" in text2
    assert "two-piece beach volleyball" in text2
    assert "Track Rival #115" not in text2
    assert "crimson track singlet" not in text2
    assert "Anthology cover" not in text2
    assert sl2.lookahead_next is not None and sl2.lookahead_next["page_index"] == 3
    assert sl2.lookahead_next["is_scene_transition"] is True

    sl4 = bm.build_context_slice(4, pages, window=3)
    assert [r["page_index"] for r in sl4.rolling_prev] == [2, 3]
    # Unverified draft page color_decisions MUST NOT propagate as locked truth.
    assert sl4.rolling_prev[0]["color_decisions"] == {}
    pages[2].locked = True
    sl4_locked = bm.build_context_slice(4, pages, window=3)
    assert sl4_locked.rolling_prev[0]["color_decisions"] == {"akira_top": "orange"}
    assert sl4.lookahead_next is not None and sl4.lookahead_next["page_index"] == 5

    # Cover page must not leak story scenes.
    sl_cover = bm.build_context_slice(0, pages, window=3)
    assert sl_cover.page_role == "cover"
    assert sl_cover.scenes == []


def test_negative_prompt_conflict_guard() -> None:
    outdoor_panels = [PanelDetail(panel_index=1, indoor_or_outdoor="outdoor")]
    res = sanitize_negative_prompt(
        "anime, outdoor setting, bright daylight, blurry, outdoor, sun-bleached sand",
        outdoor_panels,
    )
    assert "anime" in res
    assert "blurry" in res
    assert "outdoor" not in res.lower()
    assert "daylight" not in res.lower()
    assert "sand" not in res.lower()

    mixed_panels = [
        PanelDetail(panel_index=1, indoor_or_outdoor="outdoor"),
        PanelDetail(panel_index=2, indoor_or_outdoor="indoor"),
    ]
    res2 = sanitize_negative_prompt("anime, indoor office, outdoor beach, bad hands", mixed_panels)
    assert "indoor" not in res2.lower()
    assert "outdoor" not in res2.lower()
    assert "bad hands" in res2


def test_select_scene_anchor_skips_covers_and_other_scenes(tmp_path: Path) -> None:
    cover_out = tmp_path / "cover.png"
    beach_clean = tmp_path / "beach_clean.png"
    _make_sample_image(cover_out)
    _make_sample_image(beach_clean)

    m = ProjectManifest(
        project_id="p1",
        name="Test",
        source_dir=str(tmp_path),
        output_dir=str(tmp_path),
        pages=[
            PageRecord(index=0, filename="000.png", source_path=str(cover_out), page_role="cover", scene_id="s1", output_path=str(cover_out)),
            PageRecord(index=2, filename="002.jpg", source_path=str(beach_clean), page_role="story", chapter_id="ch1", scene_id="s1", clean_output_path=str(beach_clean)),
            PageRecord(index=3, filename="003.jpg", source_path=str(beach_clean), page_role="story", chapter_id="ch1", scene_id="s1"),
            PageRecord(index=4, filename="004.jpg", source_path=str(beach_clean), page_role="story", chapter_id="ch1", scene_id="s2_office"),
        ],
    )
    # Matching scene picks beach_clean (NOT cover)
    anchor_for_3 = select_scene_anchor_page(m, m.pages[2])
    assert anchor_for_3 is not None and anchor_for_3.index == 2
    assert select_scene_anchor_page(m, m.pages[3]) is None  # different scene_id
    assert select_scene_anchor_page(m, m.pages[0]) is None  # cover never gets anchored


def test_v1_to_v2_manifest_migration_and_legacy_config(tmp_path: Path) -> None:
    v1_data = {
        "schema_version": 1,
        "project_id": "legacy",
        "name": "Legacy",
        "source_dir": str(tmp_path),
        "output_dir": str(tmp_path),
        "bubble_policy": "remove_bubbles",
        "series_bible": "Keep hair short.",
        "use_first_output_as_ref": True,
        "pages": [
            {
                "index": 0,
                "filename": "001.jpg",
                "source_path": str(tmp_path / "001.jpg"),
                "page_type": "cover",
                "output_path": str(tmp_path / "out.png"),
            }
        ],
    }
    m = ProjectManifest.model_validate(v1_data)
    assert m.schema_version == 3
    assert m.text_mode == TextMode.CLEAN_TEXTLESS
    assert m.book_memory.manual_notes == "Keep hair short."
    assert m.use_scene_anchor_ref is True
    assert m.pages[0].page_role == "cover"
    assert m.pages[0].final_output_path == str(tmp_path / "out.png")

    legacy_cfg = tmp_path / "legacy_config.json"
    legacy_cfg.write_text(json.dumps({"resolution": 896, "steps": 6}), encoding="utf-8")
    loaded = load_config(legacy_cfg)
    assert loaded.resolution == 896
    assert loaded.steps == 6


def test_api_endpoints_retypeset_and_cbz_export(tmp_path: Path, monkeypatch) -> None:
    from manga_remake import server as _server

    monkeypatch.setattr(_server, "save_config", lambda _cfg: None)
    manga = tmp_path / "book"
    out_root = tmp_path / "out"
    _make_sample_image(manga / "000.png", size=(600, 900), mode="RGBA", color=(20, 30, 40, 255))
    _make_sample_image(manga / "001.jpg", size=(600, 900), mode="L", color=180)

    cfg = AppConfig(output_root=str(out_root))
    app = create_app(initial_config=cfg)
    client = TestClient(app)

    assert client.get("/api/styles").status_code == 200
    assert client.get("/api/languages").status_code == 200
    assert client.get("/api/config").status_code == 200

    res = client.post("/api/projects/open", json={"path": str(manga)})
    assert res.status_code == 200
    assert len(res.json()["project"]["pages"]) == 2

    assert client.get("/api/images/source/0?thumb=1").status_code == 200
    assert client.get("/api/images/source/99").status_code == 404
    assert client.get("/api/images/source/-1").status_code == 404

    bubbles = [
        BubbleItem(
            id="b1",
            bbox=[0.6, 0.1, 0.85, 0.35],
            bubble_type="speech",
            orientation="vertical",
            source_text="測試對白",
            translations={"zh-CN": "测试对白", "en": "Test dialogue line!"},
        ).model_dump()
    ]
    assert client.put("/api/project/pages/0/bubbles", json={"bubbles": bubbles}).status_code == 200

    rt = client.post("/api/project/pages/0/retypeset", json={"target_language": "en"})
    assert rt.status_code == 200
    assert rt.json()["elapsed_typeset_s"] < 2.0

    cbz_res = client.get("/api/project/export-cbz?lang=en")
    assert cbz_res.status_code == 200
    cbz_file = tmp_path / "dl.cbz"
    cbz_file.write_bytes(cbz_res.content)
    with zipfile.ZipFile(cbz_file, "r") as zf:
        assert len(zf.namelist()) == 1

    assert client.get("/api/harness/runs").status_code == 200
    js = client.get("/api/jobs/status")
    assert js.status_code == 200 and isinstance(js.json().get("recent_logs"), list)
    hl = client.get("/api/health")
    assert hl.status_code == 200 and {"llm", "comfy", "fonts"} <= set(hl.json().keys())

    with patch("manga_remake.llm_client.LocalVLMClient.plan_page_edit", new_callable=AsyncMock) as mock_plan:
        mock_plan.return_value = PagePlan(
            page_role="story",
            scene_id="s1",
            scene_summary="Test story page",
            edit_prompt="Convert this manga page into a cinema photo.",
            negative_prompt="anime",
        )
        r = client.post("/api/jobs/analyze", json={"page_indices": [1], "auto_understand": False})
        assert r.status_code == 200


def test_detect_color_page_and_palette_isolation(tmp_path: Path) -> None:
    color_img = tmp_path / "cover.png"
    bw_img = tmp_path / "story.jpg"
    _make_sample_image(color_img, size=(200, 300), mode="RGB", color=(220, 80, 50))
    _make_sample_image(bw_img, size=(200, 300), mode="RGB", color=(140, 140, 140))

    is_col, col_ratio = detect_color_page(color_img)
    is_bw, bw_ratio = detect_color_page(bw_img)
    assert is_col is True and col_ratio > 0.9
    assert is_bw is False and bw_ratio == 0.0

    bm = BookMemory(
        chapters=[
            ChapterRecord(chapter_id="ch1", title="Beach", start_page=2, end_page=4),
            ChapterRecord(chapter_id="ch2", title="Track", start_page=5, end_page=7),
        ],
        characters=[
            CharacterProfile(
                char_id="akira",
                canonical_name="Akira Kase",
                chapter_ids=["ch1"],
                canonical_palette={"beach_top": "cobalt blue", "beach_bottoms": "white"},
            ),
            CharacterProfile(
                char_id="rival",
                canonical_name="Track Rival",
                chapter_ids=["ch2"],
                canonical_palette={"singlet": "crimson red"},
            ),
        ],
    )
    pages = [PageRecord(index=i, filename=f"{i:03d}.jpg", source_path=str(bw_img)) for i in range(8)]
    txt = bm.build_context_slice(2, pages).to_prompt_text("en")
    assert "cobalt blue" in txt
    assert "Color-page palette evidence" in txt
    assert "crimson red" not in txt


@pytest.mark.asyncio
async def test_understand_book_auto_includes_color_pages(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out_root = tmp_path / "out"
    _make_sample_image(manga / "000.png", size=(200, 300), mode="RGB", color=(210, 60, 40))
    _make_sample_image(manga / "001.jpg", size=(200, 300), mode="RGB", color=(40, 110, 220))
    _make_sample_image(manga / "002.jpg", size=(200, 300), mode="RGB", color=(180, 180, 180))
    _make_sample_image(manga / "003.jpg", size=(200, 300), mode="RGB", color=(200, 200, 200))

    manifest = open_or_create_project(manga, out_root)
    from manga_remake.pipeline import MangaPipeline
    pipe = MangaPipeline(AppConfig(output_root=str(out_root), understand_chunk_size=4), manifest)

    captured_chunks: list[list[tuple]] = []

    async def fake_scan(chunk_pages, total_pages, prev_chunk_state="", max_side=1024):
        captured_chunks.append(chunk_pages)
        return [
            PageScanNote(
                page_index=int(item[0]),
                page_role="cover" if int(item[0]) < 2 else "story",
                is_color_page=bool(item[3]),
                color_palette_observations=["top=cobalt blue"] if item[3] else [],
            )
            for item in chunk_pages
        ], "state"

    async def fake_synth(page_notes, manual_notes="", target_languages=None):
        return BookMemory(
            scanned_pages=[n.page_index for n in page_notes],
            page_notes=page_notes,
            chapters=[ChapterRecord(chapter_id="ch1", title="Story", start_page=2, end_page=3)],
            characters=[
                CharacterProfile(
                    char_id="hero",
                    canonical_name="Hero",
                    chapter_ids=["ch1"],
                    canonical_palette={"top": "cobalt blue"},
                )
            ],
        )

    with patch.object(pipe.vlm, "scan_pages_chunk", side_effect=fake_scan), \
         patch.object(pipe.vlm, "synthesize_book_memory", side_effect=fake_synth):
        mem = await pipe.understand_book([2, 3], force=True)

    assert mem.color_reference_pages == [0, 1]
    scanned_indices = [int(item[0]) for chunk in captured_chunks for item in chunk]
    assert scanned_indices == [0, 1, 2, 3]
    color_flags = {int(item[0]): bool(item[3]) for chunk in captured_chunks for item in chunk}
    assert color_flags == {0: True, 1: True, 2: False, 3: False}


@pytest.mark.asyncio
async def test_plan_page_edit_attaches_numbered_panel_crops(tmp_path: Path) -> None:
    from manga_remake.llm_client import LocalVLMClient
    from manga_remake.memory import ContextSlice
    from manga_remake.panels import DetectedPanel
    from manga_remake.styles import get_style

    page_path = tmp_path / "002.jpg"
    _make_sample_image(page_path, size=(400, 600), mode="RGB", color=(200, 200, 200))
    panels = [
        DetectedPanel(panel_index=1, bbox=[0, 0, 400, 280], norm_bbox=[0.0, 0.0, 1.0, 0.467]),
        DetectedPanel(panel_index=2, bbox=[0, 300, 400, 600], norm_bbox=[0.0, 0.5, 1.0, 1.0]),
    ]
    vlm = LocalVLMClient()
    captured_msgs: list = []

    async def fake_chat(messages, max_tokens=1600, temperature=None):
        captured_msgs.append(messages)
        return {
            "page_role": "story",
            "scene_id": "s1",
            "edit_prompt": "Faithfully re-render <image1> 1:1.",
            "panel_breakdown": [
                {"panel_index": 1, "indoor_or_outdoor": "outdoor", "edit_prompt": "Faithfully re-render <image1> 1:1."},
                {"panel_index": 2, "indoor_or_outdoor": "indoor", "edit_prompt": "Faithfully re-render <image1> 1:1."},
            ],
        }

    with patch.object(vlm, "chat_json", side_effect=fake_chat):
        plan = await vlm.plan_page_edit(
            page_path=page_path,
            page_index=2,
            total_pages=10,
            style=get_style("cinematic_live_action"),
            text_mode=TextMode.TRANSLATE_RETYPESET,
            context_slice=ContextSlice(page_index=2),
            detected_panels=panels,
        )

    assert len(plan.panel_breakdown) == 2
    user_parts = captured_msgs[0][1]["content"]
    img_parts = [p for p in user_parts if p.get("type") == "image_url"]
    assert len(img_parts) == 3  # 1 full page + 2 numbered panel crops
    labels = [p.get("text", "") for p in user_parts if p.get("type") == "text"]
    assert any("Panel 1 Crop" in t for t in labels)
    assert any("Panel 2 Crop" in t for t in labels)


def test_build_flux3_klein_workflow_and_model_select() -> None:
    from manga_remake.workflows import build_flux3_klein_workflow

    obj_info = {
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [["other.safetensors", "flux3-image-klein-int8-convrot.safetensors"]]
                }
            }
        },
        "CLIPLoader": {"input": {"required": {"clip_name": [["qwen3vl_4b_fp8_scaled.safetensors"]]}}},
        "VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}},
        "LoraLoaderModelOnly": {
            "input": {"required": {"lora_name": [[r"Flux3\flux-3-image-klein-consistency.safetensors"]]}}
        },
    }
    models = auto_select_models(obj_info, AppConfig(workflow_preset="flux3_klein"))
    assert models.unet_name == "flux3-image-klein-int8-convrot.safetensors"
    assert models.clip_name == "qwen3vl_4b_fp8_scaled.safetensors"
    assert models.vae_name == "flux2-vae.safetensors"
    assert models.lora_name == r"Flux3\flux-3-image-klein-consistency.safetensors"

    wf = build_flux3_klein_workflow(
        models=models,
        prompt="Faithfully re-render <image1> 1:1",
        page_image_name="p1.png",
        ref_image_name="scene.png",
        extra_ref_image_names=["char.png"],
        seed=7,
        steps=16,
        cfg=1.0,
        resolution=1024,
    )
    assert wf["4"]["inputs"]["type"] == "flux3"
    assert wf["9"]["class_type"] == "ReferenceMultiLatent"
    assert wf["9"]["inputs"]["resolution"] == "resize"
    assert wf["9"]["inputs"]["resolution.megapixels"] == 1.0
    assert wf["9"]["inputs"]["images.image0"] == ["6", 0]
    assert wf["9"]["inputs"]["images.image1"] == ["12", 0]
    assert wf["9"]["inputs"]["images.image2"] == ["20", 0]
    assert wf["10"]["inputs"]["latent_image"] == ["9", 2]


@pytest.mark.asyncio
async def test_character_age_deduction_and_panel_continuity_transition(tmp_path: Path) -> None:
    from manga_remake.llm_client import LocalVLMClient
    from manga_remake.memory import ContextSlice
    from manga_remake.styles import get_style

    page_path = tmp_path / "003.jpg"
    _make_sample_image(page_path, size=(400, 600), mode="RGB", color=(180, 180, 180))
    akira = CharacterProfile(
        char_id="akira",
        canonical_name="加濑晶 / Akira Kase",
        chapter_ids=["ch1"],
        age_and_life_stage="16-17yo Japanese high school 2nd-year student (youthful teenage face)",
        affiliation_or_role="Nishizawa High School beach volleyball player",
        evidence_quotes=["西澤高的加瀨晶", "升上二年級的時候"],
    )
    sl = ContextSlice(page_index=3, characters=[akira])
    prompt_txt = sl.to_prompt_text("zh-CN")
    assert "Age/Stage (STRICT): 16-17yo Japanese high school" in prompt_txt
    assert "Nishizawa High School beach volleyball player" in prompt_txt
    assert "西澤高的加瀨晶" in prompt_txt

    vlm = LocalVLMClient()
    with patch.object(vlm, "chat_json", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "page_role": "story",
            "scene_id": "ch1_s1",
            "edit_prompt": "Faithfully re-render <image1> 1:1.",
            "negative_prompt": "anime",
            "panel_breakdown": [
                {
                    "panel_index": 1,
                    "indoor_or_outdoor": "outdoor",
                    "scene_group": "outdoor_beach_court",
                    "transition_from_prev": "start",
                    "continuity_note": "Outdoor beach match closeup.",
                    "edit_prompt": "Faithfully re-render <image1> 1:1.",
                },
                {
                    "panel_index": 2,
                    "indoor_or_outdoor": "indoor",
                    "scene_group": "indoor_clubroom",
                    "transition_from_prev": "hard_scene_cut",
                    "continuity_note": "Hard cut from outdoor court to indoor clubroom.",
                    "edit_prompt": "Faithfully re-render <image1> 1:1.",
                },
            ],
        }
        plan = await vlm.plan_page_edit(
            page_path=page_path,
            page_index=3,
            total_pages=10,
            style=get_style("cinematic_live_action"),
            text_mode=TextMode.TRANSLATE_RETYPESET,
            context_slice=sl,
        )

    # Whole-chapter teen character must NOT inject unrelated anti-aging negatives onto every panel.
    assert "middle-aged woman" not in plan.negative_prompt
    assert plan.panel_breakdown[0].scene_group == "outdoor_beach_court"
    assert plan.panel_breakdown[1].scene_group == "indoor_clubroom"
    assert plan.panel_breakdown[1].transition_from_prev == "hard_scene_cut"


def test_panel_character_anchor_isolation_and_gender_guard() -> None:
    from manga_remake.memory import PanelActor, PanelDetail, apply_panel_gender_negatives
    from manga_remake.pipeline import resolve_panel_character_anchor_key

    bm = BookMemory(
        characters=[
            CharacterProfile(
                char_id="akira_kase",
                canonical_name="加濑晶 / Akira Kase",
                aliases=["加瀬晶"],
                chapter_ids=["ch1"],
                gender_and_pronouns="female (she/her)",
            ),
            CharacterProfile(
                char_id="male_photo",
                canonical_name="摄影师男主 / Male Photographer",
                chapter_ids=["ch1"],
                gender_and_pronouns="male (he/him)",
            ),
        ]
    )

    # Solo confirmed male actor resolves strictly by char_id, never inheriting female anchor.
    male_panel = PanelDetail(
        panel_index=2,
        actors=[PanelActor(char_id="male_photo", resolution="confirmed")],
        characters_in_panel=["摄影师男主 / Male Photographer"],
        subject_gender="male",
        characters_and_outfits=["male student in sweatshirt"],
    )
    assert resolve_panel_character_anchor_key("ch1", male_panel, bm) == "ch1:male_photo"

    # Fuzzy substring name without actors[] is now safely rejected (zero fuzzy matching!).
    fuzzy_panel = PanelDetail(
        panel_index=2,
        characters_in_panel=["Male Photographer"],
        subject_gender="male",
    )
    assert resolve_panel_character_anchor_key("ch1", fuzzy_panel, bm) == ""

    # Gender mismatch between BookMemory profile and panel subject_gender returns "".
    mismatch_panel = PanelDetail(
        panel_index=2,
        actors=[PanelActor(char_id="akira_kase", resolution="confirmed")],
        subject_gender="male",
    )
    assert resolve_panel_character_anchor_key("ch1", mismatch_panel, bm) == ""

    # Empty panel or scenery-only panel never falls back to page.characters_present[0].
    empty_panel = PanelDetail(panel_index=3, characters_in_panel=[], subject_gender="none")
    assert resolve_panel_character_anchor_key("ch1", empty_panel, bm) == ""
    assert resolve_panel_character_anchor_key("ch1", None, bm) == ""

    # Exact legacy alias match inside same chapter still resolves cleanly.
    akira_panel = PanelDetail(
        panel_index=4,
        characters_in_panel=["加瀬晶"],
        subject_gender="female",
    )
    assert resolve_panel_character_anchor_key("ch1", akira_panel, bm) == "ch1:akira_kase"

    # apply_panel_gender_negatives enforces anti-feminization on male panels only.
    male_neg = apply_panel_gender_negatives("blurry, middle-aged woman, 30s woman", male_panel)
    assert "middle-aged man" in male_neg
    assert "older man" in male_neg
    assert "middle-aged woman" not in male_neg
    assert "woman" in male_neg.split(", ")
    assert "girl" in male_neg.split(", ")
    assert "female face" in male_neg
    assert "breasts" in male_neg

    fem_neg = apply_panel_gender_negatives("blurry, middle-aged woman", akira_panel)
    assert fem_neg == "blurry, middle-aged woman"


@pytest.mark.asyncio
async def test_plan_page_edit_parses_cast_and_subject_gender(tmp_path: Path) -> None:
    from manga_remake.llm_client import LocalVLMClient
    from manga_remake.memory import ContextSlice
    from manga_remake.styles import get_style

    page_path = tmp_path / "003_cast.jpg"
    _make_sample_image(page_path, size=(400, 600), mode="RGB", color=(180, 180, 180))
    vlm = LocalVLMClient()
    with patch.object(vlm, "chat_json", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "page_role": "story",
            "scene_id": "ch1_s2",
            "edit_prompt": "Faithfully re-render <image1> 1:1.",
            "panel_breakdown": [
                {
                    "panel_index": 2,
                    "indoor_or_outdoor": "indoor",
                    "characters_in_panel": ["Male Photographer"],
                    "subject_gender": "male",
                    "edit_prompt": "Faithfully re-render <image1> 1:1.",
                }
            ],
        }
        plan = await vlm.plan_page_edit(
            page_path=page_path,
            page_index=3,
            total_pages=10,
            style=get_style("cinematic_live_action"),
            text_mode=TextMode.TRANSLATE_RETYPESET,
            context_slice=ContextSlice(page_index=3),
        )

    assert plan.panel_breakdown[0].characters_in_panel == ["Male Photographer"]
    assert plan.panel_breakdown[0].subject_gender == "male"
