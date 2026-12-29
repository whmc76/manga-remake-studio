"""Deterministic regression tests for Astra-co-designed v3 Director, Gate, Repair & Harness."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from manga_remake.config import AppConfig
from manga_remake.director import (
    BackendCapabilities,
    compile_panel_prompt,
    infer_backend_capabilities,
    resolve_panel_character_anchor_key,
    validate_director_plan,
)
from manga_remake.harness import MangaRemakeHarness
from manga_remake.harness.tools import ToolRegistry, ToolSpec, build_manga_tools
from manga_remake.llm_client import LocalVLMClient, PagePlan
from manga_remake.memory import (
    BookMemory,
    ChapterRecord,
    CharacterProfile,
    GlossaryEntry,
    PanelActor,
    PanelArtifact,
    PanelDetail,
    SceneRecord,
)
from manga_remake.panels import DetectedPanel, detect_manga_panels
from manga_remake.pipeline import MangaPipeline, open_or_create_project
from manga_remake.workflows import ResolvedModels
from manga_remake.server import create_app


def _make_two_panel_manga(path: Path, size: tuple[int, int] = (400, 600)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, size[0] - 20, size[1] // 2 - 20], fill=(120, 120, 120), outline=(0, 0, 0), width=4)
    draw.rectangle([20, size[1] // 2 + 20, size[0] - 20, size[1] - 20], fill=(180, 180, 180), outline=(0, 0, 0), width=4)
    im.save(path, format="JPEG")


def _make_png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_map_missing_page_rejected(tmp_path: Path) -> None:
    p1 = tmp_path / "001.jpg"
    p2 = tmp_path / "002.jpg"
    _make_two_panel_manga(p1)
    _make_two_panel_manga(p2)
    vlm = LocalVLMClient()
    with patch.object(vlm, "chat_json", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "pages": [{"page_index": 0, "page_role": "story", "beat_summary": "only page 0"}],
            "chunk_state_summary": "x",
        }
        with pytest.raises(ValueError, match="omitted requested page_index"):
            await vlm.scan_pages_chunk([(0, p1, "001.jpg"), (1, p2, "002.jpg")], total_pages=2)


@pytest.mark.asyncio
async def test_map_duplicate_page_rejected(tmp_path: Path) -> None:
    p1 = tmp_path / "001.jpg"
    p2 = tmp_path / "002.jpg"
    _make_two_panel_manga(p1)
    _make_two_panel_manga(p2)
    vlm = LocalVLMClient()
    with patch.object(vlm, "chat_json", new_callable=AsyncMock) as mock_chat:
        mock_chat.return_value = {
            "pages": [
                {"page_index": 0, "page_role": "story"},
                {"page_index": 0, "page_role": "cover"},
            ],
            "chunk_state_summary": "x",
        }
        with pytest.raises(ValueError, match="duplicate page_index"):
            await vlm.scan_pages_chunk([(0, p1, "001.jpg"), (1, p2, "002.jpg")], total_pages=2)


@pytest.mark.asyncio
async def test_override_survives_reduce(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    manifest = open_or_create_project(manga, out)
    manifest.book_memory = BookMemory(
        chapters=[ChapterRecord(chapter_id="ch1", title="C1", start_page=0, end_page=0)],
        characters=[
            CharacterProfile(
                char_id="fan_guy",
                canonical_name="Fan Guy",
                chapter_ids=["ch1"],
                gender_and_pronouns="female (she/her)",
                gender_status="provisional",
            )
        ],
        glossary=[GlossaryEntry(source_term="西澤高", category="org", translations={"zh-CN": "西泽高"})],
    )
    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)
    pipe.update_character_override(
        "fan_guy",
        {"gender_and_pronouns": "male (he/him)", "gender_status": "confirmed"},
        reason="verified male in 004.jpg",
    )
    assert manifest.book_memory.character_by_id("fan_guy").gender_and_pronouns == "male (he/him)"

    # Re-run Reduce returning polluted female gender -> locked override MUST win!
    polluted_bm = BookMemory(
        chapters=[ChapterRecord(chapter_id="ch1", title="C1", start_page=0, end_page=0)],
        characters=[
            CharacterProfile(
                char_id="fan_guy",
                canonical_name="Fan Guy",
                chapter_ids=["ch1"],
                gender_and_pronouns="female (she/her)",
                gender_status="provisional",
            )
        ],
    )
    with patch.object(pipe.vlm, "scan_pages_chunk", new_callable=AsyncMock) as mock_scan, \
         patch.object(pipe.vlm, "synthesize_book_memory", new_callable=AsyncMock, return_value=polluted_bm):
        from manga_remake.memory import PageScanNote
        mock_scan.return_value = ([PageScanNote(page_index=0, page_role="story")], "s")
        bm = await pipe.understand_book([0], force=True)

    fixed = bm.character_by_id("fan_guy")
    assert fixed is not None
    assert fixed.gender_and_pronouns == "male (he/him)"
    assert fixed.gender_status == "confirmed"


def test_cross_chapter_multi_actor_and_conflict_anchor_rejected() -> None:
    bm = BookMemory(
        chapters=[ChapterRecord(chapter_id="ch1", title="C1", start_page=0, end_page=5)],
        characters=[
            CharacterProfile(char_id="ch2_girl", canonical_name="Other", chapter_ids=["ch2"], gender_and_pronouns="female", gender_status="confirmed"),
            CharacterProfile(char_id="akira", canonical_name="Akira", chapter_ids=["ch1"], gender_and_pronouns="female", gender_status="confirmed"),
            CharacterProfile(char_id="fan", canonical_name="Fan", chapter_ids=["ch1"], gender_and_pronouns="male", gender_status="conflict"),
        ],
    )
    # Cross-chapter character refused.
    p_cross = PanelDetail(panel_index=1, actors=[PanelActor(char_id="ch2_girl", resolution="confirmed")], subject_gender="female")
    assert resolve_panel_character_anchor_key("ch1", p_cross, bm) == ""

    # Multi-actor panel refused.
    p_multi = PanelDetail(
        panel_index=2,
        actors=[
            PanelActor(char_id="akira", resolution="confirmed"),
            PanelActor(char_id="fan", resolution="confirmed"),
        ],
        subject_gender="mixed",
    )
    assert resolve_panel_character_anchor_key("ch1", p_multi, bm) == ""

    # Conflicting gender_status refused.
    p_conflict = PanelDetail(panel_index=3, actors=[PanelActor(char_id="fan", resolution="confirmed")], subject_gender="male")
    assert resolve_panel_character_anchor_key("ch1", p_conflict, bm) == ""


@pytest.mark.asyncio
async def test_panel_index_mismatch_blocks_render_zero_gpu(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    manifest.pages[0].edit_prompt = "Fallback full-page prompt"
    # Intentionally mismatched panel_index (only 1 panel when layout detects 2).
    manifest.pages[0].panel_breakdown = [
        PanelDetail(panel_index=1, edit_prompt="Only panel 1")
    ]
    manifest.save()
    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=True), manifest)

    with patch.object(pipe.comfy, "probe", new_callable=AsyncMock) as mock_probe, \
         patch.object(pipe.comfy, "execute_workflow", new_callable=AsyncMock) as mock_exec, \
         patch.object(pipe.comfy, "free_vram", new_callable=AsyncMock, return_value=True), \
         patch.object(pipe.vlm, "unload_vram", new_callable=AsyncMock, return_value=True):
        mock_probe.return_value = {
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
        await pipe.render_pages([0], force=True)

    assert mock_exec.call_count == 0
    assert manifest.pages[0].status == "blocked"
    assert manifest.pages[0].gate_blocked is True
    assert "LAYOUT_MISMATCH" in manifest.pages[0].error


def test_klein_positive_reinforcement_and_actor_scoped_age() -> None:
    caps = infer_backend_capabilities(AppConfig(workflow_preset="flux3_klein", cfg=2.0))
    assert caps.supports_negative is False
    assert caps.effective_cfg == 1.0

    bm = BookMemory(
        characters=[
            CharacterProfile(char_id="akira", canonical_name="Akira", chapter_ids=["ch1"], gender_and_pronouns="female", life_stage="high_school_student", gender_status="confirmed"),
            CharacterProfile(char_id="coach", canonical_name="Coach", chapter_ids=["ch1"], gender_and_pronouns="male", life_stage="adult", gender_status="confirmed"),
        ]
    )
    male_panel = PanelDetail(panel_index=2, actors=[PanelActor(char_id="coach", resolution="confirmed")], subject_gender="male")
    male_prompt = compile_panel_prompt("Render <image1>.", panel=male_panel, memory=bm, backend=caps)
    assert "MALE" in male_prompt
    assert "high school girl" not in male_prompt

    teen_panel = PanelDetail(panel_index=4, actors=[PanelActor(char_id="akira", resolution="confirmed")], subject_gender="female")
    teen_prompt = compile_panel_prompt("Render <image1>.", panel=teen_panel, memory=bm, backend=caps)
    assert "SUBJECT LIFE STAGE: high school student" in teen_prompt
    assert "FEMALE" in teen_prompt


@pytest.mark.asyncio
async def test_repair_one_panel_only_preserves_other_panel_hashes(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "003.jpg")
    manifest = open_or_create_project(manga, out)
    layout = detect_manga_panels(Path(manifest.pages[0].source_path))
    assert len(layout) == 2

    panel_dir = Path(manifest.output_dir) / "panels" / "0000_003"
    panel_dir.mkdir(parents=True, exist_ok=True)
    p1_bytes = _make_png_bytes((255, 0, 0))
    p2_bytes = _make_png_bytes((0, 0, 255))
    p1_file = panel_dir / "p01.png"
    p2_file = panel_dir / "p02.png"
    p1_file.write_bytes(p1_bytes)
    p2_file.write_bytes(p2_bytes)
    p1_sha = hashlib.sha256(p1_bytes).hexdigest()
    p2_sha = hashlib.sha256(p2_bytes).hexdigest()

    manifest.pages[0].edit_prompt = "page"
    manifest.pages[0].panel_breakdown = [
        PanelDetail(panel_index=layout[0].panel_index, edit_prompt="p1 prompt", bbox=layout[0].bbox),
        PanelDetail(panel_index=layout[1].panel_index, edit_prompt="p2 fixed male prompt", subject_gender="male", bbox=layout[1].bbox),
    ]
    manifest.pages[0].panel_artifacts = {
        layout[0].panel_index: PanelArtifact(panel_index=layout[0].panel_index, image_path=str(p1_file), image_sha256=p1_sha),
        layout[1].panel_index: PanelArtifact(panel_index=layout[1].panel_index, image_path=str(p2_file), image_sha256=p2_sha),
    }
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)
    new_p2 = _make_png_bytes((0, 255, 0))
    with patch.object(pipe.comfy, "probe", new_callable=AsyncMock) as mock_probe, \
         patch.object(pipe.comfy, "upload_image", new_callable=AsyncMock, return_value="u.png"), \
         patch.object(pipe.comfy, "execute_workflow", new_callable=AsyncMock, return_value=(new_p2, {})) as mock_exec, \
         patch.object(pipe.comfy, "free_vram", new_callable=AsyncMock, return_value=True), \
         patch.object(pipe.vlm, "unload_vram", new_callable=AsyncMock, return_value=True):
        mock_probe.return_value = {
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
        await pipe.repair_panels(0, [layout[1].panel_index])

    # EXACTLY 1 GPU workflow ran, P1 stayed byte-identical, P2 updated!
    assert mock_exec.call_count == 1
    assert hashlib.sha256(p1_file.read_bytes()).hexdigest() == p1_sha
    assert manifest.pages[0].panel_artifacts[layout[0].panel_index].image_sha256 == p1_sha
    assert hashlib.sha256(p2_file.read_bytes()).hexdigest() != p2_sha


@pytest.mark.asyncio
async def test_harness_rejects_out_of_phase_and_fake_verified_pages(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)

    # ToolRegistry enforces phase allowlist deterministically.
    reg = build_manga_tools(pipe)
    denied = await reg.call("render_pages_batch_gpu", {"page_indices": [0]}, allowed={"get_project_overview"})
    assert denied.ok is False
    assert "not allowed" in denied.summary

    # Fake verified_pages without inspecting/auditing output is downgraded to needs_review!
    with patch.object(pipe.vlm, "chat_with_tools", new_callable=AsyncMock) as mock_tools:
        mock_tools.return_value = {
            "content": "",
            "tool_calls": [
                {"id": "c1", "name": "finish_task", "arguments": {"summary": "All done!", "verified_pages": [0]}}
            ],
        }
        harness = MangaRemakeHarness(pipe, max_turns=3)
        summary = await harness.run(goal="Verify page 0", target_pages=[0])

    assert summary.status == "needs_review"
    assert summary.verified_pages == []


@pytest.mark.asyncio
async def test_auto_convert_forwards_extra_guidance(tmp_path: Path) -> None:
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)

    with patch.object(pipe, "analyze_pages", new_callable=AsyncMock) as mock_analyze, \
         patch.object(pipe, "translate_pages", new_callable=AsyncMock), \
         patch.object(pipe, "render_pages", new_callable=AsyncMock):
        await pipe.auto_convert([0], auto_understand=False, extra_guidance="Keep male flat chest")

    assert mock_analyze.call_args.kwargs["extra_guidance"] == "Keep male flat chest"


def test_api_character_override_panel_patch_and_audit_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "003.jpg")
    manifest = open_or_create_project(manga, out)
    manifest.book_memory = BookMemory(
        chapters=[ChapterRecord(chapter_id="ch1", title="C1", start_page=0, end_page=0)],
        characters=[
            CharacterProfile(char_id="fan", canonical_name="Fan", chapter_ids=["ch1"], gender_and_pronouns="female")
        ],
    )
    layout = detect_manga_panels(Path(manifest.pages[0].source_path))
    manifest.pages[0].chapter_id = "ch1"
    manifest.pages[0].edit_prompt = "Fallback full page prompt"
    manifest.pages[0].panel_breakdown = [
        PanelDetail(panel_index=dp.panel_index, edit_prompt="ok", bbox=dp.bbox) for dp in layout
    ]
    manifest.save()

    monkeypatch.setattr("manga_remake.server.save_config", lambda _cfg: None)
    monkeypatch.setattr("manga_remake.server.load_config", lambda: AppConfig(output_root=str(out)))

    app = create_app()
    client = TestClient(app)
    r = client.post("/api/projects/open", json={"path": str(manga)})
    assert r.status_code == 200

    r = client.patch(
        "/api/project/characters/fan",
        json={"fields": {"gender_and_pronouns": "male (he/him)", "gender_status": "confirmed"}, "reason": "manual"},
    )
    assert r.status_code == 200
    assert r.json()["character"]["gender_and_pronouns"] == "male (he/him)"

    p_idx = layout[0].panel_index
    r = client.patch(
        f"/api/project/pages/0/panels/{p_idx}",
        json={"patch": {"subject_gender": "male", "actors": [{"char_id": "fan", "resolution": "confirmed"}]}},
    )
    assert r.status_code == 200
    assert r.json()["panel"]["subject_gender"] == "male"

    r = client.get("/api/project/pages/0/audit")
    assert r.status_code == 200
    assert r.json()["gate"]["passed"] is True


def test_defaults_stay_inside_project_folder() -> None:
    from manga_remake.config import CONFIG_DIR, default_output_root, default_project_root

    proj = default_project_root().resolve()
    out = Path(AppConfig().output_root).resolve()
    cfg_dir = CONFIG_DIR.resolve()
    assert out == (proj / "outputs").resolve()
    assert out == default_output_root().resolve()
    assert cfg_dir == (proj / ".manga-remake").resolve()
    assert Path.home().resolve() not in out.parents
    assert Path.home().resolve() not in cfg_dir.parents


@pytest.mark.asyncio
async def test_local_vlm_probe_falls_back_from_dead_loopback_port() -> None:
    import httpx

    seen_urls: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, body: dict) -> None:
            self.status_code = status_code
            self._body = body

        def json(self) -> dict:
            return self._body

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, headers=None):
            seen_urls.append(url)
            if ":30500/" in url:
                return FakeResp(200, {"data": [{"id": "ggg/qwen3.8:27b"}]})
            raise httpx.ConnectError("refused")

    with patch("manga_remake.llm_client.httpx.AsyncClient", FakeAsyncClient):
        local_client = LocalVLMClient(base_url="http://127.0.0.1:8088/v1", model="qwen4-35b-heretic-v3")
        info = await local_client.probe()
        assert info["ok"] is True
        assert info["base_url"] == "http://127.0.0.1:30500/v1"
        assert info["active_model"] == "ggg/qwen3.8:27b"

        seen_urls.clear()
        remote_client = LocalVLMClient(base_url="https://api.example.com/v1", model="remote-m")
        r_info = await remote_client.probe()
        assert r_info["ok"] is False
        assert seen_urls == ["https://api.example.com/v1/models"]


@pytest.mark.asyncio
async def test_single_system_message_only_at_index_zero(tmp_path: Path) -> None:
    from manga_remake.harness import ContextManager
    from manga_remake.llm_client import _normalize_single_system_message

    # 1. Defensive normalizer folds mid-conversation system messages into index 0.
    normalized = _normalize_single_system_message(
        [
            {"role": "system", "content": "Base"},
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "State"},
        ]
    )
    assert [m["role"] for m in normalized] == ["system", "user"]
    assert "Base" in normalized[0]["content"] and "State" in normalized[0]["content"]

    # 2. ContextManager compaction never inserts a second system message.
    ctx = ContextManager("Sys", compact_threshold_chars=4000, keep_recent_messages=4)
    for i in range(10):
        ctx.append({"role": "user", "content": f"message {i} " + ("x" * 500)})
    vlm = LocalVLMClient()
    with patch.object(vlm, "chat_json", new_callable=AsyncMock, return_value={"summary": "ok"}):
        compacted = await ctx.compact_if_needed(vlm)
    assert compacted is True
    assert [i for i, m in enumerate(ctx.messages) if m.get("role") == "system"] == [0]
    assert "Compacted Working Memory" in ctx.messages[1]["content"]

    # 3. MangaRemakeHarness merges [Director Run State] into messages[0] only.
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)
    captured: list[list[dict]] = []

    async def fake_chat_tools(messages, tools, max_tokens=1600, temperature=None):
        captured.append(messages)
        return {"content": "done", "tool_calls": []}

    with patch.object(pipe.vlm, "chat_with_tools", side_effect=fake_chat_tools):
        harness = MangaRemakeHarness(pipe, max_turns=2)
        await harness.run(goal="Check system role", target_pages=[0])

    assert len(captured) == 1
    sys_indices = [i for i, m in enumerate(captured[0]) if m.get("role") == "system"]
    assert sys_indices == [0]
    assert "[Director Run State]" in captured[0][0]["content"]


def test_sfx_erasure_positive_and_negative_with_conflict_guard() -> None:
    from manga_remake.memory import sanitize_negative_prompt

    p_clean = PanelDetail(panel_index=1, action="removing skirt in room", edit_prompt="Clean bare skin and plain fabric.")
    neg = "tattoo, red tattoo, emblem, underwear emblem, kana, sound effects, blurry"
    kept = sanitize_negative_prompt(neg, [p_clean])
    assert "tattoo" in kept and "emblem" in kept and "underwear emblem" in kept

    # If a story panel genuinely depicts a tattoo or emblem, strip that conflicting negative only.
    p_real = PanelDetail(panel_index=2, action="wearing a badge emblem near a dragon tattoo", edit_prompt="Real emblem and tattoo.")
    filtered = sanitize_negative_prompt(neg, [p_real])
    assert "tattoo" not in filtered
    assert "emblem" not in filtered
    assert "kana" in filtered

    compiled = compile_panel_prompt("Render <image1>.", panel=p_clean, erase_sfx=True)
    assert "speech bubbles and sfx" in compiled.lower()
    assert "preserving real props" in compiled.lower()


def test_panel_splitter_handles_minor_gutter_crossing(tmp_path: Path) -> None:
    # Strict pure-white gutter rule: must NOT slice through overlapping limbs/ink across gutters.
    p = tmp_path / "crossing.jpg"
    im = Image.new("RGB", (600, 900), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, 580, 420], fill=(90, 90, 90), outline=(0, 0, 0), width=4)
    draw.rectangle([20, 460, 580, 880], fill=(110, 110, 110), outline=(0, 0, 0), width=4)
    draw.rectangle([280, 390, 315, 490], fill=(30, 30, 30))
    im.save(p, format="JPEG")

    panels = detect_manga_panels(p)
    assert len(panels) == 1


def test_panel_splitter_rejects_extreme_aspect_ratio(tmp_path: Path) -> None:
    # Narrow tall side strip (AR > 3.0) would distort anatomy in ComfyUI -> fall back to full page.
    p = tmp_path / "extreme_ar.jpg"
    im = Image.new("RGB", (600, 900), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, 180, 880], fill=(90, 90, 90), outline=(0, 0, 0), width=4)
    draw.rectangle([210, 20, 580, 880], fill=(110, 110, 110), outline=(0, 0, 0), width=4)
    im.save(p, format="JPEG")

    panels = detect_manga_panels(p)
    assert len(panels) == 1
    assert panels[0].norm_bbox == [0.0, 0.0, 1.0, 1.0]


def test_detect_language_ignores_stray_sfx_kana_and_skips_zh_variant_translation() -> None:
    from manga_remake.translator import (
        detect_language_from_texts,
        detect_language_hint_from_name,
        is_zh_variant_pair,
    )

    # Stray Japanese SFX kana inside Chinese dialogue must NOT flip detected language to 'ja'.
    assert detect_language_from_texts(["沒想到加瀨同學真的是那副德行 ザッ 竟然穿來了 ちゅ"]) == "zh-TW"
    assert detect_language_from_texts(["这场比赛我也去看了哦，真是漂亮的一球！ ザッ"]) == "zh-CN"
    assert is_zh_variant_pair("zh-TW", "zh-CN") is True
    assert is_zh_variant_pair("ja", "zh-CN") is False
    assert detect_language_hint_from_name("[マグロ] Cracked Crystal [中国翻訳]") == "zh-CN"


@pytest.mark.asyncio
async def test_understand_book_retries_individually_on_batch_omission(tmp_path: Path) -> None:
    from manga_remake.memory import PageScanNote

    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out), understand_chunk_size=2), manifest)

    calls: list[list[int]] = []

    async def fake_scan(chunk_pages, total_pages, prev_chunk_state="", max_side=768):
        idxs = [int(c[0]) for c in chunk_pages]
        calls.append(idxs)
        if len(idxs) > 1:
            raise ValueError("scan_pages_chunk omitted requested page_index(es): [1]")
        return [PageScanNote(page_index=idxs[0], page_role="story", beat_summary=f"p{idxs[0]}")], "state"

    with patch.object(pipe.vlm, "scan_pages_chunk", side_effect=fake_scan), \
         patch.object(pipe.vlm, "synthesize_book_memory", new_callable=AsyncMock, return_value=BookMemory(book_title="T")) as mock_synth:
        await pipe.understand_book([0, 1], force=True)

    assert calls == [[0, 1], [0], [1]]
    assert [n.page_index for n in mock_synth.call_args.kwargs["page_notes"]] == [0, 1]


def test_sanitize_negative_prompt_keeps_scissors_when_edit_prompt_forbids_them() -> None:
    from manga_remake.memory import sanitize_negative_prompt

    p = PanelDetail(
        panel_index=1,
        action="boy smiling while looking at girl adjusting skirt",
        characters_and_outfits=["boy in white sweatshirt", "girl in pleated skirt"],
        edit_prompt="Clean empty hands; never draw scissors, no tattoo, erase red emblem.",
    )
    neg = "scissors, tattoo, underwear emblem, blurry"
    kept = sanitize_negative_prompt(neg, [p])
    assert "scissors" in kept
    assert "tattoo" in kept
    assert "underwear emblem" in kept

    p_neg_action = PanelDetail(
        panel_index=2,
        action="empty hands without scissors, clean bare skin with no tattoo",
    )
    kept2 = sanitize_negative_prompt(neg, [p_neg_action])
    assert "scissors" in kept2
    assert "tattoo" in kept2


def test_is_scene_anchor_compatible_blocks_wide_to_closeup_and_area_mismatch() -> None:
    from manga_remake.director import is_scene_anchor_compatible

    p_wide = PanelDetail(
        panel_index=1,
        action="wide shot of two people on a bed in an indoor bedroom",
        edit_prompt="Faithfully re-render <image1> 1:1 as wide bed shot.",
    )
    p_closeup = PanelDetail(
        panel_index=2,
        action="extreme close-up of a flushed face sweating",
        edit_prompt="Faithfully re-render <image1> 1:1 as extreme close-up.",
    )
    p_mid = PanelDetail(
        panel_index=3,
        action="medium shot of two people talking in bedroom",
        edit_prompt="Faithfully re-render <image1> 1:1 as medium shot.",
    )

    # Wide -> closeup MUST be blocked.
    assert is_scene_anchor_compatible(
        [0, 0, 1000, 900], [500, 950, 980, 1450], p_wide, p_closeup, ["akira"], ["akira"]
    ) is False
    # Area ratio > 2.2 MUST be blocked even without closeup keyword.
    assert is_scene_anchor_compatible(
        [0, 0, 1000, 900], [500, 950, 900, 1300], p_wide, p_mid, ["akira"], ["akira"]
    ) is False
    # Aspect ratio > 1.45 MUST be blocked.
    assert is_scene_anchor_compatible(
        [0, 0, 900, 400], [0, 450, 400, 900], p_wide, p_mid, ["akira"], ["akira"]
    ) is False
    # Compatible medium/wide shots with matching actors PASS.
    assert is_scene_anchor_compatible(
        [0, 0, 600, 500], [0, 520, 560, 1000], p_wide, p_mid, ["akira"], ["akira"]
    ) is True
    # Different actor set blocked.
    assert is_scene_anchor_compatible(
        [0, 0, 600, 500], [0, 520, 560, 1000], p_wide, p_mid, ["akira", "fan"], ["akira"]
    ) is False


def test_typesetter_no_overlap_nudge_on_vertical_bubbles_and_panel_clamping() -> None:
    from manga_remake.translator import BubbleItem
    from manga_remake.typesetter import _prepare_bubble_rects

    b1 = BubbleItem(id="b1", bbox=[0.30, 0.70, 0.44, 0.90], orientation="vertical", source_text="加瀨同學")
    b2 = BubbleItem(id="b2", bbox=[0.38, 0.72, 0.50, 0.88], orientation="vertical", source_text="好厲害")
    prepared = _prepare_bubble_rects(
        [b1, b2],
        target_language="zh-CN",
        img_w=1000,
        img_h=1000,
        panel_bboxes=[[0, 650, 520, 980], [540, 650, 980, 980]],
    )
    assert len(prepared) == 2
    assert prepared[0]["rebalanced"] is False
    assert prepared[1]["rebalanced"] is False
    # Vertical untouched bubbles MUST stay at their exact original bbox (zero nudge drift!).
    assert prepared[0]["rect"] == pytest.approx([300.0, 700.0, 440.0, 900.0])
    assert prepared[1]["rect"] == pytest.approx([380.0, 720.0, 500.0, 880.0])

    # Rebalanced English horizontal bubbles MUST stay clamped inside their owning panel.
    b_en = BubbleItem(id="be", bbox=[0.40, 0.70, 0.49, 0.92], orientation="vertical", source_text="Hello there friend!")
    prep_en = _prepare_bubble_rects(
        [b_en],
        target_language="en",
        img_w=1000,
        img_h=1000,
        panel_bboxes=[[0, 650, 520, 980], [540, 650, 980, 980]],
    )
    assert prep_en[0]["rebalanced"] is True
    r = prep_en[0]["rect"]
    assert r[0] >= 12.0 and r[2] <= 520.0 and r[1] >= 650.0 and r[3] <= 980.0


def test_composite_original_bubbles_from_source_preserves_crisp_text_at_exact_coords(tmp_path: Path) -> None:
    from manga_remake.typesetter import composite_original_bubbles_from_source

    src = tmp_path / "src.png"
    base = tmp_path / "base.png"
    out = tmp_path / "out.png"

    im_src = Image.new("RGB", (600, 800), (80, 80, 80))
    ds = ImageDraw.Draw(im_src)
    # Draw a crisp enclosed white speech bubble with dark black text strokes inside.
    ds.ellipse([100, 120, 240, 320], fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    for y in range(160, 280, 18):
        ds.rectangle([155, y, 185, y + 8], fill=(0, 0, 0))
    im_src.save(src, format="PNG")

    # Clean base image is solid warm orange (no text, no bubble).
    im_base = Image.new("RGB", (600, 800), (220, 130, 60))
    im_base.save(base, format="PNG")

    out_path, pasted = composite_original_bubbles_from_source(
        source_path=src,
        base_image_path=base,
        output_path=out,
        seed_boxes=[[100 / 600, 120 / 800, 240 / 600, 320 / 800]],
    )
    assert out_path.exists()
    assert pasted == 1

    res = Image.open(out_path).convert("RGB")
    # Inside bubble white region -> white preserved; inside text stroke -> black preserved; outside -> base orange untouched!
    assert res.getpixel((130, 200))[0] > 230
    assert res.getpixel((170, 164))[0] < 40
    assert res.getpixel((400, 400)) == (220, 130, 60)


@pytest.mark.asyncio
async def test_plan_pages_batch_and_plan_whole_book_skips_same_lang_vlm_ocr(tmp_path: Path) -> None:
    from manga_remake.llm_client import PagePlan
    from manga_remake.memory import UNDERSTANDING_VERSION, ChapterRecord, PageScanNote

    manga = tmp_path / "manga [中国翻訳]"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)
    manifest.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Story", start_page=0, end_page=1)]
    manifest.book_memory.page_notes = [
        PageScanNote(page_index=0, page_role="story", scan_level="deep"),
        PageScanNote(page_index=1, page_role="story", scan_level="deep"),
    ]
    manifest.book_memory.scanned_pages = [0, 1]
    manifest.book_memory.source_language = "zh-TW"
    manifest.book_memory.understanding_complete = True
    manifest.book_memory.understanding_version = UNDERSTANDING_VERSION
    manifest.book_memory.source_fingerprint = pipe._source_fingerprint()
    manifest.book_memory.understanding_revision = "rev_test_1"
    manifest.target_language = "zh-CN"
    manifest.save()

    def _fake_plan(idx: int) -> PagePlan:
        return PagePlan(
            page_role="story",
            chapter_id="ch1",
            scene_id="s1",
            dialogue_read=["加瀨同學好厲害"],
            bubble_boxes=[[0.1, 0.1, 0.25, 0.3]],
            panel_breakdown=[
                PanelDetail(panel_index=1, edit_prompt="Faithfully re-render <image1> 1:1 as panel 1."),
                PanelDetail(panel_index=2, edit_prompt="Faithfully re-render <image1> 1:1 as panel 2."),
            ],
            edit_prompt=f"Full page {idx}",
        )

    with patch.object(
        pipe.vlm,
        "plan_pages_batch",
        new_callable=AsyncMock,
        return_value={0: _fake_plan(0), 1: _fake_plan(1)},
    ) as mock_batch, patch.object(
        pipe.vlm,
        "plan_page_edit",
        new_callable=AsyncMock,
        side_effect=[_fake_plan(0), _fake_plan(1)],
    ) as mock_single:
        summary = await pipe.plan_whole_book(page_indices=[0, 1], batch_size=4)

    # Multi-panel pages MUST route to plan_page_edit (with crops) so panel order never scrambles.
    assert mock_batch.call_count == 0
    assert mock_single.call_count == 2
    assert summary["planned"] == 2
    assert summary["gate_blocked"] == []
    assert manifest.pages[0].bubble_boxes == [[0.1, 0.1, 0.25, 0.3]]

    # Same-language translate_pages MUST skip VLM OCR completely (0 calls, 0.0s)!
    with patch("manga_remake.pipeline.extract_and_translate_bubbles", new_callable=AsyncMock) as mock_ocr:
        await pipe.translate_pages([0, 1], target_language="zh-CN", force=False, auto_retypeset=False)
    assert mock_ocr.call_count == 0
    assert manifest.pages[0].elapsed_translate_s == 0.0


def test_api_plan_book_endpoint_and_bubbles_user_edited_flag(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from manga_remake import server

    monkeypatch.setattr(server, "save_config", lambda _cfg: None)
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    cfg = AppConfig(output_root=str(out))
    app = server.create_app(initial_config=cfg)
    client = TestClient(app)

    r_open = client.post("/api/projects/open", json={"path": str(manga)})
    assert r_open.status_code == 200

    # Updating bubbles marks bubbles_user_edited = True.
    r_bub = client.put(
        "/api/project/pages/0/bubbles",
        json={"bubbles": [{"id": "b1", "bbox": [0.1, 0.1, 0.2, 0.3], "source_text": "hi", "translations": {"zh-CN": "嗨"}}]},
    )
    assert r_bub.status_code == 200
    assert r_bub.json()["page"]["bubbles_user_edited"] is True

    # /api/jobs/plan-book route exists and starts the job cleanly.
    with patch.object(
        MangaPipeline,
        "plan_whole_book",
        new_callable=AsyncMock,
        return_value={"total": 1, "planned": 1, "gate_blocked": []},
    ):
        r_plan = client.post("/api/jobs/plan-book", json={"page_indices": [0], "force": False})
    assert r_plan.status_code == 200
    assert r_plan.json()["kind"] == "plan_book"


def test_server_auto_restores_last_opened_project(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from manga_remake import server

    saved_cfgs: list[AppConfig] = []
    monkeypatch.setattr(server, "save_config", lambda cfg: saved_cfgs.append(cfg.model_copy(deep=True)))

    manga = tmp_path / "my_manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    cfg1 = AppConfig(output_root=str(out))
    client1 = TestClient(server.create_app(initial_config=cfg1))
    r_open = client1.post("/api/projects/open", json={"path": str(manga)})
    assert r_open.status_code == 200
    assert saved_cfgs and Path(saved_cfgs[-1].last_project_path).resolve() == manga.resolve()

    # Simulated restart: new app with saved config auto-opens the project immediately.
    client2 = TestClient(server.create_app(initial_config=saved_cfgs[-1]))
    r_proj = client2.get("/api/project")
    assert r_proj.status_code == 200
    assert r_proj.json()["project"] is not None
    assert r_proj.json()["project"]["name"] == "my_manga"

    # Also auto-restores most recent manifest when last_project_path is empty.
    cfg_fallback = AppConfig(output_root=str(out), last_project_path="")
    client3 = TestClient(server.create_app(initial_config=cfg_fallback))
    r_proj3 = client3.get("/api/project")
    assert r_proj3.status_code == 200
    assert r_proj3.json()["project"]["name"] == "my_manga"


def test_composite_original_bubbles_rejects_halftone_face_region(tmp_path: Path) -> None:
    from manga_remake.typesetter import composite_original_bubbles_from_source

    src = tmp_path / "src_face.png"
    base = tmp_path / "base_face.png"
    out = tmp_path / "out_face.png"

    im_src = Image.new("RGB", (600, 800), (70, 70, 70))
    ds = ImageDraw.Draw(im_src)
    # 1. Fake bright oval face with gray blush/halftone midtones (195-225) + dark eyes/mouth.
    ds.ellipse([60, 420, 220, 620], fill=(252, 252, 252), outline=(10, 10, 10), width=4)
    for yy in range(470, 560, 6):
        ds.rectangle([90, yy, 190, yy + 2], fill=(205, 205, 205))
    ds.rectangle([100, 480, 130, 495], fill=(10, 10, 10))
    ds.rectangle([150, 480, 180, 495], fill=(10, 10, 10))
    # 2. Real pure-white vertical speech bubble with sharp black text strokes.
    ds.ellipse([360, 420, 460, 640], fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    for yy in range(460, 600, 22):
        ds.rectangle([398, yy, 422, yy + 10], fill=(0, 0, 0))
    im_src.save(src, format="PNG")

    im_base = Image.new("RGB", (600, 800), (180, 120, 90))
    im_base.save(base, format="PNG")

    # Pass a BAD seed box pointing at the fake halftone face; purity guard MUST reject the face
    # AND automatically rescue the real pure-white vertical bubble!
    out_path, pasted = composite_original_bubbles_from_source(
        source_path=src,
        base_image_path=base,
        output_path=out,
        seed_boxes=[[60 / 600, 420 / 800, 220 / 600, 620 / 800]],
    )
    assert out_path.exists()
    assert pasted == 1
    res = Image.open(out_path).convert("RGB")
    # Halftone face region MUST remain base photo color (untouched!).
    assert res.getpixel((140, 510)) == (180, 120, 90)
    # Real pure-white speech bubble MUST be pasted cleanly!
    assert res.getpixel((380, 520))[0] > 240
    assert res.getpixel((410, 464))[0] < 30


def test_composite_original_bubbles_escapes_kanji_center_hole_and_rescues_wide_dense_bubbles(tmp_path: Path) -> None:
    from manga_remake.typesetter import composite_original_bubbles_from_source

    src = tmp_path / "src_kanji.png"
    base = tmp_path / "base_kanji.png"
    out = tmp_path / "out_kanji.png"

    im_src = Image.new("RGB", (600, 800), (70, 70, 70))
    ds = ImageDraw.Draw(im_src)

    # 1. Wide multi-column vertical bubble (aspect ~1.3) whose EXACT CENTER falls inside
    #    a closed black kanji box (e.g. 口 / 国), trapping any naive single-center BFS.
    ds.ellipse([60, 120, 220, 330], fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    # Closed hollow square right around center (140, 225)
    ds.rectangle([126, 211, 154, 239], fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    for yy in range(150, 300, 22):
        if not (205 <= yy <= 245):
            ds.rectangle([90, yy, 110, yy + 9], fill=(0, 0, 0))
            ds.rectangle([168, yy, 188, yy + 9], fill=(0, 0, 0))

    # 2. Dense 4-column CJK-style speech bubble with realistic thin antialiased edges (~4-5% midtones).
    ds.ellipse([320, 420, 490, 630], fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    for cx in (352, 384, 416, 448):
        for yy in range(455, 595, 18):
            ds.rectangle([cx - 5, yy, cx + 5, yy + 6], fill=(205, 205, 205))
            ds.rectangle([cx - 4, yy, cx + 4, yy + 6], fill=(0, 0, 0))

    # 3. Fake halftone oval face that MUST stay rejected.
    ds.ellipse([50, 440, 210, 640], fill=(252, 252, 252), outline=(10, 10, 10), width=4)
    for yy in range(485, 575, 6):
        ds.rectangle([80, yy, 180, yy + 2], fill=(205, 205, 205))
    ds.rectangle([90, 495, 120, 510], fill=(10, 10, 10))
    ds.rectangle([140, 495, 170, 510], fill=(10, 10, 10))

    im_src.save(src, format="PNG")
    Image.new("RGB", (600, 800), (180, 120, 90)).save(base, format="PNG")

    # Pass a deliberately shifted seed box (misses bubble 1 & bubble 2) so rescue + multi-seed BFS must recover both.
    out_path, pasted = composite_original_bubbles_from_source(
        source_path=src,
        base_image_path=base,
        output_path=out,
        seed_boxes=[[50 / 600, 440 / 800, 210 / 600, 640 / 800]],
    )
    assert out_path.exists()
    assert pasted == 2
    res = Image.open(out_path).convert("RGB")
    # Both real bubbles MUST be pasted cleanly (interior white pixels).
    assert res.getpixel((110, 145))[0] > 240
    assert res.getpixel((405, 435))[0] > 240
    # Halftone face MUST remain untouched base photo color.
    assert res.getpixel((130, 520)) == (180, 120, 90)


@pytest.mark.asyncio
async def test_chat_json_auto_retries_with_expanded_max_tokens_on_truncation() -> None:
    seen_max_tokens: list[int] = []

    class FakeResp:
        def __init__(self, finish_reason: str, content: str) -> None:
            self.status_code = 200
            self.text = ""
            self._data = {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}

        def json(self):
            return self._data

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            seen_max_tokens.append(int(json["max_tokens"]))
            if len(seen_max_tokens) == 1:
                return FakeResp("length", '{"partial":')
            return FakeResp("stop", '{"ok": true}')

    vlm = LocalVLMClient(base_url="http://127.0.0.1:30500/v1", model="ggg/qwen3.8:27b")
    with patch.object(vlm, "_resolve_endpoint", new_callable=AsyncMock, return_value=("http://127.0.0.1:30500/v1", "ggg/qwen3.8:27b")), \
         patch("manga_remake.llm_client.httpx.AsyncClient", FakeClient):
        result = await vlm.chat_json([{"role": "user", "content": "hi"}], max_tokens=2200)

    assert result == {"ok": True}
    assert seen_max_tokens == [2200, 6144]


@pytest.mark.asyncio
async def test_understand_book_falls_back_to_single_page_on_truncation(tmp_path: Path) -> None:
    from manga_remake.memory import PageScanNote

    manga = tmp_path / "manga"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out), understand_chunk_size=2), manifest)

    calls: list[list[int]] = []

    async def fake_scan(chunk_pages, total_pages, prev_chunk_state="", max_side=768):
        idxs = [int(c[0]) for c in chunk_pages]
        calls.append(idxs)
        if len(idxs) > 1:
            raise RuntimeError("LLM JSON response truncated at max_tokens=6144 (finish_reason='length').")
        return [PageScanNote(page_index=idxs[0], page_role="story", beat_summary=f"p{idxs[0]}")], "state"

    with patch.object(pipe.vlm, "scan_pages_chunk", side_effect=fake_scan), \
         patch.object(pipe.vlm, "synthesize_book_memory", new_callable=AsyncMock, return_value=BookMemory(book_title="T")) as mock_synth:
        await pipe.understand_book([0, 1], force=True)

    assert calls == [[0, 1], [0], [1]]
    assert [n.page_index for n in mock_synth.call_args.kwargs["page_notes"]] == [0, 1]


@pytest.mark.asyncio
async def test_preferred_uncensored_model_selection() -> None:
    class FakeResp:
        def __init__(self, models: list[str]) -> None:
            self.status_code = 200
            self._data = {"data": [{"id": m} for m in models]}

        def json(self):
            return self._data

    for model_list, expected in [
        (["ggg/qwen3.8:27b", "qwen4-35b-heretic-v3"], "qwen4-35b-heretic-v3"),
        (["ggg/qwen3.8:27b", "huihui_ai/Qwen3.8-abliterated:27b"], "huihui_ai/Qwen3.8-abliterated:27b"),
    ]:
        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url, headers=None):
                return FakeResp(model_list)

        with patch("manga_remake.llm_client.httpx.AsyncClient", FakeClient):
            info = await LocalVLMClient(base_url="http://127.0.0.1:30500/v1").probe()
        assert info["ok"] is True
        assert info["active_model"] == expected
        assert info["is_uncensored"] is True


@pytest.mark.asyncio
async def test_first_single_page_understands_entire_book_and_renders_only_selected(tmp_path: Path) -> None:
    from manga_remake.llm_client import PagePlan
    from manga_remake.memory import ChapterRecord, PageScanNote

    manga = tmp_path / "book"
    out = tmp_path / "out"
    for i in range(4):
        _make_two_panel_manga(manga / f"{i:03d}.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out), understand_compact_chunk_size=6), manifest)

    compact_seen: list[list[int]] = []

    async def fake_compact(chunk_pages, total_pages, prev_chunk_state="", max_side=768):
        idxs = [int(c[0]) for c in chunk_pages]
        compact_seen.append(idxs)
        return [
            PageScanNote(page_index=i, page_role="story", scan_level="compact", beat_summary=f"p{i}")
            for i in idxs
        ], "st"

    def _fake_bm(page_notes, manual_notes="", target_languages=None):
        return BookMemory(
            book_title="FullBook",
            scanned_pages=[n.page_index for n in page_notes],
            page_notes=list(page_notes),
            chapters=[ChapterRecord(chapter_id="ch1", title="Story", start_page=0, end_page=3)],
        )

    plan_calls: list[int] = []

    async def fake_plan(page_path, page_index, **kwargs):
        plan_calls.append(page_index)
        return PagePlan(
            page_role="story",
            chapter_id="ch1",
            panel_breakdown=[
                PanelDetail(panel_index=1, edit_prompt=f"p1 {page_index}"),
                PanelDetail(panel_index=2, edit_prompt=f"p2 {page_index}"),
            ],
            edit_prompt=f"Render {page_index}",
        )

    with patch.object(pipe.vlm, "scan_pages_compact", side_effect=fake_compact), \
         patch.object(pipe.vlm, "synthesize_book_memory", side_effect=_fake_bm), \
         patch.object(pipe.vlm, "plan_page_edit", side_effect=fake_plan), \
         patch.object(pipe, "translate_pages", new_callable=AsyncMock), \
         patch.object(pipe, "render_pages", new_callable=AsyncMock) as mock_render:
        await pipe.auto_convert([2], auto_understand=True)

    # First run with 1 selected page MUST understand ALL 4 pages, but plan/render ONLY page 2!
    assert compact_seen == [[0, 1, 2, 3]]
    assert manifest.book_memory.understanding_complete is True
    assert plan_calls == [2]
    mock_render.assert_called_once()
    assert mock_render.call_args.args[0] == [2]

    # Second run reuses complete memory with ZERO understanding VLM calls!
    with patch.object(pipe.vlm, "scan_pages_compact", new_callable=AsyncMock) as mock_c2, \
         patch.object(pipe.vlm, "synthesize_book_memory", new_callable=AsyncMock) as mock_s2, \
         patch.object(pipe.vlm, "plan_page_edit", side_effect=fake_plan), \
         patch.object(pipe, "translate_pages", new_callable=AsyncMock), \
         patch.object(pipe, "render_pages", new_callable=AsyncMock):
        await pipe.auto_convert([1], auto_understand=True)
    assert mock_c2.call_count == 0
    assert mock_s2.call_count == 0


@pytest.mark.asyncio
async def test_partial_v3_memory_cannot_bypass_whole_book_gate(tmp_path: Path) -> None:
    from manga_remake.memory import ChapterRecord, PageScanNote

    manga = tmp_path / "book"
    out = tmp_path / "out"
    for i in range(4):
        _make_two_panel_manga(manga / f"{i:03d}.jpg")
    manifest = open_or_create_project(manga, out)
    # Simulate legacy partial v3 memory (only page 0 scanned, chapters already non-empty, understanding_complete=False).
    manifest.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Partial", start_page=0, end_page=0)]
    manifest.book_memory.page_notes = [PageScanNote(page_index=0, page_role="story", scan_level="deep")]
    manifest.book_memory.scanned_pages = [0]
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out), understand_compact_chunk_size=6), manifest)
    scanned: list[int] = []

    async def fake_compact(chunk_pages, total_pages, prev_chunk_state="", max_side=768):
        idxs = [int(c[0]) for c in chunk_pages]
        scanned.extend(idxs)
        return [PageScanNote(page_index=i, page_role="story", scan_level="compact") for i in idxs], "s"

    with patch.object(pipe.vlm, "scan_pages_compact", side_effect=fake_compact), \
         patch.object(
             pipe.vlm,
             "synthesize_book_memory",
             side_effect=lambda page_notes, **kw: BookMemory(
                 book_title="Full",
                 scanned_pages=[n.page_index for n in page_notes],
                 page_notes=list(page_notes),
                 chapters=[ChapterRecord(chapter_id="ch1", title="Full", start_page=0, end_page=3)],
             ),
         ):
        bm = await pipe.ensure_whole_book_understood()

    # Partial memory MUST trigger scanning missing pages [1, 2, 3] (reusing page 0).
    assert scanned == [1, 2, 3]
    assert bm.understanding_complete is True
    assert bm.scanned_pages == [0, 1, 2, 3]


@pytest.mark.asyncio
async def test_windowed_reduce_handles_200_page_book_with_bounded_windows_and_anthology_isolation(tmp_path: Path) -> None:
    from manga_remake.memory import ChapterRecord, CharacterProfile, GlossaryEntry, PageScanNote, ReduceWindow, SceneRecord

    manga = tmp_path / "anthology_200"
    out = tmp_path / "out"
    for i in range(200):
        # Create minimal valid fast JPEGs
        p = manga / f"{i:03d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (40, 60), 180).save(p, format="JPEG")
    manifest = open_or_create_project(manga, out)
    # Pre-seed notes across 200 pages: ch1 (Cracked Crystal: 0-99), cover break at 100, ch2 (奔ル女: 101-199).
    notes: list[PageScanNote] = []
    for i in range(200):
        if i == 100:
            notes.append(PageScanNote(page_index=i, page_role="cover", scan_level="deep", chapter_hint="奔ル女"))
        elif i == 2:
            notes.append(
                PageScanNote(
                    page_index=i,
                    page_role="story",
                    scan_level="deep",
                    chapter_hint="Cracked Crystal",
                    is_scene_transition=True,
                    scene_segments=["outdoor_beach", "indoor_office"],
                )
            )
        elif i < 100:
            notes.append(PageScanNote(page_index=i, page_role="story", scan_level="compact", chapter_hint="Cracked Crystal"))
        else:
            notes.append(PageScanNote(page_index=i, page_role="story", scan_level="compact", chapter_hint="奔ル女"))
    manifest.book_memory.upsert_page_notes(notes)
    manifest.save()

    pipe = MangaPipeline(
        AppConfig(output_root=str(out), understand_reduce_window=12, understand_reduce_overlap=2),
        manifest,
    )
    max_window_len = 0
    reduce_calls = 0

    async def fake_reduce(page_notes, *, core_start, core_end, boundary_context="", manual_notes="", target_languages=None):
        nonlocal max_window_len, reduce_calls
        reduce_calls += 1
        max_window_len = max(max_window_len, len(page_notes))
        assert len(page_notes) <= 12 + 2 * 2  # Strictly bounded!
        wid = f"w_{core_start}_{core_end}"
        chapters = []
        scenes = []
        chars = []
        glossary = []
        if core_start <= 99:
            c_end = min(core_end, 99)
            chapters.append(ChapterRecord(chapter_id="c_a", title="Cracked Crystal", start_page=core_start, end_page=c_end))
            chars.append(
                CharacterProfile(
                    char_id="akira_kase",
                    canonical_name="加濑晶 / Akira Kase",
                    chapter_ids=["c_a"],
                    gender_and_pronouns="female",
                    gender_status="confirmed",
                    life_stage="high_school_student",
                )
            )
            glossary.append(GlossaryEntry(source_term="西澤高", chapter_ids=["c_a"], translations={"zh-CN": "西泽高"}))
            if core_start <= 2 <= c_end:
                scenes.append(SceneRecord(scene_id="s_beach", chapter_id="c_a", start_page=2, end_page=2, location="outdoor beach", indoor_or_outdoor="outdoor"))
                scenes.append(SceneRecord(scene_id="s_office", chapter_id="c_a", start_page=2, end_page=2, location="indoor office", indoor_or_outdoor="indoor"))
        if core_end >= 101:
            c_start = max(core_start, 101)
            chapters.append(ChapterRecord(chapter_id="c_b", title="奔ル女", start_page=c_start, end_page=core_end))
            chars.append(
                CharacterProfile(
                    char_id="track_115",
                    canonical_name="Track Rival #115",
                    chapter_ids=["c_b"],
                    gender_and_pronouns="female",
                    gender_status="confirmed",
                )
            )
        return ReduceWindow(
            window_id=wid,
            core_start=core_start,
            core_end=core_end,
            chapters=chapters,
            scenes=scenes,
            characters=chars,
            glossary=glossary,
            tail_summary="ok",
        )

    with patch.object(pipe.vlm, "reduce_memory_window", side_effect=fake_reduce), \
         patch.object(pipe.vlm, "synthesize_book_memory", new_callable=AsyncMock) as mock_full_dump:
        bm = await pipe.ensure_whole_book_understood()

    # ZERO calls to full-dump synthesize_book_memory!
    assert mock_full_dump.call_count == 0
    assert reduce_calls == 17  # ceil(200 / 12) = 17 bounded windows
    assert max_window_len <= 16
    assert bm.understanding_complete is True
    assert bm.is_anthology is True
    assert len(bm.chapters) == 2
    assert bm.chapters[0].title == "Cracked Crystal" and bm.chapters[0].end_page == 99
    assert bm.chapters[1].title == "奔ル女" and bm.chapters[1].start_page == 101
    # Strict anthology isolation + Akira age preserved + dual scene on page 2 preserved!
    ch1_chars = {c.char_id for c in bm.characters_for_chapter(bm.chapters[0].chapter_id)}
    ch2_chars = {c.char_id for c in bm.characters_for_chapter(bm.chapters[1].chapter_id)}
    assert "akira_kase" in ch1_chars and "track_115" not in ch1_chars
    assert "track_115" in ch2_chars and "akira_kase" not in ch2_chars
    assert bm.character_by_id("akira_kase").life_stage == "high_school_student"
    p2_envs = {s.indoor_or_outdoor for s in bm.scenes_for_page(2)}
    assert p2_envs == {"outdoor", "indoor"}


@pytest.mark.asyncio
async def test_checkpoint_resume_skips_completed_map_and_reduce_windows(tmp_path: Path) -> None:
    from manga_remake.memory import ChapterRecord, PageScanNote, ReduceWindow

    manga = tmp_path / "resume_book"
    out = tmp_path / "out"
    for i in range(16):
        p = manga / f"{i:03d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (40, 60), 180).save(p, format="JPEG")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(
        AppConfig(output_root=str(out), understand_compact_chunk_size=8, understand_reduce_window=8, understand_reduce_overlap=1),
        manifest,
    )

    map_calls = 0

    async def fake_compact(chunk_pages, total_pages, prev_chunk_state="", max_side=768):
        nonlocal map_calls
        map_calls += 1
        return [PageScanNote(page_index=int(c[0]), page_role="story", scan_level="compact") for c in chunk_pages], "s"

    reduce_attempt = 0

    async def fake_reduce_fail_second(page_notes, *, core_start, core_end, **kw):
        nonlocal reduce_attempt
        reduce_attempt += 1
        if core_start == 8 and reduce_attempt == 2:
            raise RuntimeError("simulated interruption on window 2")
        return ReduceWindow(
            window_id=f"w_{core_start}_{core_end}",
            core_start=core_start,
            core_end=core_end,
            chapters=[ChapterRecord(chapter_id="ch1", title="Story", start_page=core_start, end_page=core_end)],
        )

    with patch.object(pipe.vlm, "scan_pages_compact", side_effect=fake_compact), \
         patch.object(pipe.vlm, "reduce_memory_window", side_effect=fake_reduce_fail_second):
        with pytest.raises(RuntimeError, match="simulated interruption"):
            await pipe.ensure_whole_book_understood()

    # On resume: ZERO Map calls, and only window 2 (core_start=8) is recomputed!
    assert map_calls == 2
    resumed_windows: list[tuple[int, int]] = []

    async def fake_reduce_resume(page_notes, *, core_start, core_end, **kw):
        resumed_windows.append((core_start, core_end))
        return ReduceWindow(
            window_id=f"w_{core_start}_{core_end}",
            core_start=core_start,
            core_end=core_end,
            chapters=[ChapterRecord(chapter_id="ch1", title="Story", start_page=core_start, end_page=core_end)],
        )

    with patch.object(pipe.vlm, "scan_pages_compact", new_callable=AsyncMock) as mock_map2, \
         patch.object(pipe.vlm, "reduce_memory_window", side_effect=fake_reduce_resume):
        bm = await pipe.ensure_whole_book_understood()

    assert mock_map2.call_count == 0
    assert resumed_windows == [(8, 15)]
    assert bm.understanding_complete is True


@pytest.mark.asyncio
async def test_deep_scan_does_not_rescan_all_flagged_monochrome_story_pages(tmp_path: Path) -> None:
    from manga_remake.memory import ChapterRecord, PageScanNote

    manga = tmp_path / "book_fast"
    out = tmp_path / "out"
    for i in range(4):
        _make_two_panel_manga(manga / f"{i:03d}.jpg")
    manifest = open_or_create_project(manga, out)
    # Part 1: Monochrome story pages with only broad non-cast flags ("transition") MUST NOT re-deep-scan.
    notes = [
        PageScanNote(
            page_index=i,
            page_role="story",
            scan_level="compact",
            review_flags=["transition"],
            is_scene_transition=True,
        )
        for i in range(4)
    ]
    manifest.book_memory.upsert_page_notes(notes)
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)
    with patch.object(pipe.vlm, "scan_pages_chunk", new_callable=AsyncMock) as mock_deep, \
         patch.object(
             pipe.vlm,
             "synthesize_book_memory",
             side_effect=lambda page_notes, **kw: BookMemory(
                 book_title="Fast",
                 scanned_pages=[n.page_index for n in page_notes],
                 page_notes=list(page_notes),
                 chapters=[ChapterRecord(chapter_id="ch1", title="Story", start_page=0, end_page=3)],
             ),
         ):
        bm = await pipe.ensure_whole_book_understood()

    assert mock_deep.call_count == 0
    assert bm.understanding_complete is True

    # Part 2 (v4): High-risk gender/identity flags DO trigger selective Deep Scan!
    risky_notes = [
        PageScanNote(
            page_index=i,
            page_role="story",
            scan_level="compact",
            review_flags=["gender", "identity"] if i == 1 else [],
        )
        for i in range(4)
    ]
    manifest.book_memory.upsert_page_notes(risky_notes)
    manifest.book_memory.understanding_complete = False
    manifest.save()
    with patch.object(pipe.vlm, "scan_pages_chunk", new_callable=AsyncMock, return_value=([], "")) as mock_deep_risk, \
         patch.object(
             pipe.vlm,
             "synthesize_book_memory",
             side_effect=lambda page_notes, **kw: BookMemory(
                 book_title="Fast",
                 scanned_pages=[n.page_index for n in page_notes],
                 page_notes=list(page_notes),
                 chapters=[ChapterRecord(chapter_id="ch1", title="Story", start_page=0, end_page=3)],
             ),
         ):
        await pipe.ensure_whole_book_understood()
    assert mock_deep_risk.call_count >= 1


@pytest.mark.asyncio
async def test_analyze_pages_auto_heals_gate_blocked_plan_once(tmp_path: Path) -> None:
    from manga_remake.llm_client import PagePlan
    from manga_remake.memory import ChapterRecord, CharacterProfile, PageScanNote, UNDERSTANDING_VERSION

    manga = tmp_path / "heal_book"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    manifest = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)
    manifest.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Story", start_page=0, end_page=0)]
    manifest.book_memory.characters = [CharacterProfile(char_id="akira", canonical_name="Akira", chapter_ids=["ch1"])]
    manifest.book_memory.page_notes = [PageScanNote(page_index=0, page_role="story", scan_level="deep")]
    manifest.book_memory.scanned_pages = [0]
    manifest.book_memory.understanding_complete = True
    manifest.book_memory.understanding_version = UNDERSTANDING_VERSION
    manifest.book_memory.source_fingerprint = pipe._source_fingerprint()
    manifest.book_memory.understanding_revision = "rev1"
    manifest.save()

    calls: list[str] = []

    async def fake_plan(page_path, page_index, extra_guidance="", **kw):
        calls.append(extra_guidance)
        if len(calls) == 1:
            # First attempt returns wrong panel count -> triggers LAYOUT_MISMATCH gate!
            return PagePlan(
                page_role="story",
                chapter_id="ch1",
                panel_breakdown=[PanelDetail(panel_index=1, edit_prompt="p1 only")],
                edit_prompt="full",
            )
        # Second attempt (auto-heal) returns exact 2 panels matching detected layout.
        return PagePlan(
            page_role="story",
            chapter_id="ch1",
            panel_breakdown=[
                PanelDetail(panel_index=1, edit_prompt="Faithfully re-render <image1> 1:1 as p1."),
                PanelDetail(panel_index=2, edit_prompt="Faithfully re-render <image1> 1:1 as p2."),
            ],
            edit_prompt="full healed",
        )

    with patch.object(pipe.vlm, "plan_page_edit", side_effect=fake_plan):
        await pipe.analyze_pages([0], auto_understand=False, force=True)

    assert len(calls) == 2
    assert "LAYOUT_MISMATCH" in calls[1]
    assert len(manifest.pages[0].panel_breakdown) == 2
    assert pipe.validate_page_plan(0).passed is True


@pytest.mark.asyncio
async def test_wait_for_external_gpu_lease_pauses_until_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MANGA_REMAKE_SKIP_GPU_LEASE", raising=False)
    manga = tmp_path / "gpu_wait_book"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    manifest = open_or_create_project(manga, out)
    events: list[dict] = []
    pipe = MangaPipeline(
        AppConfig(output_root=str(out), llm_base_url="http://127.0.0.1:30500/v1"),
        manifest,
        emit=events.append,
    )

    responses = [
        {"active": [{"owner": "cwaf-build", "resource": "cwaf-unity-build", "internal": False}], "queue": []},
        {"active": [], "queue": []},
    ]
    idx = 0

    class FakeResp:
        def __init__(self, payload: dict) -> None:
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str):
            nonlocal idx
            p = responses[min(idx, len(responses) - 1)]
            idx += 1
            return FakeResp(p)

    with patch("manga_remake.pipeline.httpx.AsyncClient", FakeClient):
        await pipe._wait_for_external_gpu_lease(poll_interval_s=0.01)

    assert idx == 2
    assert any("cwaf-build" in str(e.get("message", "")) for e in events)
    assert any("已释放" in str(e.get("message", "")) for e in events)


@pytest.mark.asyncio
async def test_translate_and_render_call_external_gpu_wait(tmp_path: Path) -> None:
    import io
    from PIL import Image
    from manga_remake.styles import TextMode

    manga = tmp_path / "gpu_wait_stages"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    manifest = open_or_create_project(manga, out)
    manifest.target_language = "zh-CN"
    manifest.text_mode = TextMode.TRANSLATE_RETYPESET
    manifest.book_memory.source_language = "ja"
    manifest.pages[0].edit_prompt = "Full page beach remake"
    manifest.save()

    pipe = MangaPipeline(
        AppConfig(
            output_root=str(out),
            llm_base_url="http://127.0.0.1:30500/v1",
            panel_by_panel=False,
        ),
        manifest,
    )

    wait_calls: list[str] = []

    async def fake_wait(cancel_event=None, **kw):
        wait_calls.append("wait")

    async def fake_extract(*args, **kw):
        wait_calls.append("translate")
        return []

    buf = io.BytesIO()
    Image.new("RGB", (200, 300), (220, 220, 220)).save(buf, format="PNG")
    fake_png = buf.getvalue()

    async def fake_exec(*args, **kw):
        wait_calls.append("render")
        return fake_png, {}

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", side_effect=fake_wait),
        patch("manga_remake.pipeline.extract_and_translate_bubbles", side_effect=fake_extract),
        patch.object(pipe.comfy, "probe", return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "upload_image", return_value="up.png"),
        patch.object(pipe.comfy, "execute_workflow", side_effect=fake_exec),
        patch.object(pipe.comfy, "free_vram", return_value=True),
        patch.object(pipe.vlm, "unload_vram", return_value=True),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u.safetensors", clip_name="c.safetensors", vae_name="v.safetensors")),
        patch("manga_remake.rendering.build_noctq_workflow", return_value={"1": {}}),
    ):
        await pipe.translate_pages([0], force=True, auto_retypeset=False)
        await pipe.render_pages([0], force=True)

    assert wait_calls == ["wait", "translate", "wait", "render"]


def test_compile_panel_prompt_anatomy_and_exposure_locks() -> None:
    lit_prompt = compile_panel_prompt(
        "Faithfully re-render <image1> 1:1 as a school corridor still.",
        panel=PanelDetail(panel_index=1, location="school corridor", lighting="overhead fluorescent"),
    )
    assert "anatomy, and proportions" in lit_prompt
    assert "lighting mood" in lit_prompt

    night_prompt = compile_panel_prompt(
        "Faithfully re-render <image1> 1:1 on a night street exterior.",
        panel=PanelDetail(panel_index=1, location="night street", lighting="streetlights"),
    )
    assert "anatomy, and proportions" in night_prompt
    assert "lighting mood" not in night_prompt


@pytest.mark.asyncio
async def test_render_full_page_uses_full_page_resolution(tmp_path: Path) -> None:
    import io
    from manga_remake.styles import TextMode

    manga = tmp_path / "full_res_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (600, 900), (120, 120, 120))
    im.save(manga / "001.jpg", format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.text_mode = TextMode.CLEAN_TEXTLESS
    manifest.pages[0].edit_prompt = "Full page story remake"
    manifest.pages[0].page_role = "story"
    manifest.save()

    pipe = MangaPipeline(
        AppConfig(output_root=str(out), resolution=1024, full_page_resolution=1536, panel_by_panel=True),
        manifest,
    )
    captured_res: list[int] = []

    def fake_build_wf(**kw):
        captured_res.append(int(kw["resolution"]))
        return {"1": {}}

    buf = io.BytesIO()
    Image.new("RGB", (200, 300), (200, 200, 200)).save(buf, format="PNG")
    fake_png = buf.getvalue()

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.comfy, "probe", return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "upload_image", return_value="up.png"),
        patch.object(pipe.comfy, "execute_workflow", return_value=(fake_png, {})),
        patch.object(pipe.comfy, "free_vram", return_value=True),
        patch.object(pipe.vlm, "unload_vram", return_value=True),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u.safetensors", clip_name="c.safetensors", vae_name="v.safetensors")),
        patch("manga_remake.rendering.build_noctq_workflow", side_effect=fake_build_wf),
    ):
        await pipe.render_pages([0], force=True)

    assert captured_res == [1536]


@pytest.mark.asyncio
async def test_render_full_page_never_injects_other_page_as_image2(tmp_path: Path) -> None:
    import io
    from manga_remake.styles import TextMode

    manga = tmp_path / "no_cross_anchor_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    for name in ("001.jpg", "002.jpg"):
        Image.new("RGB", (600, 900), (140, 140, 140)).save(manga / name, format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.text_mode = TextMode.CLEAN_TEXTLESS
    manifest.use_scene_anchor_ref = True

    p0_clean = out / "clean_001.png"
    Image.new("RGB", (600, 900), (180, 180, 180)).save(p0_clean, format="PNG")
    manifest.pages[0].scene_id = "shared_school_scene"
    manifest.pages[0].page_role = "story"
    manifest.pages[0].clean_output_path = str(p0_clean)
    manifest.pages[0].output_path = str(p0_clean)
    manifest.pages[0].edit_prompt = "Page 1"

    manifest.pages[1].scene_id = "shared_school_scene"
    manifest.pages[1].page_role = "story"
    manifest.pages[1].edit_prompt = "Page 2"
    manifest.save()

    pipe = MangaPipeline(
        AppConfig(output_root=str(out), resolution=1024, full_page_resolution=1536, panel_by_panel=True),
        manifest,
    )
    captured_refs: list[str | None] = []
    captured_prompts: list[str] = []

    def fake_build_wf(**kw):
        captured_refs.append(kw.get("ref_image_name"))
        captured_prompts.append(str(kw.get("prompt", "")))
        return {"1": {}}

    buf = io.BytesIO()
    Image.new("RGB", (200, 300), (200, 200, 200)).save(buf, format="PNG")
    fake_png = buf.getvalue()

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.comfy, "probe", return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "upload_image", return_value="up.png"),
        patch.object(pipe.comfy, "execute_workflow", return_value=(fake_png, {})),
        patch.object(pipe.comfy, "free_vram", return_value=True),
        patch.object(pipe.vlm, "unload_vram", return_value=True),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u.safetensors", clip_name="c.safetensors", vae_name="v.safetensors")),
        patch("manga_remake.rendering.build_noctq_workflow", side_effect=fake_build_wf),
    ):
        await pipe.render_pages([1], force=True)

    assert captured_refs == [None]
    assert "<image2>" not in captured_prompts[0]


def test_sanitize_negative_strips_double_negatives_and_photorealism_lock() -> None:
    from manga_remake.memory import sanitize_negative_prompt

    neg = sanitize_negative_prompt("no cartoon or ink line art, without speech bubbles, blurry", [])
    assert neg == "cartoon or ink line art, speech bubbles, blurry"

    pr_prompt = compile_panel_prompt(
        "Convert <image1> 1:1.",
        style_id="cinematic_live_action",
    )
    assert "35mm live-action photography" in pr_prompt
    assert "anatomy, and proportions" in pr_prompt
    assert "lighting mood" in pr_prompt

    anime_prompt = compile_panel_prompt(
        "Convert <image1> 1:1.",
        style_id="full_color_anime",
    )
    assert "PHOTOREALISM LOCK:" not in anime_prompt


@pytest.mark.asyncio
async def test_page_lock_skips_all_stages_even_with_force(tmp_path: Path) -> None:
    manga = tmp_path / "lock_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 900), (140, 140, 140)).save(manga / "001.jpg", format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.pages[0].edit_prompt = "keep me"
    manifest.pages[0].locked = True
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)

    with (
        patch.object(pipe.vlm, "plan_page_edit", new_callable=AsyncMock) as mock_plan,
        patch("manga_remake.pipeline.extract_and_translate_bubbles", new_callable=AsyncMock) as mock_tr,
        patch.object(pipe.comfy, "probe", return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "execute_workflow", new_callable=AsyncMock) as mock_exec,
        patch.object(pipe.comfy, "free_vram", return_value=True),
        patch.object(pipe.vlm, "unload_vram", return_value=True),
        patch("manga_remake.pipeline.auto_select_models", return_value={}),
    ):
        await pipe.analyze_pages([0], force=True)
        await pipe.translate_pages([0], force=True)
        await pipe.render_pages([0], force=True)

    assert mock_plan.call_count == 0
    assert mock_tr.call_count == 0
    assert mock_exec.call_count == 0


@pytest.mark.asyncio
async def test_render_four_candidates_select_and_lock_via_api(tmp_path: Path, monkeypatch) -> None:
    import io
    from fastapi.testclient import TestClient
    from manga_remake import server
    from manga_remake.styles import TextMode

    manga = tmp_path / "cand_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 900), (140, 140, 140)).save(manga / "001.jpg", format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.text_mode = TextMode.CLEAN_TEXTLESS
    manifest.pages[0].edit_prompt = "Convert <image1> 1:1 into real photo"
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=False), manifest)
    seeds_seen: list[int] = []

    def fake_build_wf(**kw):
        seeds_seen.append(int(kw["seed"]))
        return {"1": {"seed": kw["seed"]}}

    async def fake_exec(_url, wf, **kw):
        val = 80 + (wf["1"]["seed"] % 150)
        buf = io.BytesIO()
        Image.new("RGB", (200, 300), (val, val, val)).save(buf, format="PNG")
        return buf.getvalue(), {}

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.comfy, "probe", return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "upload_image", return_value="up.png"),
        patch.object(pipe.comfy, "execute_workflow", side_effect=fake_exec),
        patch.object(pipe.comfy, "free_vram", return_value=True),
        patch.object(pipe.vlm, "unload_vram", return_value=True),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u.safetensors", clip_name="c.safetensors", vae_name="v.safetensors")),
        patch("manga_remake.rendering.build_noctq_workflow", side_effect=fake_build_wf),
    ):
        cands = await pipe.render_page_candidates(0, count=4)

    assert len(cands) == 4
    assert len(set(seeds_seen)) == 4
    assert all(Path(c.final_path).exists() for c in cands)
    assert manifest.pages[0].selected_candidate == 0

    pipe.select_page_candidate(0, 2, lock_after=True)
    assert manifest.pages[0].selected_candidate == 2
    assert manifest.pages[0].locked is True
    assert manifest.pages[0].seed == cands[2].seed

    with pytest.raises(ValueError, match="已锁定"):
        await pipe.render_page_candidates(0, count=2)

    monkeypatch.setattr(server, "save_config", lambda _cfg: None)
    app = server.create_app(AppConfig(output_root=str(out)))
    app.state.studio.manifest = manifest
    client = TestClient(app)

    r_unlock = client.post("/api/project/pages/0/lock", json={"locked": False})
    assert r_unlock.status_code == 200
    assert r_unlock.json()["page"]["locked"] is False

    r_sel = client.post("/api/project/pages/0/candidates/1/select", json={"lock": True})
    assert r_sel.status_code == 200
    assert r_sel.json()["page"]["selected_candidate"] == 1
    assert r_sel.json()["page"]["locked"] is True


def test_default_view_mode_is_side_and_settings_persist_to_new_projects(
    tmp_path: Path, monkeypatch
) -> None:
    from fastapi.testclient import TestClient
    from manga_remake import server
    from manga_remake.config import AppConfig

    cfg = AppConfig(output_root=str(tmp_path / "out"))
    assert cfg.default_view_mode == "side"
    assert cfg.default_output_layer == "final"
    assert cfg.default_split_pos == 50

    html = (Path(__file__).resolve().parents[1] / "src" / "manga_remake" / "web" / "index.html").read_text(
        encoding="utf-8"
    )
    assert 'value="side" checked' in html
    assert 'data-mode="side"' in html
    assert 'value="split" checked' not in html
    assert 'id="candidate-dialog"' in html
    assert 'id="btn-open-candidates"' in html
    assert 'id="candidate-strip"' not in html

    book_a = tmp_path / "book_a"
    book_b = tmp_path / "book_b"
    book_a.mkdir(parents=True)
    book_b.mkdir(parents=True)
    Image.new("RGB", (400, 600), (120, 120, 120)).save(book_a / "001.jpg", format="JPEG")
    Image.new("RGB", (400, 600), (160, 160, 160)).save(book_b / "001.jpg", format="JPEG")

    saved_cfgs: list[AppConfig] = []
    monkeypatch.setattr(server, "save_config", lambda c: saved_cfgs.append(c.model_copy(deep=True)))

    app = server.create_app(cfg)
    client = TestClient(app)

    r_cfg = client.put(
        "/api/config",
        json={
            "default_view_mode": "split",
            "default_output_layer": "clean",
            "default_split_pos": 35,
            "ui_open_panels": ["panel-memory", "panel-style"],
            "default_agent_goal": "Keep lighting consistent",
        },
    )
    assert r_cfg.status_code == 200
    assert r_cfg.json()["default_view_mode"] == "split"
    assert r_cfg.json()["default_output_layer"] == "clean"
    assert r_cfg.json()["default_split_pos"] == 35
    assert r_cfg.json()["ui_open_panels"] == ["panel-memory", "panel-style"]
    assert r_cfg.json()["default_agent_goal"] == "Keep lighting consistent"

    r_open_a = client.post("/api/projects/open", json={"path": str(book_a)})
    assert r_open_a.status_code == 200

    r_set_a = client.put(
        "/api/project/settings",
        json={
            "style_preset": "full_color_anime",
            "custom_style": "warm sunset tone",
            "casting_note": "natural look",
            "target_language": "en",
            "text_mode": "preserve_original_bubbles",
            "use_scene_anchor_ref": False,
        },
    )
    assert r_set_a.status_code == 200
    assert app.state.studio.config.default_style_preset == "full_color_anime"
    assert app.state.studio.config.default_target_language == "en"
    assert app.state.studio.config.default_text_mode == "preserve_original_bubbles"
    assert app.state.studio.config.default_use_scene_anchor_ref is False

    # Newly opened project inherits the user's latest settings.
    r_open_b = client.post("/api/projects/open", json={"path": str(book_b)})
    assert r_open_b.status_code == 200
    proj_b = r_open_b.json()["project"]
    assert proj_b["style_preset"] == "full_color_anime"
    assert proj_b["custom_style"] == "warm sunset tone"
    assert proj_b["casting_note"] == "natural look"
    assert proj_b["target_language"] == "en"
    assert proj_b["text_mode"] == "preserve_original_bubbles"
    assert proj_b["use_scene_anchor_ref"] is False

    # Changing settings on B does not overwrite A's already-saved manifest.
    r_set_b = client.put("/api/project/settings", json={"target_language": "ja"})
    assert r_set_b.status_code == 200
    r_reopen_a = client.post("/api/projects/open", json={"path": str(book_a)})
    assert r_reopen_a.status_code == 200
    assert r_reopen_a.json()["project"]["target_language"] == "en"
    assert saved_cfgs


@pytest.mark.asyncio
async def test_render_candidates_snapshots_baseline_and_appends_history(tmp_path: Path) -> None:
    import io
    from manga_remake.styles import TextMode

    manga = tmp_path / "cand_hist_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 900), (140, 140, 140)).save(manga / "001.jpg", format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.text_mode = TextMode.CLEAN_TEXTLESS

    existing_clean = out / "existing_clean.png"
    Image.new("RGB", (200, 300), (10, 20, 30)).save(existing_clean, format="PNG")
    manifest.pages[0].edit_prompt = "Convert <image1> 1:1 into real photo"
    manifest.pages[0].seed = 100
    manifest.pages[0].clean_output_path = str(existing_clean)
    manifest.pages[0].output_path = str(existing_clean)
    manifest.pages[0].elapsed_comfy_s = 12.5
    manifest.pages[0].status = "done"
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=False), manifest)
    seeds_seen: list[int] = []

    def fake_build_wf(**kw):
        seeds_seen.append(int(kw["seed"]))
        return {"1": {"seed": kw["seed"]}}

    async def fake_exec(_url, wf, **kw):
        val = 80 + (wf["1"]["seed"] % 150)
        buf = io.BytesIO()
        Image.new("RGB", (200, 300), (val, val, val)).save(buf, format="PNG")
        return buf.getvalue(), {}

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(
            pipe.comfy,
            "probe",
            return_value={
                "ok": True,
                "url": "http://127.0.0.1:8510",
                "object_info": {},
                "has_qwen21_node": True,
                "has_qwen21_cache": False,
            },
        ),
        patch.object(pipe.comfy, "upload_image", return_value="up.png"),
        patch.object(pipe.comfy, "execute_workflow", side_effect=fake_exec),
        patch.object(pipe.comfy, "free_vram", return_value=True),
        patch.object(pipe.vlm, "unload_vram", return_value=True),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u.safetensors", clip_name="c.safetensors", vae_name="v.safetensors")),
        patch("manga_remake.rendering.build_noctq_workflow", side_effect=fake_build_wf),
    ):
        batch1 = await pipe.render_page_candidates(0, count=2)
        assert [c.index for c in batch1] == [1, 2]
        assert [c.index for c in manifest.pages[0].candidates] == [0, 1, 2]
        assert manifest.pages[0].candidates[0].label == "原结果"
        assert manifest.pages[0].candidates[0].seed == 100
        assert manifest.pages[0].selected_candidate == 0

        batch2 = await pipe.render_page_candidates(0, count=2)
        assert [c.index for c in batch2] == [3, 4]
        all_cands = manifest.pages[0].candidates
        assert [c.index for c in all_cands] == [0, 1, 2, 3, 4]
        assert len({c.seed for c in all_cands}) == 5
        assert all(Path(c.final_path).exists() for c in all_cands)

        pipe.select_page_candidate(0, 0, lock_after=False)
        assert manifest.pages[0].selected_candidate == 0
        assert manifest.pages[0].seed == 100


def test_merge_reduce_windows_female_not_flagged_as_male_conflict() -> None:
    from manga_remake.memory import ChapterRecord, PageScanNote, ReduceWindow, merge_reduce_windows

    w1 = ReduceWindow(
        window_id="w1",
        core_start=0,
        core_end=1,
        chapters=[ChapterRecord(chapter_id="c1", title="Story A", start_page=0, end_page=1)],
        characters=[
            CharacterProfile(
                char_id="kase",
                canonical_name="Kase",
                chapter_ids=["c1"],
                gender_and_pronouns="female (she/her)",
                gender_status="confirmed",
                evidence_quotes=["she won the match"],
            )
        ],
    )
    w2 = ReduceWindow(
        window_id="w2",
        core_start=2,
        core_end=3,
        chapters=[ChapterRecord(chapter_id="c1", title="Story A", start_page=2, end_page=3)],
        characters=[
            CharacterProfile(
                char_id="kase",
                canonical_name="Kase",
                chapter_ids=["c1"],
                gender_and_pronouns="female / 女",
                gender_status="confirmed",
                evidence_quotes=["her coach praised her"],
            )
        ],
    )
    notes = [PageScanNote(page_index=i, page_role="story") for i in range(4)]
    mem = merge_reduce_windows([w1, w2], notes)
    assert len(mem.characters) == 1
    assert mem.characters[0].gender_status == "confirmed"

    # v4: Evidence-free "confirmed" profile MUST auto-downgrade to "provisional".
    w_ungrounded = ReduceWindow(
        window_id="wu",
        core_start=0,
        core_end=1,
        chapters=[ChapterRecord(chapter_id="c1", title="Story A", start_page=0, end_page=1)],
        characters=[
            CharacterProfile(
                char_id="ghost_char",
                canonical_name="Ghost",
                chapter_ids=["c1"],
                gender_and_pronouns="female (she/her)",
                gender_status="confirmed",
            )
        ],
    )
    mem_u = merge_reduce_windows([w_ungrounded], notes)
    assert len(mem_u.characters) == 1
    assert mem_u.characters[0].gender_status == "provisional"

    # Real female vs male conflict in the SAME chapter MUST still be caught.
    w3 = ReduceWindow(
        window_id="w3",
        core_start=2,
        core_end=3,
        chapters=[ChapterRecord(chapter_id="c1", title="Story A", start_page=2, end_page=3)],
        characters=[
            CharacterProfile(
                char_id="kase",
                canonical_name="Kase",
                chapter_ids=["c1"],
                gender_and_pronouns="male (he/him)",
                gender_status="confirmed",
            )
        ],
    )
    mem_conflict = merge_reduce_windows([w1, w3], notes)
    assert mem_conflict.characters[0].gender_status == "conflict"


def test_harness_false_pass_guards_and_image_budget() -> None:
    from manga_remake.director import DirectorRunState, map_audit_to_repair_action
    from manga_remake.harness.context import ContextManager
    from manga_remake.memory import PanelAudit, PanelDefect

    # Viewing outputs alone MUST NOT allow finishing.
    st = DirectorRunState(target_pages=[0])
    st.record_inspected_output(0)
    ok, verified = st.can_finish([0])
    assert ok is False
    assert verified == []
    st.record_verified_page(0)
    ok2, verified2 = st.can_finish([0])
    assert ok2 is True
    assert verified2 == [0]

    # New defect codes map to GPU panel repair.
    for code in ("STYLE_DRIFT_CARTOON", "ANATOMY_DEFECT", "EXPOSURE_DARK"):
        aud = PanelAudit(panel_index=1, verdict="fail", defects=[PanelDefect(code=code)])
        assert map_audit_to_repair_action(aud) == "gpu_repair_panel"

    # Image parts use realistic 2000-char budget.
    ctx = ContextManager("sys")
    ctx.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}]})
    assert ctx.estimate_chars() >= 2000


def test_cross_page_last_panel_continuity_and_full_page_prompt_compilation(tmp_path: Path) -> None:
    from manga_remake.memory import ChapterRecord, PageScanNote

    manga = tmp_path / "cont_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    for name in ("001.jpg", "002.jpg", "003.jpg"):
        Image.new("RGB", (400, 600), (180, 180, 180)).save(manga / name, format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Beach", start_page=0, end_page=2)]
    manifest.book_memory.page_notes = [
        PageScanNote(page_index=0, page_role="story", beat_summary="Ending in bright room"),
        PageScanNote(page_index=1, page_role="story", beat_summary="Continues in bright room"),
        PageScanNote(page_index=2, page_role="story", beat_summary="Walks outside to street"),
    ]
    manifest.pages[0].panel_breakdown = [
        PanelDetail(
            panel_index=1,
            location="equipment room",
            indoor_or_outdoor="indoor",
            lighting="bright ceiling light",
            characters_and_outfits=["Akira in white shirt and pleated skirt"],
            action="standing beside locker",
        )
    ]
    manifest.pages[2].panel_breakdown = [
        PanelDetail(
            panel_index=1,
            location="school gate",
            indoor_or_outdoor="outdoor",
            lighting="daylight",
            characters_and_outfits=["Akira in navy blazer"],
            action="exiting school",
        )
    ]
    sl = manifest.book_memory.build_context_slice(1, manifest.pages, window=2)
    prompt_txt = sl.to_prompt_text("zh-CN")
    assert "Prior Ending Panel Reference (Page 1 -> Page 2 Region 1)" in prompt_txt
    assert "equipment room" in prompt_txt
    assert "white shirt and pleated skirt" in prompt_txt
    assert "Next Page Continuity (Page 2 -> Page 3" in prompt_txt
    assert "school gate" in prompt_txt

    compiled = compile_panel_prompt(
        "Convert <image1> 1:1",
        panels=[
            PanelDetail(
                panel_index=1,
                location="beach court",
                indoor_or_outdoor="outdoor",
                lighting="bright sunlight",
                characters_and_outfits=["Akira in orange bikini"],
                action="diving for volleyball",
            ),
            PanelDetail(
                panel_index=2,
                location="office",
                indoor_or_outdoor="indoor",
                lighting="fluorescent ceiling light",
                characters_and_outfits=["Akira in school blazer"],
                action="bowing to coach",
            ),
        ],
        style_id="cinematic_live_action",
    )
    assert "PER-PANEL CONTINUITY" in compiled
    assert "P1 [outdoor|beach court|bright sunlight]: Akira in orange bikini" in compiled
    assert "P2 [indoor|office|fluorescent ceiling light]: Akira in school blazer" in compiled


@pytest.mark.asyncio
async def test_audit_page_panels_full_page_hash_bound_and_verify_and_heal(tmp_path: Path) -> None:
    from manga_remake.memory import PanelAudit, PanelDefect
    from manga_remake.pipeline import PageCandidate
    from manga_remake.styles import TextMode

    manga = tmp_path / "qa_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    for name in ("001.jpg", "002.jpg", "003.jpg"):
        Image.new("RGB", (400, 600), (150, 150, 150)).save(manga / name, format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.text_mode = TextMode.CLEAN_TEXTLESS
    for i in range(3):
        clean_p = out / f"clean_{i}.png"
        Image.new("RGB", (200, 300), (100 + i * 20, 120, 140)).save(clean_p, format="PNG")
        manifest.pages[i].edit_prompt = "Convert <image1> 1:1"
        manifest.pages[i].clean_output_path = str(clean_p)
        manifest.pages[i].output_path = str(clean_p)
        manifest.pages[i].status = "done"
    # Lock page 2 so QA skips it.
    manifest.pages[2].locked = True
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=False), manifest)
    audit_calls: dict[int, int] = {}

    async def fake_critique(source_crop, rendered_crop, expected_facts, panel_index=1, **kw):
        assert panel_index == 0
        # Identify page by checking prompt or counter via expected_facts/call order
        # Use rendered image brightness isn't passed cleanly here; track via unique scene_summary.
        sid = expected_facts.get("scene_summary", "")
        c = audit_calls.get(sid, 0) + 1
        audit_calls[sid] = c
        if sid == "p0_cartoon" and c == 1:
            return PanelAudit(
                panel_index=0,
                verdict="fail",
                defects=[PanelDefect(code="STYLE_DRIFT_CARTOON", severity="major", observation="anime face")],
                summary="Cartoon face",
            )
        if sid == "p1_cast":
            return PanelAudit(
                panel_index=0,
                verdict="fail",
                defects=[PanelDefect(code="WRONG_CHARACTER", severity="critical", observation="wrong gender")],
                summary="Wrong cast",
            )
        return PanelAudit(panel_index=0, verdict="pass", summary="Looks real")

    manifest.pages[0].scene_summary = "p0_cartoon"
    manifest.pages[1].scene_summary = "p1_cast"
    manifest.pages[2].scene_summary = "p2_locked"

    async def fake_render_cands(page_index, count=4, cancel_event=None, **kw):
        cands = []
        for k in range(count):
            cp = out / f"heal_{page_index}_{k}.png"
            Image.new("RGB", (200, 300), (80 + k * 30, 90, 100)).save(cp, format="PNG")
            cands.append(PageCandidate(index=k, seed=500 + k, clean_path=str(cp), final_path=str(cp)))
        manifest.pages[page_index].candidates = cands
        return cands

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.vlm, "critique_panel", side_effect=fake_critique),
        patch.object(pipe.vlm, "unload_vram", new_callable=AsyncMock, return_value=True),
        patch.object(pipe.vlm, "rank_candidates", new_callable=AsyncMock, return_value={"best_index": 1, "scores": [], "summary": "best"}),
        patch.object(
            pipe.comfy,
            "probe",
            new_callable=AsyncMock,
            return_value={
                "ok": True,
                "url": "http://127.0.0.1:8510",
                "object_info": {},
                "has_qwen21_node": True,
                "has_qwen21_cache": False,
            },
        ),
        patch.object(pipe.comfy, "free_vram", new_callable=AsyncMock, return_value=True),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u.safetensors", clip_name="c.safetensors", vae_name="v.safetensors")),
        patch.object(pipe, "render_page_candidates", side_effect=fake_render_cands),
    ):
        res = await pipe.verify_and_heal_pages([0, 1, 2], max_reroll_candidates=2)

    assert res["skipped_locked"] == [2]
    assert 0 in res["healed"] and 0 in res["verified"]
    assert res["needs_review"] == [1]
    assert manifest.pages[0].verification_status == "verified"
    assert len(manifest.pages[0].verified_output_sha256) == 64
    assert manifest.pages[0].selected_candidate == 1
    assert manifest.pages[1].verification_status == "needs_review"

    # Switching candidate invalidates verification stamp.
    pipe.select_page_candidate(0, 0, lock_after=False)
    assert manifest.pages[0].verification_status == "unverified"
    assert manifest.pages[0].verified_output_sha256 == ""

    report = pipe.build_quality_report()
    assert report["locked_pages"] == [2]
    assert report["done_count"] == 3


def test_cast_quality_endpoints_and_mcp_jsonrpc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from fastapi.testclient import TestClient
    from manga_remake.mcp_server import handle_jsonrpc_message
    from manga_remake.memory import ChapterRecord
    from manga_remake.server import create_app

    monkeypatch.setattr("manga_remake.server.save_config", lambda _cfg: None)
    manga = tmp_path / "api_qa_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    for name in ("000.png", "001.jpg", "002.jpg"):
        Image.new("RGB", (300, 400), (160, 160, 160)).save(manga / name)

    cfg = AppConfig(output_root=str(out))
    app = create_app(initial_config=cfg)
    client = TestClient(app)
    assert client.post("/api/projects/open", json={"path": str(manga)}).status_code == 200

    m = app.state.studio.manifest
    m.pages[0].page_role = "cover"
    m.pages[1].page_role = "story"
    m.pages[1].chapter_id = "ch1"
    m.pages[1].characters_present = ["kase"]
    m.pages[2].page_role = "story"
    m.pages[2].chapter_id = "ch1"
    m.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Vol 1", start_page=0, end_page=2)]
    m.book_memory.characters = [
        CharacterProfile(
            char_id="kase",
            canonical_name="Akira Kase",
            chapter_ids=["ch1"],
            gender_and_pronouns="female (she/her)",
            gender_status="conflict",
            evidence_quotes=["she is a high schooler"],
        ),
        CharacterProfile(
            char_id="ghost_extra",
            canonical_name="Unnamed bystander",
            chapter_ids=["ch1"],
            gender_and_pronouns="unknown",
            gender_status="unknown",
        ),
    ]
    m.save()

    r_cast = client.get("/api/project/cast")
    assert r_cast.status_code == 200
    cast = r_cast.json()
    assert cast["conflict_count"] == 1
    # Cover page 0 MUST be excluded, and page 1 matched strictly for kase.
    kase_item = next(c for c in cast["characters"] if c["char_id"] == "kase")
    ghost_item = next(c for c in cast["characters"] if c["char_id"] == "ghost_extra")
    assert 0 not in kase_item["sample_page_indices"]
    assert kase_item["sample_page_indices"] == [1]
    assert kase_item["is_minor_extra"] is False
    # Unseen extra MUST NOT be filled with chapter-wide pages!
    assert ghost_item["sample_page_indices"] == []
    assert ghost_item["sample_refs"] == []
    assert ghost_item["is_minor_extra"] is True

    r_qr = client.get("/api/project/quality-report")
    assert r_qr.status_code == 200
    assert len(r_qr.json()["gender_conflicts"]) == 1

    # Verify MCP JSON-RPC protocol over the TestClient directly.
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "manga-remake-studio"
    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert "review_chapter_cast" in tool_names
    assert "get_quality_report" in tool_names

    call_resp = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_quality_report", "arguments": {}}},
        client=client,
    )
    assert call_resp["result"]["isError"] is False
    parsed = json.loads(call_resp["result"]["content"][0]["text"])
    assert parsed["total_pages"] == 3
    assert "resolve_cast_conflicts" in tool_names


def test_merge_reduce_windows_merges_same_arc_and_keeps_cover_break_isolated() -> None:
    from manga_remake.memory import ChapterRecord, PageScanNote, ReduceWindow, merge_reduce_windows

    # Same story with subtitle variations and shared named character MUST merge when no cover break exists.
    w1 = ReduceWindow(
        window_id="w1",
        core_start=0,
        core_end=11,
        chapters=[ChapterRecord(chapter_id="c1", title="奔ル女 — 器材室篇", start_page=0, end_page=11)],
        characters=[
            CharacterProfile(char_id="kashiki", canonical_name="鹿妻圭姫", chapter_ids=["c1"], gender_and_pronouns="female"),
        ],
    )
    w2 = ReduceWindow(
        window_id="w2",
        core_start=12,
        core_end=23,
        chapters=[ChapterRecord(chapter_id="c2", title="更衣室：鹿妻圭姫與教練", start_page=12, end_page=23)],
        characters=[
            CharacterProfile(char_id="kashiki", canonical_name="鹿妻圭姫", chapter_ids=["c2"], gender_and_pronouns="female"),
        ],
    )
    # After cover break on page 24, a different story MUST stay isolated.
    w3 = ReduceWindow(
        window_id="w3",
        core_start=25,
        core_end=30,
        chapters=[ChapterRecord(chapter_id="c3", title="奔ル女 — 新章", start_page=25, end_page=30)],
        characters=[
            CharacterProfile(char_id="kashiki", canonical_name="鹿妻圭姫", chapter_ids=["c3"], gender_and_pronouns="female"),
        ],
    )
    notes = [
        PageScanNote(page_index=i, page_role="cover" if i == 24 else "story")
        for i in range(31)
    ]
    bm = merge_reduce_windows([w1, w2, w3], notes)
    assert len(bm.chapters) == 2
    assert bm.chapters[0].start_page == 0 and bm.chapters[0].end_page == 23
    assert bm.chapters[1].start_page == 25 and bm.chapters[1].end_page == 30


@pytest.mark.asyncio
async def test_resolve_cast_conflicts_updates_unlocked_and_skips_locked(tmp_path: Path) -> None:
    from manga_remake.memory import ChapterRecord, CharacterOverride, PageScanNote

    manga = tmp_path / "resolve_book"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 600), (170, 170, 170)).save(manga / "001.jpg", format="JPEG")
    manifest = open_or_create_project(manga, out)
    manifest.pages[0].page_role = "story"
    manifest.pages[0].chapter_id = "ch1"
    manifest.pages[0].characters_present = ["blond_senior"]
    manifest.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Arc", start_page=0, end_page=0)]
    manifest.book_memory.page_notes = [PageScanNote(page_index=0, page_role="story")]
    manifest.book_memory.characters = [
        CharacterProfile(
            char_id="blond_senior",
            canonical_name="金髮前輩",
            chapter_ids=["ch1"],
            gender_and_pronouns="male/female conflict",
            gender_status="conflict",
            evidence_quotes=["晨練加油哦"],
        ),
        CharacterProfile(
            char_id="locked_char",
            canonical_name="已锁定角色",
            chapter_ids=["ch1"],
            gender_and_pronouns="female",
            gender_status="conflict",
        ),
    ]
    manifest.book_memory.character_overrides = [
        CharacterOverride(char_id="locked_char", fields={"gender_status": "conflict"}, locked=True)
    ]
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=False), manifest)
    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(
            pipe.vlm,
            "resolve_character_conflict",
            new_callable=AsyncMock,
            return_value={
                "gender_and_pronouns": "female (she/her)",
                "gender_status": "confirmed",
                "life_stage": "high_school_student",
                "appearance": "Short blond hair, athletic build",
                "reasoning": "根据制服与胸部解剖特征判定为女高中生",
            },
        ) as mock_res,
    ):
        result = await pipe.resolve_cast_conflicts()

    assert result["resolved"] == ["blond_senior"]
    assert result["skipped_locked"] == ["locked_char"]
    assert mock_res.call_count == 1
    prof = manifest.book_memory.character_by_id("blond_senior")
    assert prof is not None and prof.gender_status == "confirmed"
    assert prof.life_stage == "high_school_student"
    assert "Short blond hair" in prof.appearance
