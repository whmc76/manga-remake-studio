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
                "UNETLoader": {"input": {"required": {"unet_name": [["qwen-image-2.1.safetensors"]]}}},
                "CLIPLoader": {"input": {"required": {"clip_name": [["qwen3vl_8b_int8_convrot_heretic.safetensors"]]}}},
                "VAELoader": {"input": {"required": {"vae_name": [["qwen_image_2.1_vae.safetensors"]]}}},
                "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}},
            },
        }
        await pipe.render_pages([0], force=True)

    assert mock_exec.call_count == 0
    assert manifest.pages[0].status == "error"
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
    assert "16-17yo Japanese high school girl" in teen_prompt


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
                "UNETLoader": {"input": {"required": {"unet_name": [["qwen-image-2.1.safetensors"]]}}},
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
    neg = "tattoo, red tattoo, scissors, underwear emblem, kana, sound effects, blurry"
    kept = sanitize_negative_prompt(neg, [p_clean])
    assert "tattoo" in kept and "scissors" in kept and "underwear emblem" in kept

    # If a story panel genuinely depicts a tattoo or scissors, strip that conflicting negative only.
    p_real = PanelDetail(panel_index=2, action="holding scissors near a dragon tattoo", edit_prompt="Real scissors and tattoo.")
    filtered = sanitize_negative_prompt(neg, [p_real])
    assert "tattoo" not in filtered
    assert "scissors" not in filtered
    assert "kana" in filtered

    compiled = compile_panel_prompt("Render <image1>.", panel=p_clean, erase_sfx=True)
    assert "SFX & OVERLAY ERASURE" in compiled
    assert "NEVER turn SFX ink strokes into real objects" in compiled


def test_panel_splitter_handles_minor_gutter_crossing(tmp_path: Path) -> None:
    p = tmp_path / "crossing.jpg"
    im = Image.new("RGB", (600, 900), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    # Two dark panels separated by a white gutter, crossed by a ~5% vertical dark stroke (hair/bubble overlap).
    draw.rectangle([20, 20, 580, 420], fill=(90, 90, 90), outline=(0, 0, 0), width=4)
    draw.rectangle([20, 460, 580, 880], fill=(110, 110, 110), outline=(0, 0, 0), width=4)
    draw.rectangle([280, 390, 315, 490], fill=(30, 30, 30))
    im.save(p, format="JPEG")

    panels = detect_manga_panels(p)
    assert len(panels) == 2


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
    from manga_remake.memory import ChapterRecord

    manga = tmp_path / "manga [中国翻訳]"
    out = tmp_path / "out"
    _make_two_panel_manga(manga / "001.jpg")
    _make_two_panel_manga(manga / "002.jpg")
    manifest = open_or_create_project(manga, out)
    manifest.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Story", start_page=0, end_page=1)]
    manifest.book_memory.scanned_pages = [0, 1]
    manifest.book_memory.source_language = "zh-TW"
    manifest.target_language = "zh-CN"
    manifest.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out)), manifest)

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
    ) as mock_single:
        summary = await pipe.plan_whole_book(page_indices=[0, 1], batch_size=4)

    assert mock_batch.call_count == 1
    assert mock_single.call_count == 0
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
