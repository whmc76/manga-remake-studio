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
