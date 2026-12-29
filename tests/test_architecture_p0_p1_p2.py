"""Comprehensive regression suite covering Astra Ultra + Antigravity P0/P1/P2 contracts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from manga_remake import cli, server
from manga_remake.artifacts import (
    ProjectWriteLock,
    ProjectWriteLockError,
    VerificationStamp,
    VerifiedAnchor,
    compute_layout_hash,
    compute_memory_dependency_hash,
    compute_plan_hash,
    evaluate_page_verification,
    is_anchor_valid,
    make_anchor_key,
    sha256_file,
    snapshot_immutable_anchor,
)
from manga_remake.config import AppConfig
from manga_remake.director import (
    DirectorRunState,
    compile_panel_prompt,
    decide_repair_action,
    extract_gender_tag,
    validate_director_plan,
)
from manga_remake.gpu_lease import CooperativeGpuLease, GpuLeaseError
from manga_remake.harness.agent import MangaRemakeHarness
from manga_remake.llm_client import (
    LocalVLMClient,
    PagePlan,
    _coerce_env,
    _coerce_life_stage,
    _coerce_subject_gender,
)
from manga_remake.memory import (
    BookMemory,
    ChapterRecord,
    CharacterOverride,
    CharacterProfile,
    PageScanNote,
    PanelActor,
    PanelArtifact,
    PanelAudit,
    PanelDefect,
    PanelDetail,
)
from manga_remake.panels import (
    OverlayRegion,
    detect_page_layout,
)
from manga_remake.pipeline import (
    CURRENT_SCHEMA_VERSION,
    MangaPipeline,
    PageCandidate,
    ProjectManifest,
    open_or_create_project,
)
from manga_remake.rendering import RenderReference, compile_render_spec
from manga_remake.styles import TextMode
from manga_remake.text_regions import (
    associate_seeds_and_candidates,
    compose_page_text,
    detect_enclosed_bubble_candidates,
    extract_borderless_text_mask_roi,
    extract_bubble_mask_roi,
    extract_open_bubble_mask_roi,
    has_text_glyph_clusters,
)
from manga_remake.translator import BubbleItem
from manga_remake.typesetter import render_typeset_page_with_report
from manga_remake.workflows import ResolvedModels


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_project(tmp_path: Path, filenames: list[str] | None = None, size: tuple[int, int] = (400, 600)):
    manga = tmp_path / "manga"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    names = filenames or ["000.png", "001.jpg", "002.jpg"]
    for i, name in enumerate(names):
        color = (120 + i * 10, 140, 160)
        fmt = "PNG" if name.endswith(".png") else "JPEG"
        Image.new("RGB", size, color).save(manga / name, format=fmt)
    manifest = open_or_create_project(manga, out)
    return manga, out, manifest


def _draw_mock_glyph_lines(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, *, horizontal: bool = True, ink: int = 20) -> None:
    """Draw compact stroke clusters inside a bubble box resembling legible glyphs."""
    w = x2 - x1
    h = y2 - y1
    if horizontal:
        n = max(5, min(12, w // 22))
        cy = (y1 + y2) // 2
        gh = max(6, min(14, h // 3))
        step = max(10, (w - 28) // n)
        for i in range(n):
            gx = x1 + 14 + i * step
            draw.rectangle([gx, cy - gh // 2, gx + 5, cy + gh // 2], fill=ink)
    else:
        n = max(5, min(12, h // 22))
        cx = (x1 + x2) // 2
        gw = max(6, min(14, w // 3))
        step = max(10, (h - 28) // n)
        for i in range(n):
            gy = y1 + 14 + i * step
            draw.rectangle([cx - gw // 2, gy, cx + gw // 2, gy + 5], fill=ink)


def _make_four_panel_page(path: Path, size: tuple[int, int] = (600, 900), *, bridge_px: int = 0, bridge_style: str = "straight", overlay_bubble: bool = False) -> Path:
    """Create a 2x2 manga page with clean white gutters and optional foreground bridge or bubble."""
    w, h = size
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    # 4 dark bordered gray panels with 16px white gutters around center.
    mid_x, mid_y = w // 2, h // 2
    g = 8
    boxes = [
        (20, 20, mid_x - g, mid_y - g),
        (mid_x + g, 20, w - 20, mid_y - g),
        (20, mid_y + g, mid_x - g, h - 20),
        (mid_x + g, mid_y + g, w - 20, h - 20),
    ]
    for bx in boxes:
        d.rectangle(bx, fill=(180, 180, 180), outline=(15, 15, 15), width=3)

    if overlay_bubble:
        # Speech bubble crossing horizontal gutter between top-right and bottom-right panels.
        bx = (mid_x + 80, mid_y - 45, mid_x + 170, mid_y + 45)
        d.ellipse(bx, fill=(255, 255, 255), outline=(15, 15, 15), width=2)
        _draw_mock_glyph_lines(d, bx[0] + 10, bx[1] + 10, bx[2] - 10, bx[3] - 10, horizontal=False)

    if bridge_px > 0:
        if bridge_style == "straight":
            d.rectangle([mid_x - 100, mid_y - g - 4, mid_x - 100 + bridge_px - 1, mid_y + g + 4], fill=(20, 20, 20))
        elif bridge_style == "diagonal":
            d.line([mid_x - 120, mid_y - g - 6, mid_x - 80, mid_y + g + 6], fill=(20, 20, 20), width=bridge_px)
        elif bridge_style == "antialiased":
            # Soft gray antialiased stroke (<215) across the horizontal gutter.
            d.line([mid_x - 120, mid_y - g - 5, mid_x - 100, mid_y + g + 5], fill=(170, 170, 170), width=bridge_px)

    im.save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# P0: Gate, Role Authority, State Integrity & Verification Lineage
# ---------------------------------------------------------------------------

def test_non_story_role_lock_and_gate_blocks_registry_binding(tmp_path: Path) -> None:
    _manga, _out, m = _make_project(tmp_path, ["000.png", "001.jpg"])
    m.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Arc", start_page=1, end_page=1)]
    m.book_memory.characters = [
        CharacterProfile(char_id="hero", canonical_name="Hero", chapter_ids=["ch1"], gender_and_pronouns="female")
    ]
    m.book_memory.page_notes = [
        PageScanNote(page_index=0, page_role="cover", chapter_id="ch1"),
        PageScanNote(page_index=1, page_role="story", chapter_id="ch1"),
    ]
    m.pages[0].page_role = "cover"
    m.pages[0].edit_prompt = "Convert cover 1:1"
    m.pages[0].characters_present = ["hero"]
    m.pages[0].panel_breakdown = [
        PanelDetail(
            panel_index=1,
            edit_prompt="Draw hero",
            actors=[PanelActor(char_id="hero", name="Hero")],
        )
    ]

    gate = validate_director_plan(m.book_memory, m.pages[0], [])
    assert not gate.passed
    assert any(i.code == "NON_STORY_REGISTRY_BINDING" for i in gate.blocking_issues())


@pytest.mark.asyncio
async def test_draft_before_publish_blocks_invalid_plan_without_overwriting_valid_plan(tmp_path: Path) -> None:
    _manga, out, m = _make_project(tmp_path, ["001.jpg"])
    m.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Arc", start_page=0, end_page=0)]
    m.book_memory.page_notes = [PageScanNote(page_index=0, page_role="cover", chapter_id="ch1")]
    m.pages[0].page_role = "cover"
    m.pages[0].chapter_id = "ch1"
    m.pages[0].edit_prompt = "Prior valid cover prompt"
    m.pages[0].status = "analyzed"
    m.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=False), m)
    bad_plan = PagePlan(
        page_role="story",  # attempts to hijack authoritative cover role
        chapter_id="unknown_chapter",
        edit_prompt="Hallucinated story prompt",
        panel_breakdown=[
            PanelDetail(
                panel_index=1,
                edit_prompt="bad",
                actors=[PanelActor(char_id="ghost", name="Ghost")],
            )
        ],
    )
    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.vlm, "plan_page_edit", new_callable=AsyncMock, return_value=bad_plan),
    ):
        await pipe.analyze_pages([0], force=True, auto_understand=False)

    assert m.pages[0].page_role == "cover"  # never overwritten
    assert m.pages[0].status == "blocked"
    assert m.pages[0].gate_blocked is True
    assert m.pages[0].edit_prompt == "Prior valid cover prompt"  # never overwritten


@pytest.mark.asyncio
async def test_full_page_and_candidates_gate_block_before_gpu(tmp_path: Path) -> None:
    _manga, out, m = _make_project(tmp_path, ["000.png"])
    m.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Arc", start_page=0, end_page=0)]
    m.book_memory.page_notes = [PageScanNote(page_index=0, page_role="cover", chapter_id="ch1")]
    m.pages[0].page_role = "cover"
    m.pages[0].chapter_id = "bad_ch"
    m.pages[0].edit_prompt = "Convert cover"
    m.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=False), m)
    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.vlm, "unload_vram", new_callable=AsyncMock, return_value=True),
        patch.object(pipe.comfy, "probe", new_callable=AsyncMock, return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "free_vram", new_callable=AsyncMock, return_value=True),
        patch.object(pipe.comfy, "execute_workflow", new_callable=AsyncMock) as mock_exec,
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u", clip_name="c", vae_name="v")),
    ):
        await pipe.render_pages([0], force=True)
        assert m.pages[0].status == "blocked"
        with pytest.raises(ValueError, match="Pre-render gate blocked"):
            await pipe.render_page_candidates(0, count=2)
    assert mock_exec.call_count == 0


def test_cli_understand_all_passes_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manga, out, m = _make_project(tmp_path, ["001.jpg", "002.jpg"])
    captured: dict[str, object] = {}

    async def fake_understand(self, page_indices=None, force=False, **kw):
        captured["page_indices"] = page_indices
        return m.book_memory

    monkeypatch.setattr(MangaPipeline, "understand_book", fake_understand)
    monkeypatch.setattr(cli, "load_config", lambda: AppConfig(output_root=str(out)))
    rc = cli.main(["understand", str(manga), "--pages", "all"])
    assert rc == 0
    assert captured["page_indices"] is None


def test_verification_stamp_live_invalidation_partial_audit_missing_artifact_and_per_lang(tmp_path: Path) -> None:
    _manga, out, m = _make_project(tmp_path, ["001.jpg"])
    p = m.pages[0]
    p.chapter_id = "ch1"
    p.edit_prompt = "Original prompt"
    clean_p = out / "clean.png"
    final_zh = out / "final_zh.png"
    final_en = out / "final_en.png"
    Image.new("RGB", (200, 300), (100, 100, 100)).save(clean_p)
    Image.new("RGB", (200, 300), (110, 110, 110)).save(final_zh)
    Image.new("RGB", (200, 300), (120, 120, 120)).save(final_en)
    p.clean_output_path = str(clean_p)
    p.final_outputs = {"zh-CN": str(final_zh), "en": str(final_en)}
    p.final_output_path = str(final_zh)
    p.output_path = str(final_zh)
    p.status = "done"

    zh_sha = sha256_file(final_zh)
    stamp = VerificationStamp(
        source_sha256=sha256_file(Path(p.source_path)),
        memory_dependency_hash=compute_memory_dependency_hash(m.book_memory, p.chapter_id),
        plan_hash=compute_plan_hash(p),
        clean_sha256=sha256_file(clean_p),
        final_sha256=zh_sha,
        reviewed_layer="final",
        reviewed_sha256=zh_sha,
        covered_region_ids=[0],
        language="zh-CN",
        text_mode=m.text_mode.value,
        text_complete=True,
    )
    p.page_audit = PanelAudit(panel_index=0, verdict="pass", summary="ok")
    p.verification_stamp = stamp
    p.final_verification_stamps["zh-CN"] = stamp
    p.verification_status = "verified"
    p.verified_output_sha256 = stamp.reviewed_sha256

    # Exact match verifies.
    st_ok, _ = evaluate_page_verification(p, m, lang="zh-CN")
    assert st_ok == "verified"

    # Per-language check: en has NOT been reviewed -> unverified, while zh-CN remains verified.
    st_en, _ = evaluate_page_verification(p, m, lang="en")
    assert st_en != "verified"
    st_zh_again, _ = evaluate_page_verification(p, m, lang="zh-CN")
    assert st_zh_again == "verified"

    # Partial audit missing a panel -> cannot verify.
    p.panel_artifacts[1] = PanelArtifact(panel_index=1, image_path=str(clean_p), image_sha256=sha256_file(clean_p))
    p.panel_artifacts[2] = PanelArtifact(panel_index=2, image_path=str(clean_p), image_sha256=sha256_file(clean_p))
    st_partial, _ = evaluate_page_verification(p, m, lang="zh-CN")
    assert st_partial != "verified"
    p.panel_artifacts.clear()

    # Overwriting output bytes invalidates verification.
    Image.new("RGB", (200, 300), (200, 50, 50)).save(final_zh)
    st_bytes, _ = evaluate_page_verification(p, m, lang="zh-CN")
    assert st_bytes != "verified"
    Image.new("RGB", (200, 300), (110, 110, 110)).save(final_zh)
    assert evaluate_page_verification(p, m, lang="zh-CN")[0] == "verified"

    # Editing plan invalidates verification AND live quality report reflects it immediately.
    p.edit_prompt = "Edited prompt"
    st_plan, _ = evaluate_page_verification(p, m, lang="zh-CN")
    assert st_plan != "verified"
    pipe = MangaPipeline(AppConfig(output_root=str(out)), m)
    rep = pipe.build_quality_report()
    assert 0 not in rep["pages_by_verification"]["verified"]

    # Missing file on disk invalidates verification even if manifest claims verified.
    final_zh.unlink()
    m.save()
    reloaded = ProjectManifest.load(Path(m.output_dir) / "project_manifest.json")
    assert evaluate_page_verification(reloaded.pages[0], reloaded, lang="zh-CN")[0] != "verified"


def test_anchor_key_preserves_word_chars_and_tampered_anchor_rejected(tmp_path: Path) -> None:
    key = make_anchor_key("ch1", "Akira-Kase:v2")
    assert key == "ch1:akira-kase:v2"
    assert "akira" in key

    src = tmp_path / "cand.png"
    Image.new("RGB", (100, 100), (50, 100, 150)).save(src)
    dst, digest = snapshot_immutable_anchor(tmp_path, src)
    va = VerifiedAnchor(
        key=key,
        kind="character",
        snapshot_path=str(dst),
        image_sha256=digest,
        source_page_index=1,
        source_panel_index=1,
        actor_ids=["akira"],
        memory_dependency_hash="c" * 24,
        plan_hash="b" * 24,
    )
    assert is_anchor_valid(va) is True
    # Tamper bytes on disk.
    Image.new("RGB", (100, 100), (255, 0, 0)).save(Path(va.snapshot_path))
    assert is_anchor_valid(va) is False


@pytest.mark.asyncio
async def test_harness_finish_downgrades_if_plan_mutated_after_audit(tmp_path: Path) -> None:
    _manga, out, m = _make_project(tmp_path, ["001.jpg"])
    p = m.pages[0]
    p.edit_prompt = "ok"
    out_img = out / "final.png"
    Image.new("RGB", (200, 300), (90, 90, 90)).save(out_img)
    p.clean_output_path = str(out_img)
    p.final_output_path = str(out_img)
    p.final_outputs = {m.target_language: str(out_img)}
    p.output_path = str(out_img)
    out_sha = sha256_file(out_img)
    st_h = VerificationStamp(
        source_sha256=sha256_file(Path(p.source_path)),
        memory_hash=compute_memory_dependency_hash(m.book_memory, p.chapter_id),
        plan_hash=compute_plan_hash(p),
        clean_sha256=out_sha,
        final_sha256=out_sha,
        reviewed_layer="final",
        reviewed_sha256=out_sha,
        covered_region_ids=[0],
        language=m.target_language,
        text_mode=m.text_mode.value,
        text_complete=True,
    )
    p.page_audit = PanelAudit(panel_index=0, verdict="pass", summary="ok")
    p.verification_stamp = st_h
    p.final_verification_stamps[m.target_language] = st_h
    p.verification_status = "verified"

    pipe = MangaPipeline(AppConfig(output_root=str(out)), m)
    harness = MangaRemakeHarness(pipe, max_turns=4)

    # Simulate VLM claiming finish on page 0 AFTER editing prompt without re-audit.
    p.edit_prompt = "mutated after audit"
    fake_turns = [
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "finish_task",
                    "arguments": {"summary": "All done", "verified_pages": [0]},
                }
            ],
        }
    ]
    with patch.object(pipe.vlm, "chat_with_tools", new_callable=AsyncMock, side_effect=fake_turns):
        summary = await harness.run(goal="verify page 0", target_pages=[0])
    assert summary.status == "needs_review"
    assert summary.verified_pages == []


def test_project_write_lock_and_upload_blocked_while_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _manga, out, m = _make_project(tmp_path, ["001.jpg"])
    lock1 = ProjectWriteLock(Path(m.output_dir), owner="job-1")
    lock2 = ProjectWriteLock(Path(m.output_dir), owner="job-2")
    lock1.acquire()
    try:
        with pytest.raises(ProjectWriteLockError):
            lock2.acquire()
    finally:
        lock1.release()
    # Now acquirable again.
    lock2.acquire()
    lock2.release()

    monkeypatch.setattr(server, "save_config", lambda _cfg: None)
    app = server.create_app(AppConfig(output_root=str(out)))
    app.state.studio.manifest = m
    app.state.studio.job_info["running"] = True
    client = TestClient(app)
    resp = client.post(
        "/api/projects/upload",
        files=[("files", ("002.jpg", b"\xff\xd8\xff\xe0dummy", "image/jpeg"))],
    )
    assert resp.status_code == 409


@pytest.mark.asyncio
async def test_unconfirmed_unload_vram_blocks_comfy_and_lease_errors(tmp_path: Path) -> None:
    _manga, out, m = _make_project(tmp_path, ["001.jpg"])
    m.pages[0].edit_prompt = "Convert 1:1"
    m.save()
    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=False), m)

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.comfy, "probe", new_callable=AsyncMock, return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "execute_workflow", new_callable=AsyncMock) as mock_exec,
        patch.object(pipe.vlm, "unload_vram", new_callable=AsyncMock, return_value=False),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u", clip_name="c", vae_name="v")),
    ):
        with pytest.raises(RuntimeError, match="VRAM unload"):
            await pipe.render_pages([0], force=True)
    assert mock_exec.call_count == 0


def test_corrupt_manifest_preserved_future_schema_rejected_and_sha_invalidation(tmp_path: Path) -> None:
    # 1. Corrupt manifest preserved untouched.
    bad = tmp_path / "project_manifest.json"
    bad.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Corrupt manifest"):
        ProjectManifest.load(bad)
    assert bad.read_text(encoding="utf-8") == "{corrupt json"

    # 2. Future schema rejected.
    fut = tmp_path / "future_manifest.json"
    fut.write_text(json.dumps({"schema_version": CURRENT_SCHEMA_VERSION + 10, "project_id": "x", "source_dir": ".", "output_dir": "."}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="newer"):
        ProjectManifest.load(fut)

    # 3. Same-name source file with changed SHA invalidates cached plan/output/verification.
    manga, out, m = _make_project(tmp_path, ["001.jpg"])
    p = m.pages[0]
    p.edit_prompt = "stale prompt"
    p.status = "done"
    p.verification_status = "verified"
    m.save()
    Image.new("RGB", (400, 600), (255, 0, 0)).save(manga / "001.jpg", format="JPEG")
    reopened = open_or_create_project(manga, out)
    assert reopened.pages[0].status == "pending"
    assert reopened.pages[0].verification_status == "unverified"
    assert reopened.pages[0].edit_prompt == ""


@pytest.mark.asyncio
async def test_scoped_cancel_skips_comfy_during_audit_and_interrupts_when_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _manga, out, m = _make_project(tmp_path, ["001.jpg"])
    monkeypatch.setattr(server, "save_config", lambda _cfg: None)
    app = server.create_app(AppConfig(output_root=str(out)))
    app.state.studio.manifest = m
    app.state.studio.job_info["running"] = True
    app.state.studio.job_info["kind"] = "qa"
    app.state.studio.active_comfy_prompt_id = ""
    client = TestClient(app)

    with patch("manga_remake.server.ComfyUIClient.interrupt", new_callable=AsyncMock) as mock_int:
        assert client.post("/api/jobs/cancel").status_code == 200
        assert mock_int.call_count == 0

        app.state.studio.active_comfy_prompt_id = "pid-123"
        app.state.studio.job_info["running"] = True
        assert client.post("/api/jobs/cancel").status_code == 200
        mock_int.assert_awaited_once_with("http://127.0.0.1:8510", prompt_id="pid-123")


def test_gpu_lease_heartbeat_lost_after_three_failures() -> None:
    class _FailClient:
        async def post(self, *a, **kw):
            raise RuntimeError("coordinator down")

    lease = CooperativeGpuLease(heartbeat_seconds=0.01)
    lease.lease_id = "lease-1"
    lease._client = _FailClient()  # type: ignore[assignment]

    async def _run():
        with patch("manga_remake.gpu_lease.asyncio.sleep", new_callable=AsyncMock):
            await lease._heartbeat_loop()

    asyncio.run(_run())
    assert lease.lost is True
    with pytest.raises(GpuLeaseError):
        lease.ensure_active()


# ---------------------------------------------------------------------------
# P1: Domain Purification, Semantic Generalization & Closed-Loop Repair
# ---------------------------------------------------------------------------

def test_zero_book_specific_entities_in_source() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src" / "manga_remake"
    forbidden = [
        "加濑晶", "加瀨晶", "小野田", "西泽高", "西澤高",
        "Cracked Crystal", "奔ル女", "Hashiru Onna",
        "Nishizawa", "Onoda", "Akira Kase", "KADU-LOVEHO",
        "する", "ぴく", "パチン",
    ]
    hits: list[tuple[str, str]] = []
    for py in src_dir.rglob("*.py"):
        txt = py.read_text(encoding="utf-8")
        for tok in forbidden:
            if tok in txt:
                hits.append((str(py.relative_to(src_dir)), tok))
    assert hits == [], f"Found book-specific leaks: {hits}"


@pytest.mark.asyncio
async def test_coercers_style_aware_critique_and_neutral_prompts(tmp_path: Path) -> None:
    assert _coerce_subject_gender("female only") == "female"
    assert extract_gender_tag("young woman in jacket") == "female"
    assert _coerce_life_stage("university student") == "young_adult"
    assert _coerce_env("rain") == "unknown"

    # Unknown identity does NOT inject gender lock, and explicit night skips daylight exposure override.
    p_unk = compile_panel_prompt(
        "Convert <image1> 1:1",
        panel=PanelDetail(panel_index=1, subject_gender="unknown", indoor_or_outdoor="outdoor", lighting="night streetlights"),
        style_id="cinematic_live_action",
    )
    assert "EXPOSURE INTENT:" not in p_unk
    assert "SUBJECT GENDER:" not in p_unk

    # Anime style is not penalized as cartoon drift in critique/ranking prompts.
    vlm = LocalVLMClient()
    src = tmp_path / "src.png"
    ren = tmp_path / "ren.png"
    Image.new("RGB", (100, 100), (120, 120, 120)).save(src)
    Image.new("RGB", (100, 100), (130, 130, 130)).save(ren)
    captured_msgs: list[str] = []

    async def fake_chat(messages, **kw):
        captured_msgs.append(json.dumps(messages, ensure_ascii=False))
        return {"verdict": "pass", "defects": [], "summary": "ok", "best_index": 0, "scores": []}

    with patch.object(vlm, "chat_json", side_effect=fake_chat):
        await vlm.critique_panel(src.read_bytes(), ren.read_bytes(), {"style_name": "Full Color Anime"}, style_id="full_color_anime")
        await vlm.rank_candidates(src, [ren, ren], "Full Color Anime", style_id="full_color_anime")

    assert len(captured_msgs) == 2
    assert "anime" in captured_msgs[0].lower()
    assert "live-action" not in captured_msgs[1].lower() or "match" in captured_msgs[1].lower()


def test_memory_dependency_hash_is_content_addressed() -> None:
    bm = BookMemory(
        chapters=[ChapterRecord(chapter_id="ch1", title="A", start_page=0, end_page=1)],
        characters=[CharacterProfile(char_id="c1", canonical_name="Alice", chapter_ids=["ch1"], appearance="short hair")],
    )
    h1 = compute_memory_dependency_hash(bm, "ch1")
    bm.characters[0].appearance = "long braided hair"
    h2 = compute_memory_dependency_hash(bm, "ch1")
    assert h1 != h2


def test_repair_action_routing_and_repeat_stop() -> None:
    # PLAN_HALLUCINATION -> replan_and_rerender
    assert (
        decide_repair_action(
            [PanelAudit(panel_index=1, verdict="fail", defects=[PanelDefect(code="PLAN_HALLUCINATION", origin="plan")])]
        )
        == "replan_and_rerender"
    )

    # ANATOMY_DEFECT -> gpu_repair_panel (split) / gpu_reroll_candidates (full page)
    assert (
        decide_repair_action(
            [PanelAudit(panel_index=1, verdict="fail", defects=[PanelDefect(code="ANATOMY_DEFECT", origin="render")])],
            split_mode=True,
        )
        == "gpu_repair_panel"
    )
    assert (
        decide_repair_action(
            [PanelAudit(panel_index=1, verdict="fail", defects=[PanelDefect(code="ANATOMY_DEFECT", origin="render")])],
            split_mode=False,
        )
        == "gpu_reroll_candidates"
    )

    # TEXT_OVERFLOW -> cpu_retypeset (zero GPU)
    assert (
        decide_repair_action(
            [PanelAudit(panel_index=1, verdict="fail", defects=[PanelDefect(code="TEXT_OVERFLOW", origin="typeset")])]
        )
        == "cpu_retypeset"
    )

    # Uncertain verdict -> needs_review (never promote anchor or blind reroll)
    assert decide_repair_action([PanelAudit(panel_index=1, verdict="uncertain")]) == "needs_review"

    # Memory conflict with locked override -> needs_review
    assert (
        decide_repair_action(
            [PanelAudit(panel_index=1, verdict="fail", defects=[PanelDefect(code="WRONG_CHARACTER", origin="memory")])],
            has_locked_override=True,
        )
        == "needs_review"
    )
    assert (
        decide_repair_action(
            [PanelAudit(panel_index=1, verdict="fail", defects=[PanelDefect(code="WRONG_CHARACTER", origin="memory")])],
            has_locked_override=False,
        )
        == "resolve_memory"
    )


# ---------------------------------------------------------------------------
# P2: Text Regions, Panel Safety & Immutable RenderSpec
# ---------------------------------------------------------------------------

def test_text_regions_sms_open_borderless_curtain_and_mixed_success(tmp_path: Path) -> None:
    # 1. Dual stacked horizontal SMS bubbles (aspect ~0.17) + coarse single seed covering BOTH.
    sms_src = tmp_path / "sms.png"
    sms_base = tmp_path / "sms_base.png"
    im = Image.new("RGB", (600, 900), (90, 95, 100))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([30, 180, 260, 218], radius=12, fill=(255, 255, 255), outline=(20, 20, 20), width=2)
    _draw_mock_glyph_lines(d, 40, 184, 250, 214, horizontal=True)
    d.rounded_rectangle([40, 232, 290, 274], radius=12, fill=(255, 255, 255), outline=(20, 20, 20), width=2)
    _draw_mock_glyph_lines(d, 50, 236, 280, 270, horizontal=True)
    im.save(sms_src)
    Image.new("RGB", (600, 900), (60, 120, 180)).save(sms_base)

    cands = detect_enclosed_bubble_candidates(sms_src)
    assert len(cands) == 2
    matched, unmatched = associate_seeds_and_candidates([[0.03, 0.18, 0.52, 0.34]], cands)
    assert len(matched) == 2
    assert unmatched == []

    # 2. Bright curtain with 2 long dark stripes MUST be rejected.
    curtain = Image.new("L", (120, 160), 255)
    cd = ImageDraw.Draw(curtain)
    cd.rectangle([28, 12, 34, 148], fill=20)
    cd.rectangle([78, 12, 84, 148], fill=20)
    assert has_text_glyph_clusters(curtain.tobytes(), bytes([255]) * (120 * 160), 120, 160) is False

    # 3. Open bubble touching bottom border extracted cleanly.
    open_im = Image.new("L", (120, 160), 100)
    od = ImageDraw.Draw(open_im)
    od.rounded_rectangle([20, 20, 100, 170], radius=24, fill=255, outline=15, width=3)
    _draw_mock_glyph_lines(od, 32, 36, 88, 148, horizontal=False)
    om = extract_open_bubble_mask_roi(open_im, touches_bottom=True)
    assert om is not None

    # 4. Borderless dark text on pure white background.
    bl_im = Image.new("L", (180, 80), 255)
    bd = ImageDraw.Draw(bl_im)
    _draw_mock_glyph_lines(bd, 12, 16, 168, 64, horizontal=True)
    blm = extract_borderless_text_mask_roi(bl_im)
    assert blm is not None

    # 5. Mixed-success: 1 bubble found + 1 explicit BubbleItem missing source_text/pixel -> complete=False.
    out_mix = tmp_path / "mix.png"
    res = compose_page_text(
        source_path=sms_src,
        base_image_path=sms_base,
        output_path=out_mix,
        bubbles=[
            BubbleItem(id="b_found", bbox=[0.05, 0.20, 0.43, 0.24], source_text="hi"),
            BubbleItem(id="b_missing", bbox=[0.70, 0.70, 0.90, 0.85], source_text=""),
        ],
        seed_boxes=None,
        target_language="keep_original",
        text_mode="preserve_original_bubbles",
        same_language=True,
    )
    assert "b_found" in res.preserved_ids
    assert "b_missing" in res.unresolved_ids
    assert res.complete is False


def test_typesetter_overflow_and_panel_bbox_scaling(tmp_path: Path) -> None:
    base = tmp_path / "base.png"
    out = tmp_path / "out.png"
    Image.new("RGB", (600, 900), (80, 80, 80)).save(base)
    tiny_bubble = BubbleItem(
        id="b_tiny",
        bbox=[0.10, 0.10, 0.16, 0.14],
        source_text="X",
        translations={"en": "This is an extraordinarily long sentence that cannot possibly fit inside such a tiny bubble box without overflowing!"},
    )
    _, overflow = render_typeset_page_with_report(
        base_image_path=base,
        bubbles=[tiny_bubble],
        target_language="en",
        output_path=out,
        panel_bboxes=[[0, 0, 1200, 900]],
        source_size=(1200, 1800),
    )
    assert "b_tiny" in overflow


def test_panel_layout_overlay_safety_and_limb_bridges(tmp_path: Path) -> None:
    # Confirmed bubble crossing gutter allows split.
    p_ov = _make_four_panel_page(tmp_path / "ov.png", overlay_bubble=True)
    # Without overlay confirmation -> bridge blocks split!
    lay_unconfirmed = detect_page_layout(
        p_ov,
        confirmed_overlays=[OverlayRegion(region_id="u1", bbox=[0.60, 0.44, 0.82, 0.56], confirmed=False)],
    )
    assert len(lay_unconfirmed.logical_panels) < 4
    lay_confirmed = detect_page_layout(
        p_ov,
        confirmed_overlays=[OverlayRegion(region_id="c1", bbox=[0.62, 0.44, 0.80, 0.56], confirmed=True)],
    )
    assert len(lay_confirmed.logical_panels) == 4

    # 3px, 6px, 12px straight / diagonal / antialiased bridges ALL prevent unsafe 4-panel split.
    for w_px in (3, 6, 12):
        for style in ("straight", "diagonal", "antialiased"):
            pb = _make_four_panel_page(tmp_path / f"b_{style}_{w_px}.png", bridge_px=w_px, bridge_style=style)
            lay = detect_page_layout(pb)
            assert len(lay.logical_panels) < 4, f"unsafe split for {style} {w_px}px"
            if w_px <= 6:
                assert any(i.reason == "foreground_bridge" for i in lay.unresolved_boundaries), f"missed {style} {w_px}px"


def test_render_spec_with_seed_is_pure_seed_variant() -> None:
    cfg = AppConfig()
    models = ResolvedModels(unet_name="u.safetensors", clip_name="c.safetensors", vae_name="v.safetensors")
    spec = compile_render_spec(
        source_hash="s" * 64,
        region_id="p01",
        layout_hash="l" * 16,
        plan_hash="p" * 24,
        prompt="Convert <image1> 1:1",
        negative_prompt="blurry",
        config=cfg,
        models=models,
        resolution=1024,
        seed=42,
        references=[RenderReference(role="char", key="ch1:char:a", path="a.png", sha256="r" * 64)],
        filename_prefix="test/p1",
    )
    spec2 = spec.with_seed(999)
    assert spec2.seed == 999
    assert spec2.input_hash != spec.input_hash
    assert spec2.prompt == spec.prompt
    assert spec2.negative_prompt == spec.negative_prompt
    assert spec2.references == spec.references
    assert spec2.resolved_models == spec.resolved_models
    assert spec2.resolution == spec.resolution
    assert spec2.steps == spec.steps
    assert spec2.cfg == spec.cfg


# ---------------------------------------------------------------------------
# v4 Grounded Architecture Regressions
# ---------------------------------------------------------------------------

def test_v4_project_write_lock_respects_live_pid_and_reclaims_dead_pid(tmp_path: Path) -> None:
    import os
    import time

    lock = ProjectWriteLock(tmp_path, owner="test", stale_seconds=0.1)
    lock_file = tmp_path / ".project.lock"
    # Live PID (current process parent or self via monkeypatched _pid_alive) MUST NOT be stolen even if ancient.
    lock_file.write_text(
        json.dumps({"pid": 999991, "owner": "other", "ts": time.time() - 99999}),
        encoding="utf-8",
    )
    with patch("manga_remake.artifacts._pid_alive", return_value=True):
        with pytest.raises(ProjectWriteLockError):
            lock.acquire()
    assert lock_file.exists()

    # Dead PID MUST be cleanly reclaimed.
    with patch("manga_remake.artifacts._pid_alive", return_value=False):
        lock.acquire()
    try:
        info = json.loads(lock_file.read_text(encoding="utf-8"))
        assert info["pid"] == os.getpid()
    finally:
        lock.release()
    assert not lock_file.exists()


def test_v4_layout_drift_caught_by_gate_and_verification(tmp_path: Path) -> None:
    from manga_remake.layout.geometry import DetectedPanel

    _manga, out, m = _make_project(tmp_path, ["001.jpg"])
    p = m.pages[0]
    p.chapter_id = "ch1"
    m.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Arc", start_page=0, end_page=0)]
    m.book_memory.page_notes = [PageScanNote(page_index=0, page_role="story", chapter_id="ch1")]

    layout_a = [
        DetectedPanel(panel_index=1, region_id="r_aaa", bbox=[0, 0, 200, 300], norm_bbox=[0, 0, 0.5, 0.5]),
        DetectedPanel(panel_index=2, region_id="r_bbb", bbox=[200, 0, 400, 300], norm_bbox=[0.5, 0, 1.0, 0.5]),
    ]
    layout_swapped = [
        DetectedPanel(panel_index=1, region_id="r_bbb", bbox=[200, 0, 400, 300], norm_bbox=[0.5, 0, 1.0, 0.5]),
        DetectedPanel(panel_index=2, region_id="r_aaa", bbox=[0, 0, 200, 300], norm_bbox=[0, 0, 0.5, 0.5]),
    ]
    p.plan_layout_hash = compute_layout_hash(layout_a)
    p.panel_breakdown = [
        PanelDetail(panel_index=1, edit_prompt="Panel 1"),
        PanelDetail(panel_index=2, edit_prompt="Panel 2"),
    ]
    gate = validate_director_plan(m.book_memory, p, layout_swapped)
    assert not gate.passed
    assert any(i.code == "LAYOUT_DRIFT" for i in gate.blocking_issues())

    # Verification stamp invalidates when layout_hash mismatches.
    clean_p = out / "clean_drift.png"
    Image.new("RGB", (200, 300), (100, 100, 100)).save(clean_p)
    sha = sha256_file(clean_p)
    p.clean_output_path = str(clean_p)
    p.final_outputs = {"zh-CN": str(clean_p)}
    p.final_output_path = str(clean_p)
    p.output_path = str(clean_p)
    p.page_audit = PanelAudit(panel_index=0, verdict="pass", summary="ok")
    stamp = VerificationStamp(
        source_sha256=sha256_file(Path(p.source_path)),
        layout_hash=compute_layout_hash(layout_a),
        plan_hash=compute_plan_hash(p),
        memory_dependency_hash=compute_memory_dependency_hash(m.book_memory, p.chapter_id),
        clean_sha256=sha,
        final_sha256=sha,
        reviewed_layer="final",
        reviewed_sha256=sha,
        language="zh-CN",
        text_mode=m.text_mode.value,
        text_complete=True,
    )
    p.verification_stamp = stamp
    p.final_verification_stamps["zh-CN"] = stamp
    p.verification_status = "verified"
    p.verified_output_sha256 = sha

    st_ok, _ = evaluate_page_verification(p, m, layout=layout_a, lang="zh-CN")
    assert st_ok == "verified"
    st_drift, reasons = evaluate_page_verification(p, m, layout=layout_swapped, lang="zh-CN")
    assert st_drift != "verified"
    assert any("layout_hash" in r for r in reasons)


@pytest.mark.asyncio
async def test_v4_no_full_panel_image2_bleed_and_no_stale_clean_reuse(tmp_path: Path) -> None:
    from manga_remake.artifacts import VerifiedAnchor

    manga = tmp_path / "manga"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    p_path = manga / "002.png"
    _make_four_panel_page(p_path)
    m = open_or_create_project(manga, out)
    p = m.pages[0]
    p.chapter_id = "ch1"
    p.scene_id = "s1"
    m.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Arc", start_page=0, end_page=0)]
    m.book_memory.page_notes = [PageScanNote(page_index=0, page_role="story", chapter_id="ch1")]

    # Seed an unrelated verified scene anchor snapshot and a stale clean output file with WRONG spec hash.
    anchor_img = out / "fake_scene.png"
    Image.new("RGB", (200, 200), (50, 90, 130)).save(anchor_img)
    m.verified_scene_anchors["ch1:s1"] = str(anchor_img)
    stale_clean = out / "pages_clean" / "0000_002.png"
    stale_clean.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 900), (20, 20, 20)).save(stale_clean)
    p.clean_output_path = str(stale_clean)
    p.clean_render_spec_hash = "stale_hash_does_not_match"

    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=True), m)
    lay = pipe.get_page_layout(0).as_detected_panels()
    assert len(lay) == 4
    p.plan_layout_hash = compute_layout_hash(lay)
    p.edit_prompt = "Convert page"
    p.panel_breakdown = [PanelDetail(panel_index=dp.panel_index, scene_id="s1", edit_prompt=f"Draw P{dp.panel_index}") for dp in lay]
    m.save()

    uploaded_prefixes: list[str] = []
    exec_calls = 0

    async def _fake_upload(path_or_bytes, *args, **kw):
        fname = str(args[0] if args else kw.get("name") or kw.get("filename") or "upload.png")
        uploaded_prefixes.append(fname)
        return fname

    async def _fake_exec(*args, **kw):
        nonlocal exec_calls
        exec_calls += 1
        img = Image.new("RGB", (512, 512), (180, 160, 140))
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), f"out_{exec_calls}.png"

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.vlm, "unload_vram", new_callable=AsyncMock, return_value=True),
        patch.object(pipe.comfy, "probe", new_callable=AsyncMock, return_value={"ok": True, "url": "http://127.0.0.1:8510", "object_info": {}, "has_qwen21_node": True, "has_qwen21_cache": False}),
        patch.object(pipe.comfy, "free_vram", new_callable=AsyncMock, return_value=True),
        patch.object(pipe.comfy, "upload_image", side_effect=_fake_upload),
        patch.object(pipe.comfy, "execute_workflow", side_effect=_fake_exec),
        patch("manga_remake.pipeline.auto_select_models", return_value=ResolvedModels(unet_name="u", clip_name="c", vae_name="v")),
    ):
        await pipe.render_pages([0], force=False)

    # Stale clean file MUST NOT be reused -> all 4 panels must render!
    assert exec_calls == 4, f"status={p.status} error={p.error}"
    # ZERO panel anchor or scene anchor uploads (<image2> full-panel bleed is completely dead)!
    assert not any("panchor_" in n or "scene_" in n or "fake_scene" in n for n in uploaded_prefixes)
    assert p.clean_render_spec_hash and p.clean_render_spec_hash != "stale_hash_does_not_match"


def test_v4_container_seed_rejection_and_internal_panel_open_bubble(tmp_path: Path) -> None:
    from manga_remake.text_regions import _is_invalid_container_seed, composite_verified_source_regions

    # Panel-sized seed rejected.
    assert _is_invalid_container_seed([0.05, 0.05, 0.48, 0.48], [[0.04, 0.04, 0.49, 0.49]]) is True
    assert _is_invalid_container_seed([0.05, 0.05, 0.16, 0.18], [[0.04, 0.04, 0.49, 0.49]]) is False

    # Open speech bubble touching an INTERNAL panel border extracts cleanly when panel_bboxes supplied.
    src = tmp_path / "open_internal.png"
    base = tmp_path / "open_base.png"
    out = tmp_path / "open_out.png"
    im = Image.new("RGB", (600, 800), (140, 140, 140))
    d = ImageDraw.Draw(im)
    # Bottom panel [40, 500, 560, 760] with white half-ellipse bubble clipped by top border y=500.
    d.rectangle([40, 500, 560, 760], fill=(120, 120, 120), outline=(10, 10, 10), width=3)
    d.pieslice([120, 440, 220, 620], start=0, end=180, fill=(255, 255, 255), outline=(10, 10, 10), width=2)
    _draw_mock_glyph_lines(d, 140, 512, 200, 608, horizontal=False, ink=10)
    im.save(src)
    Image.new("RGB", (600, 800), (200, 50, 50)).save(base)

    res = composite_verified_source_regions(
        source_path=src,
        base_image_path=base,
        output_path=out,
        seed_boxes=[[118 / 600, 500 / 800, 222 / 600, 622 / 800]],
        seed_ids=["b_open"],
        seeds_are_explicit=True,
        panel_bboxes=[[40, 500, 560, 760]],
    )
    assert "b_open" in res.preserved_ids
    assert res.complete is True


@pytest.mark.asyncio
async def test_v4_same_lang_runs_ocr_when_bubbles_and_boxes_invalid(tmp_path: Path) -> None:
    manga = tmp_path / "book [中国翻訳]"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 600), (200, 200, 200)).save(manga / "001.jpg")
    m = open_or_create_project(manga, out)
    m.target_language = "zh-CN"
    m.book_memory.source_language = "zh-TW"
    # Empty bubbles AND bogus full-page container bubble_box!
    m.pages[0].bubbles = []
    m.pages[0].bubble_boxes = [[0.0, 0.0, 1.0, 1.0]]
    m.save()

    pipe = MangaPipeline(AppConfig(output_root=str(out)), m)
    fake_bubbles = [BubbleItem(id="b1", bbox=[0.1, 0.1, 0.25, 0.25], source_text="測試")]
    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch("manga_remake.pipeline.extract_and_translate_bubbles", new_callable=AsyncMock, return_value=fake_bubbles) as mock_ocr,
    ):
        await pipe.translate_pages([0], target_language="zh-CN", force=False, auto_retypeset=False)
    assert mock_ocr.call_count == 1
    assert len(m.pages[0].bubbles) == 1


def test_v4_expanded_roles_and_layout_drift_routing() -> None:
    from manga_remake.llm_client import _coerce_role
    from manga_remake.memory import NON_STORY_ROLES

    assert _coerce_role("not_a_real_role_xyz") == "unknown"
    assert "afterword" in NON_STORY_ROLES
    assert "colophon" in NON_STORY_ROLES
    assert "advertisement" in NON_STORY_ROLES
    assert "unknown" in NON_STORY_ROLES

    # LAYOUT_ERROR and LAYOUT_DRIFT MUST route to needs_review (never gpu_reroll_candidates).
    aud = PanelAudit(
        panel_index=1,
        verdict="fail",
        defects=[PanelDefect(category="LAYOUT_DRIFT", severity="major", description="order swapped")],
    )
    assert decide_repair_action([aud]) == "needs_review"
    aud2 = PanelAudit(
        panel_index=1,
        verdict="fail",
        defects=[PanelDefect(category="LAYOUT_ERROR", severity="critical", description="bad split")],
    )
    assert decide_repair_action([aud2]) == "needs_review"


@pytest.mark.asyncio
async def test_v4_mandatory_final_page_composite_audit_runs(tmp_path: Path) -> None:
    manga = tmp_path / "comp_audit"
    out = tmp_path / "out"
    manga.mkdir(parents=True, exist_ok=True)
    _make_four_panel_page(manga / "002.png")
    m = open_or_create_project(manga, out)
    pipe = MangaPipeline(AppConfig(output_root=str(out), panel_by_panel=True), m)
    p = m.pages[0]
    p.chapter_id = "ch1"
    p.edit_prompt = "Convert"
    lay = pipe.get_page_layout(0).as_detected_panels()
    p.plan_layout_hash = compute_layout_hash(lay)
    p.panel_breakdown = [PanelDetail(panel_index=dp.panel_index, edit_prompt=f"P{dp.panel_index}") for dp in lay]

    # Seed clean, final, and all 4 panel artifacts.
    clean_p = out / "clean.png"
    final_p = out / "final.png"
    Image.new("RGB", (600, 900), (150, 150, 150)).save(clean_p)
    Image.new("RGB", (600, 900), (155, 155, 155)).save(final_p)
    p.clean_output_path = str(clean_p)
    p.final_outputs = {"zh-CN": str(final_p)}
    p.final_output_path = str(final_p)
    p.output_path = str(final_p)
    p.status = "done"
    for dp in lay:
        pp = out / f"p{dp.panel_index}.png"
        Image.new("RGB", (200, 200), (150, 150, 150)).save(pp)
        p.panel_artifacts[dp.panel_index] = PanelArtifact(
            panel_index=dp.panel_index,
            image_path=str(pp),
            image_sha256=sha256_file(pp),
        )
    m.save()

    called_indices: list[int] = []

    async def _fake_critique(*args, **kw):
        idx = int(kw.get("panel_index", 0))
        called_indices.append(idx)
        return PanelAudit(panel_index=idx, verdict="pass", summary="ok")

    with (
        patch.object(pipe, "_wait_for_external_gpu_lease", new_callable=AsyncMock),
        patch.object(pipe.vlm, "critique_panel", side_effect=_fake_critique),
    ):
        report = await pipe.audit_page_panels(0)

    # All 4 panels + final composite audit (panel_index=0) MUST execute!
    assert {1, 2, 3, 4, 0}.issubset(set(called_indices))
    assert any(a.panel_index == 0 and a.verdict == "pass" for a in report)
    assert p.page_audit is not None and p.page_audit.verdict == "pass"
    st_live, _ = evaluate_page_verification(p, m, lang="zh-CN")
    assert st_live == "verified"


def test_v4_schema_version_and_bubble_box_dedup(tmp_path: Path) -> None:
    from manga_remake.llm_client import _normalize_bubble_boxes

    _manga, _out, m = _make_project(tmp_path, ["001.jpg"])
    assert m.schema_version == CURRENT_SCHEMA_VERSION == 4

    deduped = _normalize_bubble_boxes(
        [
            [0.775, 0.485, 0.975, 0.625],
            [0.775, 0.485, 0.975, 0.625],
            [0.778, 0.486, 0.974, 0.624],
            [0.05, 0.05, 0.20, 0.20],
        ]
    )
    assert len(deduped) == 2
    assert deduped[1] == [0.05, 0.05, 0.2, 0.2]


def test_v4_boilerplate_prompt_gate_and_wide_panel_resolution(tmp_path: Path) -> None:
    from manga_remake.pipeline import _effective_panel_resolution

    _manga, _out, m = _make_project(tmp_path, ["001.jpg"])
    p = m.pages[0]
    p.chapter_id = "ch1"
    m.book_memory.chapters = [ChapterRecord(chapter_id="ch1", title="Arc", start_page=0, end_page=0)]
    m.book_memory.page_notes = [PageScanNote(page_index=0, page_role="story", chapter_id="ch1")]
    long_dup = " ".join(["Convert this panel cleanly into cinematic live-action photography with natural textures."] * 9)
    p.panel_breakdown = [
        PanelDetail(panel_index=1, edit_prompt=long_dup),
        PanelDetail(panel_index=2, edit_prompt=long_dup),
    ]
    gate = validate_director_plan(m.book_memory, p, [])
    assert not gate.passed
    assert any(i.code == "BOILERPLATE_PROMPT" for i in gate.blocking_issues())

    # Stale <image2> inside panel edit_prompt blocked.
    p.panel_breakdown = [
        PanelDetail(panel_index=1, edit_prompt="Render P1 staying consistent with <image2> lighting."),
        PanelDetail(panel_index=2, edit_prompt="Unique concise P2 prompt describing the room."),
    ]
    gate2 = validate_director_plan(m.book_memory, p, [])
    assert not gate2.passed
    assert any(i.code == "BOILERPLATE_PROMPT" and "<image2>" in i.actual for i in gate2.blocking_issues())

    # Wide AR 4.35 strip gets short-side resolution floor; normal 1.3 panel stays at 1024.
    assert _effective_panel_resolution(1024, [0, 0, 1300, 1000]) == 1024
    assert _effective_panel_resolution(1024, [0, 2939, 2220, 3449]) >= 1120


@pytest.mark.asyncio
async def test_v4_plan_page_edit_runs_single_crop_grounding_before_binding(tmp_path: Path) -> None:
    from manga_remake.layout.geometry import DetectedPanel
    from manga_remake.memory import ContextSlice
    from manga_remake.styles import get_style

    page_path = tmp_path / "two_panel.png"
    _make_four_panel_page(page_path)
    panels = [
        DetectedPanel(panel_index=1, bbox=[20, 20, 290, 440], norm_bbox=[0.03, 0.02, 0.48, 0.49]),
        DetectedPanel(panel_index=2, bbox=[310, 20, 580, 440], norm_bbox=[0.52, 0.02, 0.97, 0.49]),
    ]
    vlm = LocalVLMClient()
    seen_prompts: list[str] = []

    async def _fake_chat(messages, max_tokens=1600, temperature=None):
        usr = messages[1]["content"]
        txt = usr[0]["text"] if isinstance(usr, list) else str(usr)
        seen_prompts.append(txt)
        if len(seen_prompts) <= 2:
            return {
                "panel_index": len(seen_prompts),
                "subjects": [{"position": "foreground", "pose": "sitting", "drawn_gender": "male", "hair_and_face": "short", "outfit": "shirt"}],
                "setting_cues": "outdoor court",
                "visible_text": ["beach"],
                "is_screen_or_photo": False,
            }
        return {
            "page_role": "story",
            "scene_id": "s1",
            "edit_prompt": "Full page summary",
            "panel_breakdown": [
                {"panel_index": 1, "subject_gender": "male", "indoor_or_outdoor": "outdoor", "location": "beach", "edit_prompt": "Panel 1 male at beach."},
                {"panel_index": 2, "subject_gender": "male", "indoor_or_outdoor": "outdoor", "location": "beach", "edit_prompt": "Panel 2 male sitting."},
            ],
        }

    with patch.object(vlm, "chat_json", side_effect=_fake_chat):
        plan = await vlm.plan_page_edit(
            page_path=page_path,
            page_index=0,
            total_pages=1,
            style=get_style("cinematic_live_action"),
            text_mode=TextMode.TRANSLATE_RETYPESET,
            context_slice=ContextSlice(page_index=0),
            detected_panels=panels,
            crop_grounding=True,
        )
    assert len(seen_prompts) == 3  # 2 unbiased crop passes + 1 page plan pass
    assert "Per-Crop Unbiased Visual Facts" in seen_prompts[2]
    assert "drawn_gender" in seen_prompts[2]
    assert len(plan.panel_breakdown) == 2
    assert plan.panel_breakdown[0].subject_gender == "male"
