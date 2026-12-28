"""CLI entry point: manga-remake serve | doctor | understand | translate | retypeset | run."""

from __future__ import annotations

import argparse
import asyncio
import sys
import webbrowser
from typing import Sequence

import uvicorn

from .comfy_client import ComfyUIClient
from .config import load_config
from .harness import MangaRemakeHarness
from .llm_client import LocalVLMClient
from .pipeline import MangaPipeline, export_project_cbz, open_or_create_project, parse_page_range
from .server import create_app
from .styles import TextMode
from .typesetter import probe_fonts
from .workflows import auto_select_models


def _make_logger():
    def _log(evt: dict) -> None:
        etype = evt.get("type")
        if etype in (
            "stage",
            "page_update",
            "page_skipped",
            "memory_ready",
            "harness_turn",
            "harness_tool_call",
            "harness_tool_result",
            "harness_compacted",
            "harness_done",
        ):
            msg = evt.get("message", "")
            if msg:
                print(f"[{etype}] {msg}", flush=True)
        elif etype == "comfy_progress" and evt.get("event") == "step":
            v, mx = evt.get("value", 0), evt.get("max", 0)
            if mx:
                print(f"  step {v}/{mx}", flush=True)

    return _log


async def _cmd_doctor() -> int:
    cfg = load_config()
    vlm = LocalVLMClient(base_url=cfg.llm_base_url, api_key=cfg.llm_api_key, model=cfg.llm_model)
    comfy = ComfyUIClient(base_url=cfg.comfy_url)

    vlm_info = await vlm.probe()
    comfy_info = await comfy.probe()
    fonts = probe_fonts(cfg.font_path)

    print("=== Manga Remake Studio Doctor ===")
    if vlm_info["ok"]:
        print(
            f"[OK]   Local VLM: {vlm_info['base_url']} | active={vlm_info['active_model']} | models={vlm_info['models']}"
        )
    else:
        print(f"[FAIL] Local VLM: {vlm_info['error']}")

    if fonts["ok"] == "true":
        print(f"[OK]   CJK Font:  {fonts['cjk_font']}")
        print(f"[OK]   Latin Font:{fonts['latin_font']}")
    else:
        print("[WARN] Fonts:     No TTF/OTF font discovered; Pillow default bitmap font will be used.")

    if comfy_info["ok"]:
        print(
            f"[OK]   ComfyUI:   {comfy_info['url']} | version={comfy_info['version']} | "
            f"TextEncodeQwenImage21={comfy_info['has_qwen21_node']} | QwenImage21Cache={comfy_info['has_qwen21_cache']}"
        )
        if cfg.workflow_preset != "custom":
            try:
                resolved = auto_select_models(comfy_info["object_info"], cfg)
                print(f"[OK]   UNET: {resolved.unet_name}")
                print(f"[OK]   CLIP: {resolved.clip_name}")
                print(f"[OK]   VAE:  {resolved.vae_name}")
                print(f"[OK]   LoRA: {resolved.lora_name or '(none)'}")
            except Exception as exc:
                print(f"[FAIL] Model resolution: {exc}")
                return 2
    else:
        print(f"[FAIL] ComfyUI:   {comfy_info['error']}")

    return 0 if (vlm_info["ok"] and comfy_info["ok"]) else 1


async def _cmd_understand(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.output:
        cfg.output_root = args.output
    manifest = open_or_create_project(args.input_dir, cfg.output_root)
    indices = parse_page_range(args.pages, len(manifest.pages))
    if not indices:
        print("No pages matched the requested range.", file=sys.stderr)
        return 1
    pipe = MangaPipeline(cfg, manifest, emit=_make_logger())
    memory = await pipe.understand_book(indices, force=args.force)
    print(
        f"[done] BookMemory saved to {manifest.manifest_path} "
        f"(chapters={len(memory.chapters)}, scenes={len(memory.scenes)}, "
        f"characters={len(memory.characters)}, glossary={len(memory.glossary)})"
    )
    return 0


async def _cmd_translate(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.output:
        cfg.output_root = args.output
    manifest = open_or_create_project(args.input_dir, cfg.output_root)
    indices = parse_page_range(args.pages, len(manifest.pages))
    if not indices:
        print("No pages matched the requested range.", file=sys.stderr)
        return 1
    manifest.target_language = args.lang
    manifest.save()
    pipe = MangaPipeline(cfg, manifest, emit=_make_logger())
    await pipe.translate_pages(
        indices,
        target_language=args.lang,
        force=args.force,
        auto_retypeset=args.retypeset,
    )
    print(f"[done] Manifest: {manifest.manifest_path}")
    errors = [p for p in manifest.pages if p.index in indices and p.status == "error"]
    return 1 if errors else 0


async def _cmd_agent(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.output:
        cfg.output_root = args.output
    if args.preset:
        cfg.workflow_preset = args.preset
    if args.resolution:
        cfg.resolution = args.resolution
    if args.steps:
        cfg.steps = args.steps
    if args.cfg is not None:
        cfg.cfg = args.cfg

    manifest = open_or_create_project(args.input_dir, cfg.output_root)
    if args.style:
        manifest.style_preset = args.style
    if args.custom_style:
        manifest.custom_style = args.custom_style
    if args.lang:
        manifest.target_language = args.lang
    if args.text_mode:
        manifest.text_mode = TextMode(args.text_mode)
    manifest.use_scene_anchor_ref = not args.no_scene_anchor
    manifest.save()

    target_pages = (
        parse_page_range(args.pages, len(manifest.pages)) if args.pages else None
    )
    goal = args.goal.strip() if args.goal else (
        f"Remake pages {args.pages or '1-3'} using BookMemory, produce clean base + {manifest.target_language} "
        "typeset output, visually inspect the final renders, and call finish_task."
    )
    if args.context_pages:
        goal = f"{goal}\nIf BookMemory does not cover pages {args.context_pages}, call scan_book_pages('{args.context_pages}') first."

    pipe = MangaPipeline(cfg, manifest, emit=_make_logger())
    harness = MangaRemakeHarness(pipe, max_turns=args.max_turns)
    summary = await harness.run(goal=goal, target_pages=target_pages)
    print(f"[agent] status={summary.status} turns={summary.turns} calls={summary.tool_calls_count} elapsed={summary.elapsed_s}s")
    print(f"[agent] trace={summary.trace_path}")
    print(f"[agent] summary={summary.final_summary}")
    return 0 if summary.status == "done" else 1


def _cmd_retypeset(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.output:
        cfg.output_root = args.output
    manifest = open_or_create_project(args.input_dir, cfg.output_root)
    indices = parse_page_range(args.pages, len(manifest.pages))
    if not indices:
        print("No pages matched the requested range.", file=sys.stderr)
        return 1
    pipe = MangaPipeline(cfg, manifest, emit=_make_logger())
    for idx in indices:
        out_path = pipe.retypeset_page(idx, target_language=args.lang)
        pg = manifest.pages[idx]
        print(f"[typeset] {pg.filename} -> {out_path} ({pg.elapsed_typeset_s}s)")
    return 0


async def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.output:
        cfg.output_root = args.output
    if args.preset:
        cfg.workflow_preset = args.preset
    if args.resolution:
        cfg.resolution = args.resolution
    if args.steps:
        cfg.steps = args.steps
    if args.cfg is not None:
        cfg.cfg = args.cfg

    manifest = open_or_create_project(args.input_dir, cfg.output_root)
    manifest.style_preset = args.style
    manifest.custom_style = args.custom_style or ""
    manifest.target_language = args.lang
    manifest.text_mode = TextMode(args.text_mode)
    manifest.use_scene_anchor_ref = not args.no_scene_anchor
    manifest.save()

    indices = parse_page_range(args.pages, len(manifest.pages))
    if not indices:
        print("No pages matched the requested range.", file=sys.stderr)
        return 1

    context_indices = (
        parse_page_range(args.context_pages, len(manifest.pages))
        if args.context_pages
        else None
    )

    pipe = MangaPipeline(cfg, manifest, emit=_make_logger())
    await pipe.auto_convert(
        indices,
        auto_understand=not args.no_understand,
        context_indices=context_indices,
        force=args.force,
    )

    if args.export_cbz:
        cbz = export_project_cbz(manifest, lang=args.lang)
        print(f"[export] {cbz}")

    print(f"[done] Manifest: {manifest.manifest_path}")
    errors = [p for p in manifest.pages if p.index in indices and p.status == "error"]
    return 1 if errors else 0


async def _cmd_agent(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.output:
        cfg.output_root = args.output
    if args.preset:
        cfg.workflow_preset = args.preset
    if args.resolution:
        cfg.resolution = args.resolution
    if args.steps:
        cfg.steps = args.steps
    if args.cfg is not None:
        cfg.cfg = args.cfg

    manifest = open_or_create_project(args.input_dir, cfg.output_root)
    if args.style:
        manifest.style_preset = args.style
    if args.custom_style:
        manifest.custom_style = args.custom_style
    if args.lang:
        manifest.target_language = args.lang
    if args.text_mode:
        manifest.text_mode = TextMode(args.text_mode)
    manifest.use_scene_anchor_ref = not args.no_scene_anchor
    manifest.save()

    target_pages = (
        parse_page_range(args.pages, len(manifest.pages)) if args.pages else None
    )
    goal = args.goal.strip() if args.goal else (
        f"Remake pages {args.pages or '1-3'} using BookMemory, produce clean base + {manifest.target_language} "
        "typeset output, visually inspect the final renders, and call finish_task."
    )
    if args.context_pages:
        goal = f"{goal}\nIf BookMemory does not cover pages {args.context_pages}, call scan_book_pages('{args.context_pages}') first."

    pipe = MangaPipeline(cfg, manifest, emit=_make_logger())
    harness = MangaRemakeHarness(pipe, max_turns=args.max_turns)
    summary = await harness.run(goal=goal, target_pages=target_pages)
    print(f"[agent] status={summary.status} turns={summary.turns} calls={summary.tool_calls_count} elapsed={summary.elapsed_s}s")
    print(f"[agent] trace={summary.trace_path}")
    print(f"[agent] summary={summary.final_summary}")
    return 0 if summary.status == "done" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="manga-remake", description="Manga Remake Studio CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch the Web GUI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7868)
    p_serve.add_argument("--no-browser", action="store_true")

    sub.add_parser("doctor", help="Verify local VLM, ComfyUI Qwen-Image-2.1, and fonts readiness")

    p_und = sub.add_parser("understand", help="Run Map-Reduce whole-book understanding into BookMemory")
    p_und.add_argument("input_dir", help="Path to manga folder or .cbz/.zip archive")
    p_und.add_argument("--pages", default="all", help="1-based page range e.g. '1-8' or 'all'")
    p_und.add_argument("--output", default="", help="Override output root directory")
    p_und.add_argument("--force", action="store_true")

    p_tr = sub.add_parser("translate", help="Detect/translate speech bubbles with BookMemory glossary")
    p_tr.add_argument("input_dir", help="Path to manga folder or .cbz/.zip archive")
    p_tr.add_argument("--lang", default="zh-CN", help="Target language code (e.g. zh-CN, en, ja, ko)")
    p_tr.add_argument("--pages", default="1-3", help="1-based page range")
    p_tr.add_argument("--output", default="", help="Override output root directory")
    p_tr.add_argument("--force", action="store_true", help="Re-detect bboxes from image instead of text-only translate")
    p_tr.add_argument("--retypeset", action="store_true", help="Immediately retypeset onto clean renders")

    p_rt = sub.add_parser("retypeset", help="Instant CPU-only Pillow re-typesetting from clean base images")
    p_rt.add_argument("input_dir", help="Path to manga folder or .cbz/.zip archive")
    p_rt.add_argument("--lang", default="zh-CN")
    p_rt.add_argument("--pages", default="1-3")
    p_rt.add_argument("--output", default="")

    p_run = sub.add_parser("run", help="End-to-end remake pipeline (understand -> plan -> translate -> render -> typeset)")
    p_run.add_argument("input_dir", help="Path to manga folder or .cbz/.zip archive")
    p_run.add_argument("--style", default="cinematic_live_action")
    p_run.add_argument("--custom-style", default="")
    p_run.add_argument("--lang", default="zh-CN", help="Target language code")
    p_run.add_argument(
        "--text-mode",
        choices=[m.value for m in TextMode],
        default=TextMode.TRANSLATE_RETYPESET.value,
    )
    p_run.add_argument("--context-pages", default="", help="1-based range for BookMemory understanding (e.g. '1-8')")
    p_run.add_argument("--pages", default="1-3", help="1-based range to remake (e.g. '3-4' or 'all')")
    p_run.add_argument("--output", default="", help="Override output root directory")
    p_run.add_argument("--preset", default="", help="Workflow preset override")
    p_run.add_argument("--resolution", type=int, default=0)
    p_run.add_argument("--steps", type=int, default=0)
    p_run.add_argument("--cfg", type=float, default=None)
    p_run.add_argument("--no-understand", action="store_true")
    p_run.add_argument("--no-scene-anchor", action="store_true")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--export-cbz", action="store_true")

    p_ag = sub.add_parser("agent", help="Run the lightweight multi-turn tool-calling Manga Remake Director harness")
    p_ag.add_argument("input_dir", help="Path to manga folder or .cbz/.zip archive")
    p_ag.add_argument("--goal", default="", help="Natural-language directive for the director harness")
    p_ag.add_argument("--pages", default="", help="Optional 1-based target pages hint (e.g. '3-4')")
    p_ag.add_argument("--context-pages", default="", help="Optional 1-based BookMemory range hint (e.g. '1-8')")
    p_ag.add_argument("--style", default="cinematic_live_action")
    p_ag.add_argument("--custom-style", default="")
    p_ag.add_argument("--lang", default="zh-CN")
    p_ag.add_argument(
        "--text-mode",
        choices=[m.value for m in TextMode],
        default=TextMode.TRANSLATE_RETYPESET.value,
    )
    p_ag.add_argument("--max-turns", type=int, default=18)
    p_ag.add_argument("--output", default="")
    p_ag.add_argument("--preset", default="")
    p_ag.add_argument("--resolution", type=int, default=0)
    p_ag.add_argument("--steps", type=int, default=0)
    p_ag.add_argument("--cfg", type=float, default=None)
    p_ag.add_argument("--no-scene-anchor", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return asyncio.run(_cmd_doctor())
    if args.command == "understand":
        return asyncio.run(_cmd_understand(args))
    if args.command == "translate":
        return asyncio.run(_cmd_translate(args))
    if args.command == "retypeset":
        return _cmd_retypeset(args)
    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    if args.command == "agent":
        return asyncio.run(_cmd_agent(args))
    if args.command == "serve":
        app = create_app()
        url = f"http://{args.host}:{args.port}"
        if not args.no_browser:
            webbrowser.open(url)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
