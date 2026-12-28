"""CLI entry point: manga-restyle serve | run | doctor."""

from __future__ import annotations

import argparse
import asyncio
import sys
import webbrowser
from typing import Sequence

import uvicorn

from .comfy_client import ComfyUIClient
from .config import load_config
from .llm_client import LocalVLMClient
from .pipeline import MangaPipeline, export_project_cbz, open_or_create_project, parse_page_range
from .server import create_app
from .styles import BubblePolicy
from .workflows import auto_select_models


async def _cmd_doctor() -> int:
    cfg = load_config()
    vlm = LocalVLMClient(base_url=cfg.llm_base_url, api_key=cfg.llm_api_key, model=cfg.llm_model)
    comfy = ComfyUIClient(base_url=cfg.comfy_url)

    vlm_info = await vlm.probe()
    comfy_info = await comfy.probe()

    print("=== MangaRestyle Studio Doctor ===")
    if vlm_info["ok"]:
        print(f"[OK]   Local VLM: {vlm_info['base_url']} | active={vlm_info['active_model']} | models={vlm_info['models']}")
    else:
        print(f"[FAIL] Local VLM: {vlm_info['error']}")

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
    manifest.bubble_policy = BubblePolicy(args.bubble_policy)
    manifest.save()

    indices = parse_page_range(args.pages, len(manifest.pages))
    if not indices:
        print("No pages matched the requested range.", file=sys.stderr)
        return 1

    def _log(evt: dict) -> None:
        etype = evt.get("type")
        if etype in ("stage", "page_update", "page_skipped", "bible_ready"):
            msg = evt.get("message", "")
            if msg:
                print(f"[{etype}] {msg}", flush=True)
        elif etype == "comfy_progress" and evt.get("event") == "step":
            v, mx = evt.get("value", 0), evt.get("max", 0)
            if mx:
                print(f"  step {v}/{mx}", flush=True)

    pipe = MangaPipeline(cfg, manifest, emit=_log)
    await pipe.auto_convert(
        indices,
        auto_bible=not args.no_bible,
        force=args.force,
    )

    if args.export_cbz:
        cbz = export_project_cbz(manifest)
        print(f"[export] {cbz}")

    print(f"[done] Manifest: {manifest.manifest_path}")
    errors = [p for p in manifest.pages if p.index in indices and p.status == "error"]
    return 1 if errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="manga-restyle", description="MangaRestyle Studio CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch the Web GUI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7868)
    p_serve.add_argument("--no-browser", action="store_true")

    sub.add_parser("doctor", help="Verify local VLM and ComfyUI Qwen-Image-2.1 readiness")

    p_run = sub.add_parser("run", help="Batch-restyle a manga folder or CBZ")
    p_run.add_argument("input_dir", help="Path to manga folder or .cbz/.zip archive")
    p_run.add_argument("--style", default="cinematic_live_action")
    p_run.add_argument("--custom-style", default="")
    p_run.add_argument(
        "--bubble-policy",
        choices=[p.value for p in BubblePolicy],
        default=BubblePolicy.PRESERVE_BUBBLES.value,
    )
    p_run.add_argument("--pages", default="1-3", help="1-based range e.g. '1-3,5' or 'all'")
    p_run.add_argument("--output", default="", help="Override output root directory")
    p_run.add_argument("--preset", default="", help="Workflow preset override")
    p_run.add_argument("--resolution", type=int, default=0)
    p_run.add_argument("--steps", type=int, default=0)
    p_run.add_argument("--cfg", type=float, default=None)
    p_run.add_argument("--no-bible", action="store_true")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--export-cbz", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return asyncio.run(_cmd_doctor())
    if args.command == "run":
        return asyncio.run(_cmd_run(args))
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
