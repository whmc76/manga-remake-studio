"""Application configuration with JSON persistence and env overrides."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CONFIG_DIR = Path.home() / ".manga-restyle"
CONFIG_FILE = CONFIG_DIR / "config.json"

DEFAULT_LLM_PROBE_URLS = (
    "http://127.0.0.1:30500/v1",
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.1:1234/v1",
)

DEFAULT_COMFY_PROBE_URLS = (
    "http://127.0.0.1:8510",
    "http://127.0.0.1:8188",
)

WorkflowPreset = Literal[
    "qwen_image_21_lightning",
    "qwen_image_21_hq",
    "qwen_image_edit_plus",
    "custom",
]
SeedMode = Literal["fixed", "random"]


def normalize_llm_base_url(url: str) -> str:
    """Normalize an OpenAI-compatible base URL so it ends with /v1."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")]
    if cleaned.endswith("/models"):
        cleaned = cleaned[: -len("/models")]
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


class AppConfig(BaseModel):
    """Single authoritative application configuration."""

    llm_base_url: str = Field(
        default="",
        description="OpenAI-compatible VLM base URL (empty = auto-probe local endpoints).",
    )
    llm_api_key: str = Field(default="local", description="API key (never logged).")
    llm_model: str = Field(default="", description="Empty = auto-pick first available model.")
    llm_max_image_side: int = Field(default=1024, ge=256, le=2048)
    llm_temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=240, ge=15, le=1800)

    comfy_url: str = Field(
        default="",
        description="ComfyUI server URL (empty = auto-probe 8510 and 8188).",
    )
    comfy_timeout_seconds: int = Field(default=600, ge=30, le=3600)

    workflow_preset: WorkflowPreset = "qwen_image_21_lightning"
    custom_workflow_path: str = ""

    unet_name: str = ""
    clip_name: str = ""
    vae_name: str = ""
    lora_name: str = ""
    lora_strength: float = Field(default=1.0, ge=0.0, le=2.0)

    resolution: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=4, ge=1, le=80)
    cfg: float = Field(default=1.0, ge=0.0, le=20.0)
    sampler_name: str = "euler"
    scheduler: str = "simple"
    cache_device: Literal["auto", "gpu", "cpu", "off"] = "auto"
    cache_dtype: Literal["default", "int8", "int4"] = "default"
    seed_mode: SeedMode = "fixed"
    base_seed: int = Field(default=42, ge=0)

    output_root: str = Field(
        default_factory=lambda: str(Path.home() / "MangaRestyleOutputs"),
        description="Directory where converted project outputs and manifests are saved.",
    )

    def public_dict(self) -> dict:
        """Return config dict with secret API key masked."""
        data = self.model_dump()
        data["llm_api_key_set"] = bool(self.llm_api_key and self.llm_api_key != "local")
        data["llm_api_key"] = "local" if self.llm_api_key == "local" else ("***" if self.llm_api_key else "")
        return data


def _apply_env_overrides(data: dict) -> dict:
    env_map = {
        "MANGA_RESTYLE_LLM_BASE_URL": ("llm_base_url", str),
        "MANGA_RESTYLE_LLM_API_KEY": ("llm_api_key", str),
        "MANGA_RESTYLE_LLM_MODEL": ("llm_model", str),
        "MANGA_RESTYLE_COMFY_URL": ("comfy_url", str),
        "MANGA_RESTYLE_WORKFLOW_PRESET": ("workflow_preset", str),
        "MANGA_RESTYLE_OUTPUT_ROOT": ("output_root", str),
        "MANGA_RESTYLE_RESOLUTION": ("resolution", int),
        "MANGA_RESTYLE_STEPS": ("steps", int),
        "MANGA_RESTYLE_CFG": ("cfg", float),
    }
    for env_key, (field, caster) in env_map.items():
        val = os.environ.get(env_key)
        if val is not None and val != "":
            data[field] = caster(val)
    return data


def load_config(config_path: Path | None = None) -> AppConfig:
    path = config_path or CONFIG_FILE
    data: dict = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    data = _apply_env_overrides(data)
    return AppConfig.model_validate(data)


def save_config(cfg: AppConfig, config_path: Path | None = None) -> Path:
    path = config_path or CONFIG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path
