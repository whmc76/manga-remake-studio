"""Application configuration with JSON persistence, legacy fallback, and env overrides."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

def default_project_root() -> Path:
    """Resolve the active Manga Remake Studio project folder (keeps runtime data off C: drive)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


def default_output_root() -> Path:
    return default_project_root() / "outputs"


CONFIG_DIR = default_project_root() / ".manga-remake"
CONFIG_FILE = CONFIG_DIR / "config.json"
LEGACY_HOME_CONFIG_FILE = Path.home() / ".manga-remake" / "config.json"
LEGACY_CONFIG_DIR = Path.home() / ".manga-restyle"
LEGACY_CONFIG_FILE = LEGACY_CONFIG_DIR / "config.json"

DEFAULT_LLM_PROBE_URLS = (
    "http://127.0.0.1:30500/v1",
    "http://127.0.0.1:8088/v1",
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.1:1234/v1",
)

DEFAULT_COMFY_PROBE_URLS = (
    "http://127.0.0.1:8510",
    "http://127.0.0.1:8188",
)

WorkflowPreset = Literal[
    "noctq_v4_hq",
    "flux3_klein",
    "custom",
]

_LEGACY_WORKFLOW_PRESETS = {
    "qwen_image_21_hq",
    "qwen_image_21_lightning",
    "qwen_image_edit_plus",
}
SeedMode = Literal["fixed", "random"]
RoutingMode = Literal["auto", "local_only", "cloud_only"]
CloudImageBackend = Literal["none", "openai_image", "gemini_image"]
ViewMode = Literal["side", "split", "original", "restyled"]
OutputLayer = Literal["final", "clean"]
TextModeName = Literal["translate_retypeset", "preserve_original_bubbles", "clean_textless"]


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

    understand_chunk_size: int = Field(default=2, ge=1, le=8)
    understand_max_side: int = Field(default=1024, ge=384, le=1536)
    understand_compact_chunk_size: int = Field(default=6, ge=1, le=12)
    understand_compact_max_side: int = Field(default=768, ge=384, le=1280)
    understand_reduce_window: int = Field(default=12, ge=4, le=24)
    understand_reduce_overlap: int = Field(default=2, ge=0, le=4)
    context_window: int = Field(default=3, ge=1, le=6)

    font_path: str = Field(
        default="",
        description="Optional custom TrueType/OpenType font path for typesetting (empty = auto-detect).",
    )

    routing_mode: RoutingMode = Field(
        default="auto",
        description="auto = all-ages use cloud if configured, adult/mature always use local uncensored stack.",
    )
    cloud_llm_base_url: str = Field(default="", description="Optional official cloud OpenAI-compatible VLM URL.")
    cloud_llm_api_key: str = Field(default="", description="Optional cloud VLM API key (masked, never logged).")
    cloud_llm_model: str = Field(default="", description="Optional cloud VLM model ID.")
    cloud_image_backend: CloudImageBackend = Field(default="none", description="Optional official cloud image backend.")
    cloud_image_api_key: str = Field(default="", description="Optional cloud image API key (masked, never logged).")
    cloud_image_model: str = Field(default="", description="Optional cloud image model ID.")

    comfy_url: str = Field(
        default="",
        description="ComfyUI server URL (empty = auto-probe 8510 and 8188).",
    )
    comfy_timeout_seconds: int = Field(default=600, ge=30, le=3600)

    workflow_preset: WorkflowPreset = "noctq_v4_hq"
    custom_workflow_path: str = ""

    @field_validator("workflow_preset", mode="before")
    @classmethod
    def _migrate_legacy_preset(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() in _LEGACY_WORKFLOW_PRESETS:
            return "noctq_v4_hq"
        return value

    unet_name: str = ""
    clip_name: str = ""
    vae_name: str = ""
    lora_name: str = ""
    lora_strength: float = Field(default=1.0, ge=0.0, le=2.0)

    resolution: int = Field(default=1024, ge=256, le=2048)
    full_page_resolution: int = Field(
        default=1536,
        ge=512,
        le=2560,
        description="Higher resolution for unsplit multi-panel full-page story renders (prevents limb mutilation).",
    )
    steps: int = Field(default=20, ge=1, le=80)
    cfg: float = Field(default=2.0, ge=0.0, le=20.0)
    panel_by_panel: bool = Field(
        default=True,
        description="Split multi-panel manga pages and render each panel at full resolution before recompositing.",
    )
    sampler_name: str = "euler"
    scheduler: str = "simple"
    cache_device: Literal["auto", "gpu", "cpu", "off"] = "auto"
    cache_dtype: Literal["default", "int8", "int4"] = "default"
    seed_mode: SeedMode = "fixed"
    base_seed: int = Field(default=42, ge=0)

    output_root: str = Field(
        default_factory=lambda: str(default_output_root()),
        description="Directory where remade project outputs and manifests are saved.",
    )
    last_project_path: str = Field(
        default="",
        description="Last opened manga source path for auto-restore on startup.",
    )

    default_view_mode: ViewMode = "side"
    default_output_layer: OutputLayer = "final"
    default_split_pos: int = Field(default=50, ge=0, le=100)
    default_style_preset: str = "cinematic_live_action"
    default_custom_style: str = ""
    default_casting_note: str = ""
    default_target_language: str = "zh-CN"
    default_text_mode: TextModeName = "translate_retypeset"
    default_use_scene_anchor_ref: bool = True
    default_agent_goal: str = ""
    ui_open_panels: list[str] = Field(default_factory=list)

    def public_dict(self) -> dict:
        """Return config dict with secret API keys masked."""
        data = self.model_dump()
        data["llm_api_key_set"] = bool(self.llm_api_key and self.llm_api_key != "local")
        data["llm_api_key"] = (
            "local" if self.llm_api_key == "local" else ("***" if self.llm_api_key else "")
        )
        data["cloud_llm_api_key_set"] = bool(self.cloud_llm_api_key)
        data["cloud_llm_api_key"] = "***" if self.cloud_llm_api_key else ""
        data["cloud_image_api_key_set"] = bool(self.cloud_image_api_key)
        data["cloud_image_api_key"] = "***" if self.cloud_image_api_key else ""
        return data


def _apply_env_overrides(data: dict) -> dict:
    env_map = {
        "LLM_BASE_URL": ("llm_base_url", str),
        "LLM_API_KEY": ("llm_api_key", str),
        "LLM_MODEL": ("llm_model", str),
        "COMFY_URL": ("comfy_url", str),
        "WORKFLOW_PRESET": ("workflow_preset", str),
        "OUTPUT_ROOT": ("output_root", str),
        "RESOLUTION": ("resolution", int),
        "STEPS": ("steps", int),
        "CFG": ("cfg", float),
        "FONT_PATH": ("font_path", str),
    }
    for suffix, (field, caster) in env_map.items():
        val = os.environ.get(f"MANGA_REMAKE_{suffix}")
        if val is None or val == "":
            val = os.environ.get(f"MANGA_RESTYLE_{suffix}")
        if val is not None and val != "":
            data[field] = caster(val)
    return data


def load_config(config_path: Path | None = None, *, apply_env: bool | None = None) -> AppConfig:
    path = config_path or CONFIG_FILE
    data: dict = {}
    used_legacy = False
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    elif config_path is None and LEGACY_HOME_CONFIG_FILE.exists():
        data = json.loads(LEGACY_HOME_CONFIG_FILE.read_text(encoding="utf-8"))
        used_legacy = True
    elif config_path is None and LEGACY_CONFIG_FILE.exists():
        data = json.loads(LEGACY_CONFIG_FILE.read_text(encoding="utf-8"))
        used_legacy = True
    if used_legacy:
        out_val = str(data.get("output_root", "") or "")
        home_old = (
            str(Path.home() / "MangaRemakeOutputs").lower(),
            str(Path.home() / "MangaRestyleOutputs").lower(),
        )
        if not out_val or out_val.rstrip("\\/").lower() in home_old:
            data["output_root"] = str(default_output_root())
    should_apply_env = (config_path is None) if apply_env is None else bool(apply_env)
    if should_apply_env:
        data = _apply_env_overrides(data)
    return AppConfig.model_validate(data)


def save_config(cfg: AppConfig, config_path: Path | None = None) -> Path:
    path = config_path or CONFIG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path
