"""ComfyUI workflow builders with Contract-First model validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..config import AppConfig


class ResolvedModels(BaseModel):
    unet_name: str
    clip_name: str
    vae_name: str
    lora_name: str = ""


def _extract_combo_options(object_info: dict[str, Any], node_name: str, input_name: str) -> list[str]:
    node = object_info.get(node_name)
    if not isinstance(node, dict):
        return []
    req = node.get("input", {}).get("required", {})
    spec = req.get(input_name)
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return [str(x) for x in spec[0]]
    return []


def _pick_first_matching(options: list[str], preferred_patterns: tuple[str, ...]) -> str:
    lower_map = [(opt, opt.lower().replace("\\", "/")) for opt in options]
    for pattern in preferred_patterns:
        for orig, low in lower_map:
            if pattern in low:
                return orig
    return ""


def _validate_exact(chosen: str, options: list[str], label: str) -> str:
    if not options:
        return chosen
    if chosen in options:
        return chosen
    normalized = chosen.replace("\\", "/").lower()
    for opt in options:
        if opt.replace("\\", "/").lower() == normalized:
            return opt
    raise ValueError(
        f"{label} '{chosen}' is not installed in ComfyUI. "
        f"Available ({len(options)}): {', '.join(options[:8])}"
    )


def auto_select_models(object_info: dict[str, Any], config: AppConfig) -> ResolvedModels:
    """Resolve and validate ComfyUI model filenames against live /object_info."""
    unets = _extract_combo_options(object_info, "UNETLoader", "unet_name")
    clips = _extract_combo_options(object_info, "CLIPLoader", "clip_name")
    vaes = _extract_combo_options(object_info, "VAELoader", "vae_name")
    loras = _extract_combo_options(object_info, "LoraLoaderModelOnly", "lora_name")

    is_qwen21 = config.workflow_preset in ("qwen_image_21_lightning", "qwen_image_21_hq")
    is_flux3_klein = config.workflow_preset == "flux3_klein"

    if config.unet_name:
        unet = _validate_exact(config.unet_name, unets, "UNET")
    else:
        if is_flux3_klein:
            patterns = (
                "flux3-image-klein-int8-convrot",
                "flux3_image_klein_sd_int8_convrot",
                "flux3-image-klein",
                "flux-3-image-klein",
                "klein",
            )
        elif is_qwen21:
            patterns = ("noctq", "noct-q", "qwen-image-2.1", "qwen_image_2.1", "qwen2.1", "qwen_image_edit")
        else:
            patterns = ("qwen_image_edit_2511", "qwen_image_edit_2509", "qwen_image_edit", "qwen-image-2.1")
        unet = _pick_first_matching(unets, patterns)
        if not unet:
            label = "FLUX 3 Klein" if is_flux3_klein else "Qwen"
            raise ValueError(
                f"No compatible {label} diffusion model found in ComfyUI UNETLoader ({len(unets)} models scanned)."
            )

    if config.clip_name:
        clip = _validate_exact(config.clip_name, clips, "CLIP / text_encoder")
    else:
        if is_flux3_klein:
            patterns = (
                "qwen3vl_4b_int8_convrot",
                "qwen3vl_4b_fp8_scaled",
                "qwen3vl_4b",
                "qwen3_vl_4b",
            )
        elif is_qwen21:
            patterns = (
                "qwen3vl_8b_int8_convrot_heretic",
                "heretic",
                "abliterated",
                "uncensored",
                "qwen3vl_8b",
                "qwen3_vl_8b",
                "qwen_2.5_vl_7b",
                "qwen2.5_vl",
            )
        else:
            patterns = ("qwen_2.5_vl_7b", "heretic", "qwen3vl_8b", "qwen2.5_vl")
        clip = _pick_first_matching(clips, patterns)
        if not clip:
            raise ValueError(
                f"No compatible Qwen VL text encoder found in ComfyUI CLIPLoader ({len(clips)} encoders scanned)."
            )

    if config.vae_name:
        vae = _validate_exact(config.vae_name, vaes, "VAE")
    else:
        if is_flux3_klein:
            patterns = ("flux2-vae", "flux2_vae", "flux-2-vae")
        elif is_qwen21:
            patterns = ("qwen_image_2.1_vae", "qwen_image_vae")
        else:
            patterns = ("qwen_image_vae", "qwen_image_2.1_vae")
        vae = _pick_first_matching(vaes, patterns)
        if not vae:
            label = "FLUX 2" if is_flux3_klein else "Qwen Image"
            raise ValueError(
                f"No compatible {label} VAE found in ComfyUI VAELoader ({len(vaes)} VAEs scanned)."
            )

    lora = ""
    if config.workflow_preset == "qwen_image_21_lightning":
        if config.lora_name:
            lora = _validate_exact(config.lora_name, loras, "LoRA")
        else:
            lora = _pick_first_matching(
                loras,
                ("qwen_image_21_lightning", "qwen-image-2.1-lightning", "qwen_image_2.1_lightning"),
            )
    elif is_flux3_klein:
        if config.lora_name:
            lora = _validate_exact(config.lora_name, loras, "LoRA")
        else:
            lora = _pick_first_matching(
                loras,
                ("flux-3-image-klein-consistency", "flux3_klein_consistency", "klein-consistency"),
            )
    elif config.lora_name:
        lora = _validate_exact(config.lora_name, loras, "LoRA")

    return ResolvedModels(unet_name=unet, clip_name=clip, vae_name=vae, lora_name=lora)


def build_qwen21_workflow(
    *,
    models: ResolvedModels,
    prompt: str,
    negative_prompt: str,
    page_image_name: str,
    ref_image_name: str | None = None,
    extra_ref_image_names: list[str] | None = None,
    seed: int = 42,
    steps: int = 4,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    resolution: int = 1024,
    use_lightning: bool = True,
    lora_strength: float = 1.0,
    cache_device: str = "auto",
    cache_dtype: str = "default",
    use_cache_node: bool = True,
    filename_prefix: str = "manga_remake",
) -> dict[str, Any]:
    """Build the verified ComfyUI API graph for Qwen-Image-2.1 (TextEncodeQwenImage21)."""
    if resolution % 32 != 0:
        resolution = max(256, round(resolution / 32) * 32)

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": models.unet_name,
                "weight_dtype": "default",
            },
        },
        "4": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": models.clip_name,
                "type": "qwen_image",
                "device": "default",
            },
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": models.vae_name,
            },
        },
        "6": {
            "class_type": "LoadImage",
            "inputs": {
                "image": page_image_name,
            },
        },
    }

    model_ref: list[Any] = ["1", 0]
    if use_lightning and models.lora_name:
        graph["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": models.lora_name,
                "strength_model": float(lora_strength),
            },
        }
        model_ref = ["2", 0]

    if use_cache_node:
        graph["3"] = {
            "class_type": "QwenImage21Cache",
            "inputs": {
                "model": model_ref,
                "device": cache_device,
                "dtype": cache_dtype,
            },
        }
        model_ref = ["3", 0]

    encode_inputs: dict[str, Any] = {
        "clip": ["4", 0],
        "vae": ["5", 0],
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "resolution": int(resolution),
        "images.image_1": ["6", 0],
    }

    next_slot = 2
    if ref_image_name:
        graph["7"] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": ref_image_name,
            },
        }
        encode_inputs[f"images.image_{next_slot}"] = ["7", 0]
        next_slot += 1

    extra_node_idx = 20
    for extra_name in (extra_ref_image_names or []):
        if not extra_name or next_slot > 16:
            continue
        node_id = str(extra_node_idx)
        extra_node_idx += 1
        graph[node_id] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": extra_name,
            },
        }
        encode_inputs[f"images.image_{next_slot}"] = [node_id, 0]
        next_slot += 1

    graph["8"] = {
        "class_type": "TextEncodeQwenImage21",
        "inputs": encode_inputs,
    }

    graph["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["8", 0],
            "negative": ["8", 1],
            "latent_image": ["8", 2],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
        },
    }

    graph["10"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["9", 0],
            "vae": ["5", 0],
        },
    }

    graph["11"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["10", 0],
            "filename_prefix": filename_prefix,
        },
    }
    return graph


def build_flux3_klein_workflow(
    *,
    models: ResolvedModels,
    prompt: str,
    negative_prompt: str = "",
    page_image_name: str,
    ref_image_name: str | None = None,
    extra_ref_image_names: list[str] | None = None,
    seed: int = 42,
    steps: int = 16,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    resolution: int = 1024,
    lora_strength: float = 1.0,
    filename_prefix: str = "manga_remake",
) -> dict[str, Any]:
    """Build the official ComfyUI v0.48+ API graph for FLUX 3 Image Klein multi-image edit."""
    shift = 2.77259  # log(16) matching official flux3_klein_int8_mi2i.json
    megapixels = round(max(0.25, (float(resolution) / 1024.0) ** 2), 2)

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": models.unet_name,
                "weight_dtype": "default",
            },
        },
        "4": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": models.clip_name,
                "type": "flux3",
                "device": "default",
            },
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": models.vae_name,
            },
        },
        "6": {
            "class_type": "LoadImage",
            "inputs": {
                "image": page_image_name,
            },
        },
    }

    model_ref: list[Any] = ["1", 0]
    if models.lora_name and lora_strength > 0:
        graph["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": models.lora_name,
                "strength_model": float(lora_strength),
            },
        }
        model_ref = ["2", 0]

    graph["3"] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {
            "model": model_ref,
            "max_shift": shift,
            "base_shift": shift,
            "width": int(resolution),
            "height": int(resolution),
        },
    }
    graph["7"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["4", 0],
            "text": prompt,
        },
    }
    graph["8"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["4", 0],
            "text": negative_prompt if cfg > 1.0 else "",
        },
    }

    ref_inputs: dict[str, Any] = {
        "positive": ["7", 0],
        "negative": ["8", 0],
        "vae": ["5", 0],
        "resolution": "resize",
        "resolution.megapixels": megapixels,
        "images.image0": ["6", 0],
    }

    slot = 1
    if ref_image_name:
        graph["12"] = {
            "class_type": "LoadImage",
            "inputs": {"image": ref_image_name},
        }
        ref_inputs[f"images.image{slot}"] = ["12", 0]
        slot += 1

    extra_node_idx = 20
    for extra_name in (extra_ref_image_names or []):
        if not extra_name or slot >= 10:
            continue
        node_id = str(extra_node_idx)
        extra_node_idx += 1
        graph[node_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": extra_name},
        }
        ref_inputs[f"images.image{slot}"] = [node_id, 0]
        slot += 1

    graph["9"] = {
        "class_type": "ReferenceMultiLatent",
        "inputs": ref_inputs,
    }
    graph["10"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["3", 0],
            "positive": ["9", 0],
            "negative": ["9", 1],
            "latent_image": ["9", 2],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
        },
    }
    graph["11"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["10", 0],
            "vae": ["5", 0],
        },
    }
    graph["13"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["11", 0],
            "filename_prefix": filename_prefix,
        },
    }
    return graph


def build_qwen_edit_plus_workflow(
    *,
    models: ResolvedModels,
    prompt: str,
    negative_prompt: str,
    page_image_name: str,
    ref_image_name: str | None = None,
    extra_ref_image_names: list[str] | None = None,
    seed: int = 42,
    steps: int = 20,
    cfg: float = 4.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    lora_strength: float = 1.0,
    filename_prefix: str = "manga_remake",
) -> dict[str, Any]:
    """Fallback builder for Qwen-Image-Edit 2509/2511 using TextEncodeQwenImageEditPlus."""
    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": models.unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": models.clip_name, "type": "qwen_image", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": models.vae_name},
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": {"image": page_image_name},
        },
        "5": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["4", 0], "vae": ["3", 0]},
        },
    }

    model_ref: list[Any] = ["1", 0]
    if models.lora_name:
        graph["12"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": models.lora_name,
                "strength_model": float(lora_strength),
            },
        }
        model_ref = ["12", 0]

    pos_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt,
        "image1": ["4", 0],
    }
    neg_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": negative_prompt,
        "image1": ["4", 0],
    }
    if ref_image_name:
        graph["6"] = {"class_type": "LoadImage", "inputs": {"image": ref_image_name}}
        pos_inputs["image2"] = ["6", 0]
        neg_inputs["image2"] = ["6", 0]

    graph["7"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos_inputs}
    graph["8"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg_inputs}
    graph["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["7", 0],
            "negative": ["8", 0],
            "latent_image": ["5", 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
        },
    }
    graph["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}}
    graph["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return graph


def _replace_placeholders(obj: Any, replacements: dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        return {k: _replace_placeholders(v, replacements) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_placeholders(v, replacements) for v in obj]
    if isinstance(obj, str):
        if obj in replacements:
            return replacements[obj]
        out = obj
        for key, val in replacements.items():
            if key in out:
                out = out.replace(key, str(val))
        return out
    return obj


def build_custom_workflow(template_path: str | Path, placeholders: dict[str, Any]) -> dict[str, Any]:
    """Load a user-supplied ComfyUI API workflow JSON and substitute placeholders safely."""
    path = Path(template_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom workflow JSON not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Custom workflow JSON must be a ComfyUI API prompt dict.")
    return _replace_placeholders(copy.deepcopy(raw), placeholders)
