"""Unified immutable RenderSpec and workflow builder shared by render, repair, and candidates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .artifacts import canonical_json_hash, sha256_file
from .config import AppConfig
from .workflows import (
    ResolvedModels,
    build_custom_workflow,
    build_flux3_klein_workflow,
    build_noctq_workflow,
)


class RenderReference(BaseModel):
    role: str  # "style" | "scene" | "char"
    key: str = ""
    path: str
    sha256: str


class RenderSpec(BaseModel):
    """Immutable rendering specification: pure seed rerolls change ONLY ``seed``."""

    source_hash: str
    region_id: str  # "full_page" or "p01", "g01", ...
    layout_hash: str
    plan_hash: str
    prompt: str
    negative_prompt: str
    references: list[RenderReference] = Field(default_factory=list)
    resolved_models: dict[str, str] = Field(default_factory=dict)
    workflow_preset: str
    workflow_hash: str
    resolution: int
    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    seed: int
    lora_strength: float = 1.0
    cache_device: str = "auto"
    cache_dtype: str = "default"
    use_cache_node: bool = False
    custom_workflow_path: str = ""
    filename_prefix: str = ""
    input_hash: str = ""

    def with_seed(self, new_seed: int, *, filename_prefix: str | None = None) -> "RenderSpec":
        """Create a seed-only variant keeping EVERY other conditioning input identical."""
        updated = self.model_copy(
            update={
                "seed": int(new_seed),
                "filename_prefix": filename_prefix if filename_prefix is not None else self.filename_prefix,
            }
        )
        updated.input_hash = compute_render_input_hash(updated)
        return updated


def compute_render_input_hash(spec: RenderSpec) -> str:
    payload = {
        "source_hash": spec.source_hash,
        "region_id": spec.region_id,
        "layout_hash": spec.layout_hash,
        "plan_hash": spec.plan_hash,
        "prompt": spec.prompt,
        "negative_prompt": spec.negative_prompt,
        "references": [
            {"role": r.role, "key": r.key, "sha256": r.sha256}
            for r in spec.references
        ],
        "resolved_models": spec.resolved_models,
        "workflow_preset": spec.workflow_preset,
        "workflow_hash": spec.workflow_hash,
        "resolution": int(spec.resolution),
        "steps": int(spec.steps),
        "cfg": round(float(spec.cfg), 4),
        "sampler_name": spec.sampler_name,
        "scheduler": spec.scheduler,
        "seed": int(spec.seed),
    }
    return canonical_json_hash(payload, length=24)


def compile_render_spec(
    *,
    source_hash: str,
    region_id: str,
    layout_hash: str,
    plan_hash: str,
    prompt: str,
    negative_prompt: str,
    config: AppConfig,
    models: ResolvedModels | None,
    resolution: int,
    seed: int,
    references: list[RenderReference] | None = None,
    use_cache_node: bool = False,
    filename_prefix: str = "",
) -> RenderSpec:
    """Compile a single immutable RenderSpec using actual resolved model weights and anchor SHAs."""
    preset = config.workflow_preset
    eff_steps = (16 if config.steps == 20 else config.steps) if preset == "flux3_klein" else config.steps
    eff_cfg = (
        1.0
        if (preset == "flux3_klein" and config.cfg in (2.0, 2.8, 4.0))
        else float(config.cfg)
    )
    resolved_dict = models.model_dump() if models is not None else {}
    custom_path = str(config.custom_workflow_path or "") if preset == "custom" else ""
    wf_sig_payload: dict[str, Any] = {
        "preset": preset,
        "models": resolved_dict,
        "lora_strength": round(float(config.lora_strength), 4),
        "cache_device": config.cache_device,
        "cache_dtype": config.cache_dtype,
        "use_cache_node": bool(use_cache_node),
    }
    if custom_path and Path(custom_path).exists():
        wf_sig_payload["custom_workflow_sha256"] = sha256_file(Path(custom_path))
    elif custom_path:
        wf_sig_payload["custom_workflow_path"] = custom_path

    spec = RenderSpec(
        source_hash=source_hash,
        region_id=region_id,
        layout_hash=layout_hash,
        plan_hash=plan_hash,
        prompt=prompt,
        negative_prompt=negative_prompt,
        references=list(references or []),
        resolved_models=resolved_dict,
        workflow_preset=preset,
        workflow_hash=canonical_json_hash(wf_sig_payload, length=16),
        resolution=int(resolution),
        steps=int(eff_steps),
        cfg=eff_cfg,
        sampler_name=config.sampler_name,
        scheduler=config.scheduler,
        seed=int(seed),
        lora_strength=float(config.lora_strength),
        cache_device=config.cache_device,
        cache_dtype=config.cache_dtype,
        use_cache_node=bool(use_cache_node),
        custom_workflow_path=custom_path,
        filename_prefix=filename_prefix,
    )
    spec.input_hash = compute_render_input_hash(spec)
    return spec


def build_workflow_from_spec(
    spec: RenderSpec,
    *,
    page_image_name: str,
    ref_image_name: str | None = None,
    extra_ref_image_names: list[str] | None = None,
) -> dict[str, Any]:
    """Single authoritative ComfyUI workflow builder for main render, repair, and candidate rolls."""
    if spec.workflow_preset == "custom":
        if not spec.custom_workflow_path:
            raise ValueError("workflow_preset='custom' requires custom_workflow_path.")
        return build_custom_workflow(
            spec.custom_workflow_path,
            {
                "{{PROMPT}}": spec.prompt,
                "{{NEGATIVE_PROMPT}}": spec.negative_prompt,
                "{{IMAGE_1}}": page_image_name,
                "{{IMAGE_2}}": ref_image_name or "",
                "{{SEED}}": spec.seed,
                "{{STEPS}}": spec.steps,
                "{{CFG}}": spec.cfg,
                "{{RESOLUTION}}": spec.resolution,
            },
        )
    models = ResolvedModels.model_validate(spec.resolved_models)
    if spec.workflow_preset == "flux3_klein":
        return build_flux3_klein_workflow(
            models=models,
            prompt=spec.prompt,
            negative_prompt=spec.negative_prompt,
            page_image_name=page_image_name,
            ref_image_name=ref_image_name,
            extra_ref_image_names=extra_ref_image_names,
            seed=spec.seed,
            steps=spec.steps,
            cfg=spec.cfg,
            sampler_name=spec.sampler_name,
            scheduler=spec.scheduler,
            resolution=spec.resolution,
            lora_strength=spec.lora_strength,
            filename_prefix=spec.filename_prefix,
        )
    return build_noctq_workflow(
        models=models,
        prompt=spec.prompt,
        negative_prompt=spec.negative_prompt,
        page_image_name=page_image_name,
        ref_image_name=ref_image_name,
        extra_ref_image_names=extra_ref_image_names,
        seed=spec.seed,
        steps=spec.steps,
        cfg=spec.cfg,
        sampler_name=spec.sampler_name,
        scheduler=spec.scheduler,
        resolution=spec.resolution,
        lora_strength=spec.lora_strength,
        cache_device=spec.cache_device,
        cache_dtype=spec.cache_dtype,
        use_cache_node=spec.use_cache_node,
        filename_prefix=spec.filename_prefix,
    )
