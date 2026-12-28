"""Unit and API tests for MangaRestyle Studio."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from manga_restyle.config import AppConfig
from manga_restyle.llm_client import PagePlan, SeriesBible, encode_image_for_vlm, parse_llm_json
from manga_restyle.pipeline import (
    export_project_cbz,
    natural_sort_key,
    open_or_create_project,
    parse_page_range,
)
from manga_restyle.server import create_app
from manga_restyle.workflows import (
    ResolvedModels,
    auto_select_models,
    build_custom_workflow,
    build_qwen21_workflow,
)


def _make_sample_image(path: Path, size=(64, 96), mode="RGB", color=(120, 140, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new(mode, size, color)
    im.save(path)


def test_natural_sort_and_range_parser() -> None:
    names = ["010.jpg", "002.jpg", "000.png", "C134.jpg", "001.jpg"]
    assert sorted(names, key=natural_sort_key) == [
        "000.png",
        "001.jpg",
        "002.jpg",
        "010.jpg",
        "C134.jpg",
    ]
    assert parse_page_range("1-3, 5", 10) == [0, 1, 2, 4]
    assert parse_page_range("4-2", 10) == [1, 2, 3]
    assert parse_page_range("all", 4) == [0, 1, 2, 3]
    assert parse_page_range("none", 4) == []
    with pytest.raises(ValueError):
        parse_page_range("abc", 4)


def test_parse_llm_json_variants() -> None:
    assert parse_llm_json('{"a": 1}') == {"a": 1}
    assert parse_llm_json('<think>hmm {not json}</think>\n```json\n{"edit_prompt": "hi"}\n```') == {
        "edit_prompt": "hi"
    }
    assert parse_llm_json('Here is the result:\n{"page_type": "cover", "edit_prompt": "ok"}\nThanks!') == {
        "page_type": "cover",
        "edit_prompt": "ok",
    }
    with pytest.raises(ValueError):
        parse_llm_json("")
    with pytest.raises(ValueError):
        parse_llm_json("No JSON here at all.")
    with pytest.raises(ValueError):
        parse_llm_json("{bad: json}")


def test_encode_image_for_vlm_handles_rgba_and_grayscale(tmp_path: Path) -> None:
    rgba_path = tmp_path / "cover.png"
    gray_path = tmp_path / "page.jpg"
    _make_sample_image(rgba_path, size=(1200, 1600), mode="RGBA", color=(10, 20, 30, 128))
    _make_sample_image(gray_path, size=(400, 600), mode="L", color=200)
    assert encode_image_for_vlm(rgba_path, max_side=512).startswith("data:image/jpeg;base64,")
    assert encode_image_for_vlm(gray_path, max_side=512).startswith("data:image/jpeg;base64,")


def test_auto_select_models_and_fail_fast() -> None:
    obj_info = {
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [["other.safetensors", "qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors"]]
                }
            }
        },
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [["qwen3vl_8b_int8_convrot_heretic.safetensors"]]
                }
            }
        },
        "VAELoader": {
            "input": {
                "required": {
                    "vae_name": [["qwen_image_2.1_vae_bf16.safetensors"]]
                }
            }
        },
        "LoraLoaderModelOnly": {
            "input": {
                "required": {
                    "lora_name": [[r"Qwen\qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors"]]
                }
            }
        },
    }
    cfg = AppConfig()
    resolved = auto_select_models(obj_info, cfg)
    assert resolved.unet_name == "qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors"
    assert resolved.clip_name == "qwen3vl_8b_int8_convrot_heretic.safetensors"
    assert resolved.vae_name == "qwen_image_2.1_vae_bf16.safetensors"
    assert resolved.lora_name == r"Qwen\qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors"

    bad_cfg = AppConfig(unet_name="does_not_exist.safetensors")
    with pytest.raises(ValueError, match="not installed"):
        auto_select_models(obj_info, bad_cfg)


def test_build_qwen21_workflow_uses_autogrow_dotted_keys() -> None:
    models = ResolvedModels(
        unet_name="u.safetensors",
        clip_name="c.safetensors",
        vae_name="v.safetensors",
        lora_name="l.safetensors",
    )
    wf = build_qwen21_workflow(
        models=models,
        prompt="Convert to cinema photo",
        negative_prompt="anime",
        page_image_name="p1.png",
        ref_image_name="ref.png",
        seed=123,
        steps=4,
        cfg=1.0,
        resolution=1024,
        use_lightning=True,
    )
    assert wf["4"]["inputs"]["type"] == "qwen_image"
    assert wf["8"]["class_type"] == "TextEncodeQwenImage21"
    assert wf["8"]["inputs"]["images.image_1"] == ["6", 0]
    assert wf["8"]["inputs"]["images.image_2"] == ["7", 0]
    assert wf["9"]["inputs"]["latent_image"] == ["8", 2]
    assert wf["9"]["inputs"]["model"] == ["3", 0]
    assert wf["3"]["class_type"] == "QwenImage21Cache"

    wf_hq = build_qwen21_workflow(
        models=models,
        prompt="HQ",
        negative_prompt="",
        page_image_name="p1.png",
        use_lightning=False,
        steps=20,
        cfg=4.0,
    )
    assert "2" not in wf_hq
    assert wf_hq["3"]["inputs"]["model"] == ["1", 0]
    assert "images.image_2" not in wf_hq["8"]["inputs"]


def test_build_custom_workflow_substitution(tmp_path: Path) -> None:
    tpl = {
        "1": {"class_type": "Prompt", "inputs": {"text": "{{PROMPT}}", "seed": "{{SEED}}"}}
    }
    tpl_file = tmp_path / "wf.json"
    tpl_file.write_text(json.dumps(tpl), encoding="utf-8")
    out = build_custom_workflow(tpl_file, {"{{PROMPT}}": "hello", "{{SEED}}": 99})
    assert out["1"]["inputs"]["text"] == "hello"
    assert out["1"]["inputs"]["seed"] == 99


def test_manifest_persistence_and_cbz_export(tmp_path: Path) -> None:
    manga = tmp_path / "sample_manga"
    out_root = tmp_path / "outputs"
    _make_sample_image(manga / "001.jpg")
    _make_sample_image(manga / "002.jpg")

    m = open_or_create_project(manga, out_root)
    assert len(m.pages) == 2
    out_png = Path(m.output_dir) / "pages" / "0000_001.png"
    _make_sample_image(out_png)
    m.pages[0].edit_prompt = "Convert to film photo"
    m.pages[0].output_path = str(out_png)
    m.pages[0].status = "done"
    m.save()

    reloaded = open_or_create_project(manga, out_root)
    assert reloaded.pages[0].status == "done"
    assert reloaded.pages[0].edit_prompt == "Convert to film photo"

    cbz = export_project_cbz(reloaded)
    assert cbz.exists()
    with zipfile.ZipFile(cbz, "r") as zf:
        assert len(zf.namelist()) == 1


def test_api_endpoints_and_bounds(tmp_path: Path) -> None:
    manga = tmp_path / "book"
    out_root = tmp_path / "out"
    _make_sample_image(manga / "000.png", mode="RGBA", color=(20, 30, 40, 255))
    _make_sample_image(manga / "001.jpg", mode="L", color=180)

    cfg = AppConfig(output_root=str(out_root))
    app = create_app(initial_config=cfg)
    client = TestClient(app)

    assert client.get("/api/styles").status_code == 200
    assert client.get("/api/config").status_code == 200

    res = client.post("/api/projects/open", json={"path": str(manga)})
    assert res.status_code == 200
    proj = res.json()["project"]
    assert len(proj["pages"]) == 2

    assert client.get("/api/images/source/0?thumb=1").status_code == 200
    assert client.get("/api/images/source/99").status_code == 404
    assert client.get("/api/images/source/-1").status_code == 404

    upd = client.put(
        "/api/project/pages/0/prompt",
        json={"edit_prompt": "Live action still", "seed": 777},
    )
    assert upd.status_code == 200
    assert upd.json()["page"]["status"] == "analyzed"
    assert upd.json()["page"]["seed"] == 777

    with patch("manga_restyle.llm_client.LocalVLMClient.build_series_bible", new_callable=AsyncMock) as mock_bible, \
         patch("manga_restyle.llm_client.LocalVLMClient.plan_page_edit", new_callable=AsyncMock) as mock_plan:
        mock_bible.return_value = SeriesBible(era_and_setting="Modern Tokyo", characters=["Lead: black hair"])
        mock_plan.return_value = PagePlan(
            page_type="cover",
            scene_summary="Test cover",
            edit_prompt="Convert this manga page into a cinema photo.",
            negative_prompt="anime",
        )
        r = client.post("/api/jobs/analyze", json={"page_indices": [1], "auto_bible": True})
        assert r.status_code == 200
