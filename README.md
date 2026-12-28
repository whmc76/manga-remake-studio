# MangaRestyle Studio

一个完全本地运行的开源漫画风格重绘工作台：使用 **本地多模态 LLM（Qwen4 / Qwen3.8 或任意 OpenAI 兼容 VLM）** 自动理解漫画分镜、角色与对白，并驱动 **ComfyUI 开源图片编辑模型（原生支持 Qwen-Image-2.1，兼容 Qwen-Image-Edit 2509/2511 与自定义 API 工作流）**，将黑白或彩色漫画自动重绘为电影级真人写实、日系胶片写真、全彩动画、厚涂油画、赛博朋克等任意指定风格。

An open-source, fully local studio that pairs a **local multimodal LLM** (Qwen4, Qwen3.8, or any OpenAI-compatible VLM) with **ComfyUI open-source image-editing models** (natively targeting **Qwen-Image-2.1**, with pluggable Qwen-Image-Edit 2509/2511 and custom API workflows) to restyle manga pages into cinematic live-action photography or any target aesthetic through a clean Web GUI and CLI.

## 核心特性 / Features

- **VLM 驱动跨页一致性 / VLM-Driven Series Bible**: 自动抽取封面与代表页生成角色外观设定集（发色、瞳色、服装、色调与时代背景），确保黑白漫画转真人/彩漫时前后页角色一致。
- **原生 ComfyUI Qwen-Image-2.1 工作流 / Native Qwen-Image-2.1 Graph**: 内置基于 `TextEncodeQwenImage21` 与 `QwenImage21Cache` 的 API 图构建器，支持 4 步 Lightning LoRA 快速模式和 20 步 HQ 模式，并从 `/object_info` 自动校验与匹配本机权重文件名。
- **对白框策略可控 / Bubble & Text Policy**: 支持「保留分镜框与对白文字」或「去除对白框并无缝重绘无字电影感画面」。
- **单卡友好串行调度 / Single-GPU Sequential Execution**: 先串行完成 VLM 分镜规划，再串行提交 ComfyUI 渲染，避免显存争抢；兼容本机 FIFO GPU 租约协调服务。
- **断点续跑与机器可读清单 / Resumable Contract-First Manifest**: 每页分析与渲染结果实时原子写入 `project_manifest.json`，重新打开同一漫画目录自动恢复进度与成图。
- **零构建现代 Web GUI / Studio Web Workbench**: 原生三栏暗色工作台（缩略图轨、交互式前后对比卷帘、风格与设定检查器），支持键盘切页、批量选页、实时进度 SSE、上传文件或 CBZ、以及一键导出 CBZ。

## 架构 / Architecture

```text
Manga Folder / CBZ / Upload
          │
          ▼
  ┌───────────────┐      1. Analyze (Sequential)      ┌──────────────────────────┐
  │ MangaRestyle  │ ────────────────────────────────► │ Local VLM (OpenAI API)   │
  │  FastAPI +    │ ◄──────────────────────────────── │ Qwen4 / Qwen3.8 / Ollama │
  │  Manifest     │     Series Bible + Edit Prompts   └──────────────────────────┘
  └───────┬───────┘
          │              2. Render (Sequential)       ┌──────────────────────────┐
          └─────────────────────────────────────────► │ ComfyUI (/prompt + /ws)  │
                                                      │ Qwen-Image-2.1 / Custom  │
                                                      └──────────────────────────┘
```

## 快速安装 / Installation

```bash
git clone <your-repo-url> manga-restyle
cd manga-restyle

# 推荐使用 uv / Recommended with uv
uv venv
uv pip install -e ".[dev]"

# 或使用标准 venv / Or standard Python venv
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -e ".[dev]"
```

## 本地模型准备 / Local Model Setup

### 1. 本地多模态 LLM（Qwen4 / Qwen3.8 / Ollama）

任意兼容 OpenAI `/v1/chat/completions`（支持 `image_url`）的本地服务均可接入：

- **本机公共推理服务 (`local-inference`)**: 默认自动探测 `http://127.0.0.1:30500/v1`（当前服务 `ggg/qwen3.8:27b`）。
- **直接用 `llama-server` 启动 Qwen4-35B-A3B 多模态**:
  ```powershell
  llama-server.exe `
    --model "E:\WorkSpace\models\LLM\unsloth\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" `
    --mmproj "E:\WorkSpace\models\LLM\unsloth\Qwen4-35B-A3B-GGUF\mmproj-F16.gguf" `
    --ctx-size 32768 --n-gpu-layers 999 --flash-attn on `
    --host 127.0.0.1 --port 8080
  ```
- **Ollama / LM Studio**: 启动后分别对应 `http://127.0.0.1:11434/v1` 或 `http://127.0.0.1:1234/v1`。

### 2. ComfyUI Qwen-Image-2.1 权重表

| 节点 / Loader | 目录 | 推荐文件 |
| --- | --- | --- |
| `UNETLoader` | `models/diffusion_models/` | `qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors` |
| `CLIPLoader` (`type="qwen_image"`) | `models/text_encoders/` | `qwen3vl_8b_int8_convrot_heretic.safetensors` |
| `VAELoader` | `models/vae/` | `qwen_image_2.1_vae_bf16.safetensors` |
| `LoraLoaderModelOnly` (可选 4 步加速) | `models/loras/` | `Qwen/qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors` |

需要 ComfyUI 支持 `TextEncodeQwenImage21` 与 `QwenImage21Cache` 节点（例如 ComfyUI v0.48+）。本机正式运行入口为 `http://127.0.0.1:8510`，默认自动探测 `8510` 与 `8188`。

## 使用方法 / Usage

### 环境自检 / Doctor

```bash
manga-restyle doctor
```

### 启动 Web GUI / Launch Web Studio

```bash
manga-restyle serve --host 127.0.0.1 --port 7868
```

打开浏览器访问 `http://127.0.0.1:7868`：
1. 输入本地漫画目录或 `.cbz` 路径点击「打开」，或直接上传图片/压缩包。
2. 在右侧选择目标风格（如「电影级真人写实」）、对白框处理策略，可选上传参考图（`<image2>`）。
3. 勾选页码范围（例如 `1-3`）并点击「一键转换选中页」。
4. 在中央舞台拖动卷帘对比原图与重绘结果，可微调任意页的提示词与种子后单独重绘，完成后点击「导出 CBZ」。

### 命令行批处理 / CLI Batch Run

```bash
manga-restyle run "C:\path\to\manga" \
  --style cinematic_live_action \
  --pages 1-3 \
  --bubble-policy preserve_bubbles
```

## 自定义 ComfyUI 工作流 / Custom API Workflow

在设置弹窗中选择 `custom` 并指定一份 ComfyUI 导出的 API 格式 JSON，支持的占位符：
- `{{PROMPT}}` — VLM 生成的编辑提示词
- `{{NEGATIVE_PROMPT}}` — 负向提示词
- `{{IMAGE_1}}` — 当前漫画页上传到 ComfyUI 后的文件名
- `{{IMAGE_2}}` — 可选参考图文件名
- `{{SEED}}` / `{{STEPS}}` / `{{CFG}}` / `{{RESOLUTION}}` — 采样参数

## License

MIT License. See [LICENSE](LICENSE).
