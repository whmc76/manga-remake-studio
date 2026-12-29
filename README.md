# Manga Remake Studio

> **Author / 原作者**：CyberDeklan · **License / 协议**：[CyberDeklan Non-Commercial Share-Alike License v1.0](LICENSE)（有限开源：仅限非商业使用，须保留原作者署名，衍生及网络服务须同协议公开源码）

一个完全本地运行的有限开源（非商业）漫画全片重制工作台与轻量化 **Agent Harness**：以 **多轮工具调用（Tool-Calling）与上下文记忆压缩** 驱动本地多模态 LLM（Qwen4 / Qwen3.8 或任意 OpenAI 兼容 VLM），统筹 **全片 Map-Reduce 理解记忆**、**多语言上下文翻译与清晰矢量级排版层**、以及 **ComfyUI Qwen-Image-2.1 同场景锚定视觉重绘**，实现「一次 GPU 渲染干净无字底图，多语言毫秒级切换与清晰排版导出」。

A source-available (non-commercial), fully local **Manga Remake Studio** powered by a **lightweight multi-turn tool-calling agent harness** (minimal ReAct loop, typed `ToolRegistry`, reactive context compaction & image pruning, durable `BookMemory`, multimodal visual self-verification, and JSONL execution traces — inspired by minimalist open-source harnesses such as OpenHarness, Pi-agent, and smolagents).

## 核心架构 / Architecture

```text
Manga Folder / CBZ / Upload
          │
          ▼
┌──────────────────────────────────────────────────────────────────────┐
│              Lightweight Agent Harness (ReAct Tool Loop)             │
│  • 12 typed tools (overview, memory, inspect_image, plan, translate, │
│    render_page_gpu, retypeset_page_cpu, update_*, finish_task)      │
│  • ContextManager: image pruning + reactive compaction + JSONL trace │
│  • Closed-loop visual self-verification via inspect_page_image       │
└───────┬───────────────────────────────┬──────────────────────┬───────┘
        │                               │                      │
        ▼                               ▼                      ▼
  1. BookMemory                 2. Clean Base Render     3. Crisp Typesetter
  Map-Reduce Scan               ComfyUI Qwen-Image-2.1   2x Supersampled Pillow
  • Chapter isolation           • Single-GPU sequential  • Vertical CJK & Horizontal EN
  • Scene-scoped wardrobes      • Same-scene anchoring   • Tall-to-horizontal rebalancing
  • Bilingual glossary          • Zero ghost text base   • Instant CPU retypeset (<0.1s)
```

## 核心特性 / Features

- **轻量化多轮 Agent Harness (`src/manga_remake/harness/`)**: 零重型框架依赖，基于原生 OpenAI `tool_calls`（并兼容纯文本 JSON 工具调用回退），内置 `ToolRegistry`、`ContextManager`（自动裁剪旧图像节省 KV-cache、超预算反应式压缩历史上下文、严格保持 tool_call/tool 配对）、持久 JSONL 轨迹（`harness_runs/*.jsonl`）与重渲染次数熔断保护。
- **三阶段显存卸载与 GPU 协作移交 (`gpu_lease.py` + `pipeline.py`)**: 严格按「**Phase 1: VLM 批量规划与翻译 → 卸载 LLM 显存 → Phase 2: 申请协作式 GPU 租约并由 ComfyUI 热显存批量作图 → `POST /free` 显式卸载显存 → Phase 3: VLM 介入视觉审核与局部修复**」调度，单卡不爆显存、零重复加载模型（无协调器时自动无感退化为直连模式）。
- **无审查 / Heretic 本地模型优先 (`llm_client.py` + `builders.py`)**: 未显式指定模型时，VLM 与 ComfyUI `CLIPLoader` 均自动优先匹配 `heretic` / `abliterated` / `uncensored` 变体（如 `qwen3vl_8b_int8_convrot_heretic.safetensors`），忠实还原泳装/运动服/成人漫画原作视觉事实，避免过度拒绝或改衣。
- **内容分级混合自动路由 (`router.py`)**: 全年龄作品可自动路由至官方云端 API（Helium / OpenAI / Gemini）；检测到成人/R18/泳装内容（或云端触发安全拒绝）时，**强制无缝回落至本地无审查模型栈**，兼顾速度、成本与隐私。
- **逐格高清重绘 + 局部 2x 超采样排版 (`panels.py` + `typesetter.py`)**: 默认启用 `qwen_image_21_hq`（20 步 CFG 4.0，无 4 步糊图 LoRA），通过递归 XY-cut 自动切分每页分镜并逐格按完整 `1024px` 渲染后精确拼回；排版器改用逐气泡局部 2x 超采样合成，速度提升约 5–6 倍。
- **全片理解与篇章隔离记忆 (`memory.py`)**: Map 阶段按 4 页滚动批扫描（区分 `cover / frontispiece / story / credits`，强制记录真实服装剪裁、地面材质与同页转场），Reduce 阶段合成权威 `BookMemory`（章节边界、按 `chapter_ids` 严格隔离的角色、按 `scene_id` 隔离的服装映射、多语言术语表 `glossary`）。
- **底图重绘与多语言清晰排版彻底解耦 (`translator.py` + `typesetter.py`)**: ComfyUI 只生成一次干净无字底图（`pages_clean/`），确定性 2x 超采样 Pillow 排版引擎按目标语言输出清晰锐利气泡与文字（`pages_final/<lang>/`）。支持中文/日文竖排、英文/韩文自动断词换行与窄竖框横向重平衡，Web GUI 修改译文后 **0.1 秒内无 GPU 即时重排**。
- **同场景视觉锚定 + 统一清单 v2 (`pipeline.py`)**: 仅沿用同一 `scene_id` 正文页作为 ComfyUI `<image2>` 参考，严禁使用封面/彩插；`ProjectManifest` v2 自动迁移旧 v1 清单并兼容读取 `~/.manga-restyle/config.json`。
- **零构建现代 Web GUI (`web/`)**: 三栏暗色工作台（缩略图轨、图层/语言/卷帘对比舞台、Agent Harness + 记忆 + 气泡译文检查器），支持原生 `<dialog closedby="any">` 与移动端 `390×844` 无水平溢出。

## 快速安装 / Installation

```bash
git clone https://github.com/whmc76/manga-remake-studio.git
cd manga-remake-studio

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

任意兼容 OpenAI `/v1/chat/completions`（支持 `image_url`）的本地服务均可接入（推荐支持原生 `tool_calls`）：

- **本机公共推理服务 (`local-inference`)**: 默认自动探测 `http://127.0.0.1:30500/v1`（当前服务 `ggg/qwen3.8:27b`，已验证原生 `tool_calls`）。
- **Qwen4-35B-A3B + Heretic-v3 无审查 LoRA（推荐零降级本地方案，需 `llama.cpp >= b13758` 支持 `qwen4` pre-tokenizer）**:
  ```powershell
  # 需 llama.cpp b13758+（较旧的 b11960/b12900 会报错 unknown pre-tokenizer type: 'qwen4'）
  path\to\llama-server.exe `
    --model "path\to\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" `
    --lora "path\to\Qwen4-35B-A3B-GGUF\lora\Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf" `
    --mmproj "path\to\Qwen4-35B-A3B-GGUF\mmproj-F16.gguf" `
    --ctx-size 32768 --n-gpu-layers 999 --flash-attn on --reasoning-budget 0 --jinja `
    --host 127.0.0.1 --port 8080
  ```

### 2. ComfyUI Qwen-Image-2.1 权重表

| 节点 / Loader | 目录 | 推荐文件 |
| --- | --- | --- |
| `UNETLoader` | `models/diffusion_models/` | `qwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors` |
| `CLIPLoader` (`type="qwen_image"`) | `models/text_encoders/` | `qwen3vl_8b_int8_convrot_heretic.safetensors` |
| `VAELoader` | `models/vae/` | `qwen_image_2.1_vae_bf16.safetensors` |
| `LoraLoaderModelOnly` (可选 4 步加速) | `models/loras/` | `Qwen/qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors` |

需要 ComfyUI v0.48+（支持 `TextEncodeQwenImage21` Autogrow 点号键 `images.image_1` / `images.image_2` 与 `QwenImage21Cache`）。本机默认探测 `http://127.0.0.1:8510` 与 `8188`。

## 使用方法 / Usage

```bash
# 1. 环境自检（VLM + ComfyUI + 模型 + CJK 字体）
manga-remake doctor

# 2. 启动 Web Studio
manga-remake serve --host 127.0.0.1 --port 7868

# 3. 全片 / 章节范围 Map-Reduce 理解（生成 BookMemory 与双语术语表）
manga-remake understand "C:\path\to\manga" --pages 1-8

# 4. 启动轻量化多轮 Agent Harness 自动导演（含视觉自检）
manga-remake agent "C:\path\to\manga" \
  --style cinematic_live_action \
  --lang zh-CN \
  --pages 3-4 \
  --context-pages 1-8 \
  --goal "完成分镜规划、中英双语气泡翻译、渲染干净无字底图、即时重排双语版本并视觉自检"

# 5. 确定性 CLI 批处理
manga-remake run "C:\path\to\manga" \
  --style cinematic_live_action \
  --lang zh-CN \
  --text-mode translate_retypeset \
  --context-pages 1-8 \
  --pages 3-4

# 6. 基于同一套无字底图毫秒级切换语言（零 GPU 重绘）
manga-remake translate "C:\path\to\manga" --lang en --pages 3-4 --retypeset
manga-remake retypeset "C:\path\to\manga" --lang en --pages 3-4
```

## 字体自动探测 / Cross-Platform Fonts

`typesetter.py` 会按优先级自动探测跨平台 CJK/Latin 字体（支持设置页或 `MANGA_REMAKE_FONT` 自定义覆盖）：
1. 用户配置 `font_path` / 环境变量 `MANGA_REMAKE_FONT`
2. `~/.manga-remake/fonts/`、`~/.manga-localizer-studio/fonts/`、`~/.local/share/fonts/`
3. Windows（`msyhbd.ttc` / `simhei.ttf` / `msyh.ttc`）、macOS（`PingFang.ttc` / `Hiragino Sans GB.ttc`）、Linux（`NotoSansCJK-Bold.ttc` / `wqy-zenhei.ttc`）

## 协议与署名 / License & Attribution

- **原作者 / Original Author**：**CyberDeklan**
- **协议 / License**：[CyberDeklan Non-Commercial Share-Alike License v1.0](LICENSE)（Copyright (c) 2026 CyberDeklan）
- **保留署名 / Attribution Required**：任何副本、衍生修改、展示页面、文档或对外网络服务均须显著保留原作者署名 **CyberDeklan** 及原仓库链接（https://github.com/whmc76/manga-remake-studio）。
- **不可商用 / Non-Commercial Only**：未经 **CyberDeklan** 事前书面授权，严禁任何形式的商业使用、付费转售、广告变现或商业 SaaS / API 托管服务。
- **同协议开源与网络传染 / Share-Alike & Network Copyleft**：所有对外分发的修改版/衍生作品，以及基于修改版对外提供访问的非商业网络服务，均须按本协议原样免费公开完整对应源码并保留原作者署名。

如需商业授权，请通过原仓库联系原作者 **CyberDeklan**。
