# 🎸 band-tab-ai

**专为 AI Agent 打造的 J-Pop / 日摇可弹级乐队扒谱引擎 —— 原生 UTF-8 Guitar Pro (`.gp`) 输出**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

端到端全自动音频转 MIDI 扒谱在电吉他曲目上一直存在硬伤：失真和弦泛音极易被误识别为旋律、指板动辄跨出 `2 品 + 19 品` 根本弹不了、`.gp5` 导出中日文乱码、且仅靠粗粒度评价看不出主音跑偏。

**`band-tab-ai`** 选择了一条彻底面向 **Agent-Native** 的路线：为多模态 AI Agent（Antigravity / Claude Code / Codex 等）配齐**眼睛、耳朵和精准节奏组**——把两级音源分离、三声道全音域（`E2–E5`）纯主音显微镜、独立鼓轨自动提取、零外部依赖的**合成试听与逐小节频谱残差自检（`audition`）**、离调/碰音审计与原生 UTF-8 `.gp` 编译全部封装成标准化工具链，让 Agent 把 100% 的音乐推理能力集中在**写出真正顺手好弹的主音与节奏吉他谱**上。

---

## ✨ 核心亮点

- **两级分离 + 三声道全音域（`E2–E5`）显微镜（`inspect`）**：
  - **一级分离**：`BS-RoFormer-SW` 拆出 6 轨干声（`guitar / bass / drums / vocals / piano / other`）+ `beat_this` 变拍网格 + 自动扫描 `piano.wav / other.wav` 编制（杜绝凭空加键盘）+ 自动产出开箱即用的 `drums_clean.json`（16 分标准 GP7 干净鼓轨）。
  - **二级分离**：对 `guitar.wav` 做 STFT 立体声方位角掩膜拆分（`Hard-Left / Center / Hard-Right`），逐 8 小节自动识别**居中主音**或**双吉他极左极右对位**，渲染**全吉他音域（`E2–E5`，36 bins/octave）**纯主音 CQT 频谱图 + **拨弦起音包络（Pick-Attack Onset）**，低音持续音与连续八分脉冲绝不遗漏。
- **零依赖合成试听与残差自检闭环（`audition`）**：
  - 内置纯 NumPy 物理拨弦吉他/贝斯/鼓合成器（无需安装 FluidSynth 或下载 SoundFont）。
  - 自动渲染 `synth_lead.wav / synth_guitars.wav / synth_full.wav`，与原曲独立干声逐小节计算精确音高 CQT 残差，绘制 `residual_overview.png`，并自动为误差最大的 Top-K 窗口导出**左右耳 A/B 对照音频（左耳原曲、右耳合成）**及**顺序对照 MP3**（可直接喂给多模态音频模型自我纠错），在交付前就把离调、漏音、稀疏节奏提前拦下来。
- **四项硬门禁质量审计（`audit`）**：
  - **离调纯度审计**（剔除泛音假音符，仅保留贝斯实锤的借用和弦）
  - **主音-节奏半音碰音审计**（消除低中音小二度摩擦，如失真 `B3` 撞 `C4`）
  - **纯主音独立青色方框叠加核验图** + **原生 `.gp` XML 结构完整性校验**
- **原生 UTF-8 `.gp` (GPIF) 编译器（`gp_writer.py`）**：**TuxGuitar 1.6+** 与 **Guitar Pro 7/8** 直接打开零乱码，支持推弦、滑音、颤音、闷音、延音、上下扫弦、贝斯、鼓组与合成器轨。
- **开箱即用的 Agent Skill（`skills/band-tab-ai/SKILL.md`）**：复制到 Antigravity / Claude Code / Codex 即可直接用自然语言驱使 Agent 完成全流程。

---

## 🚀 快速开始

### 1. 环境准备
- Python **3.11+**（已在 3.12 / 3.13 实测通过）
- 系统 `PATH` 已安装 `ffmpeg`
- 推荐 NVIDIA CUDA 显卡（8 GB 显存即可）

### 2. 安装（先装 CUDA 版 PyTorch！）

```bash
git clone https://github.com/rimesekai/band-tab-ai.git
cd band-tab-ai

uv venv
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[dev]"
```

### 3. 一键下载上游开源模型权重（约 1.34 GB）

```bash
# 国内网络建议配置 HuggingFace 镜像：
# PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
band-tab-ai setup
```

---

## 🎛️ 核心 Agent-Native 命令 (v0.8)

```bash
# 1. 一键体检与解剖：两级分离 + 动态声道绑定 + HMM 动态转调 key_map + 节拍体检 + 主唱串音警戒 + 段落差异扫描 + 干净鼓轨
band-tab-ai inspect "song.flac" --work-dir "./work/song"

# 2. （AI Agent 分段精扒，遇到 16 分速弹 Solo、半音经过音或推弦时随时放大局部特写）
band-tab-ai zoom "./work/song" --bars 59-62 --subdiv 16

# 3. 声学技巧精测：回源干声检测推弦/预推弦/滑弦/击勾弦/揉弦/闷音/制音（自动合并拆开的推弦）
band-tab-ai articulate "./work/song/band_score.json" --work-dir "./work/song"

# 4. Zero-Drop 左手生物力学无损指板求解（648mm 品距 + 4指横按 + 毫秒换把速度判定 + 击勾弦/滑弦同弦锁定）
band-tab-ai fingering "./work/song/band_score.json"

# 5. 残差自检 + 日摇乐理审查（支持转调、经过音/副属/借用和弦白名单与 +12/+19st 泛音排雷）+ 可调阈值门禁验收
band-tab-ai audition "./work/song/band_score.json" --work-dir "./work/song" --json
band-tab-ai audit "./work/song/band_score.json" --work-dir "./work/song"
band-tab-ai gate "./work/song/band_score.json" --work-dir "./work/song"

# 6. 秒级编译原生 UTF-8 .gp（支持三连音、32分音符、跨小节连音线、击勾弦、预推弦、泛音、准确休止符与动态调号）
band-tab-ai compile "./work/song/band_score.json" --out "./output/song.gp"
```

*（仓库仍保留 `band-tab-ai run` 作为快速参考底稿命令，但真正可弹的吉他与乐队总谱强烈推荐走上述 Agent 闭环。）*

---

## 🤖 选择你的 AI Harness（一条命令安装适配包）

所有 Harness 共享同一套 Python 内核，根据不同模型的原生能力提供专属适配包：

| Harness | 启用能力组合 | 适配目录 | 一键安装命令 |
| --- | --- | --- | --- |
| **Antigravity (Gemini)** | 视觉看频谱 + **原生音频短片段听辨** + 残差 JSON | [harnesses/antigravity/](harnesses/antigravity/) | `band-tab-ai init-harness antigravity` |
| **Claude Code** | 视觉看图 + **`audition --json` 逐拍漏音/错音自纠闭环** | [harnesses/claude-code/](harnesses/claude-code/) | `band-tab-ai init-harness claude-code` |
| **OpenAI Codex CLI** | 视觉看图 + **`audition --json` 逐拍漏音/错音自纠闭环** | [harnesses/codex/](harnesses/codex/) | `band-tab-ai init-harness codex` |
| **DeepSeek Harness** | 视觉看图 + **`audition --json` 逐拍漏音/错音自纠闭环** + 镜像提示 | [harnesses/deepseek/](harnesses/deepseek/) | `band-tab-ai init-harness deepseek` |

直接在 Claude Code / Codex / DeepSeek 中打开本仓库也通过根目录 [CLAUDE.md](CLAUDE.md) 与 [AGENTS.md](AGENTS.md) 零配置自动生效。

---

## 🧪 运行单元测试

无需 GPU 与模型权重，2 秒内完成核心编译器、指板门禁、声像剥离与合成残差审计全量自测：

```bash
pytest -v
```

---

## 🙏 致谢与协议

源代码采用 [MIT License](LICENSE) 开源；模型权重由 `band-tab-ai setup` 从上游官方发布页按需下载，详见 [NOTICE](NOTICE)。
