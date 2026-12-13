# 🎸 band-tab-ai

**面向 AI Agent 的可弹级 J-Pop / 日摇乐队扒谱引擎 —— 原生 UTF-8 Guitar Pro (`.gp`) 输出**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

传统 AI 扒谱往往把多轨原始 MIDI 直接粗暴映射到指板上，导致出现“2 品 + 19 品”这种人类根本弹不了的大跨度、高把位与 0 品空弦乱跳、`.gp5` 中日文标题乱码、以及失真节奏吉他泛音把主音旋律彻底淹没等问题。

**`band-tab-ai`** 将 **本地 GPU 两级音源分离**、**全吉他音域（`E2–E5`）纯主音 CQT 频谱显微镜**、**强人体工学指板求解器**、**原生 UTF-8 Guitar Pro 7/8 (`.gp`) 编译器** 以及 **标准 Agent Skill（`skills/band-tab-ai/SKILL.md`）** 打包在同一仓库中，既能一键跑出全自动乐队底稿，也能让具备视觉能力的多模态 AI Agent（Antigravity / Claude Code / Codex 等）像真实吉他手一样“看频谱、查离调、做方框叠图核验”，输出真正拿来就能弹的乐队总谱。

---

## ✨ 核心特性

- **原生 UTF-8 `.gp` (GPIF) 编译器（`gp_writer.py`）**：直接生成 Guitar Pro 7/8 标准 ZIP/XML 档案，**TuxGuitar 1.6+** 与 **Guitar Pro 7/8** 均可直接打开且**中日文标题/段落标记零乱码**；完整支持变拍、逐小节变速、推弦、滑音、颤音、闷音、延音、上下扫弦、贝斯、鼓组与合成器/键盘轨。
- **两级音源分离（`BS-Roformer-SW` + 立体声方位角二次剥离）**：
  - **一级分离**：将原曲拆为 `guitar / bass / drums / vocals / piano / other` 六轨干声，并自动扫描 `piano.wav` / `other.wav` 各段落能量，杜绝无中生有乱加键盘轨。
  - **二级分离**：对立体声 `guitar.wav` 做 STFT 方位角掩膜拆分（`Hard-Left / Center / Hard-Right`），计算 **`纯居中主音 CQT = max(0, CQT(Center) - 0.45 * avg(L, R))`**，强制覆盖 **完整吉他音域（`E2–E5`，每八度 36 bin）** 并同步绘制 **拨弦起音包络（Pick-Attack Onset）**，低音持续音与连续八分律动一览无余。
- **硬门禁人体工学指板求解（`fretboard.py`）**：自动识别调弦（标准 E / 降半音 Eb / Drop D / Drop Db），硬性锁定 **`max_span <= 4` 品**（彻底杜绝不可弹和弦），引入 4 品把位盒惯性与防空弦乱跳惩罚。
- **双闭环质量审计（`audit`）**：
  - **离调纯度审计**：按调式筛查全部非调内主音，清除泛音误抓、仅保留实锤借用和弦。
  - **主音-节奏半音碰音审计**：定位低中音小二度摩擦（如强失真 `Cmaj7` 的 `B3` 撞主音 `C4`）。
  - **纯主音独立精确音高命中率 + 青色方框叠加核验图**：不与节奏吉他混算 Chroma，肉眼直接确认青色音符框精准压在主音亮斑中心。
- **双模式同仓发布**：支持命令行一键全自动（`band-tab-ai run`），更推荐搭配仓库内置的 `skills/band-tab-ai/SKILL.md` 走 Agent 精扒闭环（`inspect` → 看图精扒 → `compile` → `audit`）。

---

## 🚀 快速开始

### 1. 环境准备
- Python **3.11+**（已在 3.12 / 3.13 实测通过）
- 系统 `PATH` 中已安装 `ffmpeg`
- 推荐 NVIDIA CUDA 显卡（8 GB 显存即可，如 RTX 3060 / 4060 / 5060）

### 2. 安装依赖（注意先装 CUDA 版 PyTorch）

> **避坑提示**：务必**先安装匹配显卡的 CUDA 版 PyTorch**，再安装本项目，避免部分上游依赖将 `torch` 降级为 CPU 版。项目已锁定 `transformers==4.45.2` 以兼容 `YourMT3+`。

```bash
git clone https://github.com/rimesekai/band-tab-ai.git
cd band-tab-ai

# 1. 创建虚拟环境并安装 CUDA PyTorch（按本机 CUDA 版本调整 cu124/cu128/cu132）
uv venv
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. 可编辑模式安装 band-tab-ai
uv pip install -e ".[dev]"
```

### 3. 一键下载上游开源模型权重（约 1.34 GB）

```bash
# 国内网络建议指定 HuggingFace 镜像：
# PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
# Bash:       export HF_ENDPOINT=https://hf-mirror.com
band-tab-ai setup
```

权重默认缓存在 `~/.cache/band-tab-ai/models`（可通过环境变量 `BAND_TAB_AI_MODELS_DIR` 自定义）。

---

## 🎛️ 命令行用法

### 模式 A：全自动极速乐队底稿
```bash
band-tab-ai run "song.flac" \
  --out "./output/song.gp" \
  --title "歌曲名" \
  --artist "乐队名"
```

### 模式 B：Agent 频谱精扒标准流程（推荐）
```bash
# 1. 两级分离 + 节拍网格 + 编制扫描 + 全音域 (E2-E5) 纯主音显微镜数据包
band-tab-ai inspect "song.flac" --work-dir "./work/song"

# 2. （由 AI Agent 或吉他手读取频谱图与峰值表，编写/精修 ./work/song/band_score.json）

# 3. 秒级编译原生 UTF-8 .gp
band-tab-ai compile "./work/song/band_score.json" --out "./output/song.gp"

# 4. 四项硬门禁审计：离调审计 + 半音碰音审计 + 纯主音青色方框叠图 + .gp XML 校验
band-tab-ai audit "./work/song/band_score.json" \
  --work-dir "./work/song" \
  --key C --mode major \
  --gp "./output/song.gp"
```

---

## 🤖 接入 AI Agent Skill

将仓库中的 `skills/band-tab-ai/` 目录复制到你的 Agent 技能目录（如 Antigravity 的 `~/.gemini/config/skills/band-tab-ai/` 或 Claude Code 的 `.claude/skills/band-tab-ai/`），之后直接发音频路径说“帮我扒这首歌的乐队 `.gp` 谱”即可自动触发完整 V5 流程。

---

## 🧪 运行单元测试

无需 GPU 与模型权重，2 秒内完成核心编译器、指板防不可弹门禁与频谱审计自测：

```bash
pytest -v
```

---

## 🙏 致谢与协议

本项目源代码采用 [MIT License](LICENSE) 开源。模型权重均由 `band-tab-ai setup` 从上游官方开源发布页按需下载，不随本仓库分发；详见 [NOTICE](NOTICE)。
