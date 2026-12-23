# 🎸 band-tab-ai

**为多模态 AI Agent 打造的日摇 / J-Pop 专业乐队扒谱工具链与质检门禁 —— 原生 UTF-8 Guitar Pro (`.gp`) 输出**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version: v0.9.0](https://img.shields.io/badge/Version-v0.9.0-blueviolet.svg)](pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

> **核心定位**：`band-tab-ai` 不是用来和顶级闭源原生音频大模型（如 GPT-6.3 Astra）比拼“谁的裸听耳朵更强”，而是**面向所有 AI 扒谱工作流的开源工程底座（Open-Source Harness & Post-Production Engine）**：
> 1. **多模型能力平权**：给没有顶级原生音频听觉的 Agent（Claude Code / DeepSeek / Codex / Gemini 等）配齐本地声学显微镜、干声分离与残差自检，让它们也能扒整曲日摇乐队谱；
> 2. **打通工程最后一公里**：哪怕是前沿大模型（如 Astra）或外部工具直出的 MIDI / MusicXML / GP5 / GP，也能通过 **`band-tab-ai import`** 一键导入，跑一遍 **Zero-Drop 左手 648mm 生物力学排指法、定点局部精修、日摇乐理校验与原生 UTF-8 `.gp` 编译**——把“听着很强”稳定变成“**拿真吉他就能弹、改哪小节不牵连全曲、TuxGuitar 零乱码**”。

---

## 🤔 在前沿原生音频大模型已经极强的今天，为什么还需要 `band-tab-ai`？

新一代闭源原生音频模型（如开启极限思考预算的 Astra）在听辨整曲旋律、节奏与编曲上已经跨过惊艳的临界点。但把 AI 扒谱真正放进吉他手和乐队的日常工作流，还有 **3 件“一次性对话直出”天然做不到、必须靠本地确定性工程工具解决的事**：

| 场景痛点 | 仅靠单次对话直出 / 传统自动转谱 | **搭配 `band-tab-ai v0.9` 开源工程底座** |
| --- | --- | --- |
| **把清晰干声与频谱交还给大模型** | 全混音里主音吉他和双声部人声互相遮蔽，传统自动转谱误报极高 | **两级分离（BS-RoFormer 6 轨 + L/C/R 拆声像）+ 吉他（`E2–E5`）& 人声（`C3–C6`）CQT 频谱图 + 可选 `--lrc` 歌词小节对齐** |
| **真吉他 CAGED 把位与左手顺手度** | 缺乏指板把位记忆，容易出现五六弦糊音或乐句中途突跳（如 `10→17→10`） | **CAGED 5 把位框系统 + 主音 1–4 弦优先 + Zero-Drop 648mm 物理引擎（4 指/横按 + 毫秒换把校验 + 0% 大跨度突跳）** |
| **绝不让高误报工具拖大模型后腿** | 自动加技巧狂刷假推滑弦、单音音高追踪在双人声和声处大面积漏音 | **`articulate` 默认 `--report-only` 只读参考；`gate` 只硬卡客观 P0 与 CAGED 指标，启发式 CQT 指标降级为 `[INFO]` 诊断参考** |
| **定点局部精修 & 原生 UTF-8 交付** | 重生成容易牵连全曲；外部草稿格式杂乱、GP5 中文乱码 | **结构化 `band_score.json` + 局部 `zoom` 放大镜 + 通用 `import` + 原调口琴/萨克斯人声轨 + 原生 UTF-8 `.gp` 零乱码** |

**底层模型越强，接上 `band-tab-ai` 的上限就越高**——就像编程大模型越强，越离不开编译器、Debugger、Linter 与自动化测试门禁。

---

## 🏗️ v0.9 精简 4 步 Agent-Native + CAGED 架构

```mermaid
flowchart LR
    A[原始音频 + 可选 .lrc] --> B[1. inspect 分离与出图<br/>6轨分离 + L/C/R声像 + HMM转调<br/>吉他E2-E5 & 人声C3-C6频谱 + LRC对齐 + 鼓轨]
    B --> C[2. 相信 LLM 亲自听辨与看图<br/>直接听纯净分轨 + 读 CQT 图写谱<br/>难点按需 zoom 16分/三连音特写]
    C --> D[3. fingering — CAGED 5 把位框引擎<br/>按调性锁 C/A/G/E/D 框 + 主音 1-4 弦<br/>Zero-Drop 648mm + 4指横按 + 毫秒换把]
    D --> E{4. gate 低误报门禁<br/>P0 物理/乐理红线 + CAGED 指标}
    E -- FAIL 按 fix_list 精修 --> C
    E -- PASS --> F[compile 原生 UTF-8 .gp<br/>GP7/8 & TuxGuitar 零乱码]
```

---

## ✨ v0.9 核心升级与四大能力

1. **分离音频 + 吉他/人声双频谱 + `--lrc` 歌词对齐（`inspect` + `zoom`）**：
   - **两级分离 + 动态主音声道绑定**：`BS-RoFormer-SW` 6 轨分离 + 立体声方位角拆分（`Hard-Left / Center / Hard-Right`），自动绑定主音声道。
   - **一等公民人声频谱 + 可选 `--lrc` 对齐**：直接从 `stems/vocals.wav` 渲染 `C3–C6` 人声 CQT 频谱（`vocal_cqt_B*.png`），双声部合唱不漏音；传入 `--lrc` 即可把歌词时间戳精准映射到小节号（`lyrics_bars.txt`），一眼分清主副歌与纯器乐间奏。
   - **HMM 动态转调 `key_map.json` + 防翻车三件套**：追踪日摇转调、导出 `click_check` 节拍体检音频、标出 `[!VB]` 串音警戒与重复段落差异，自动产出干净 `drums_clean.json`，并支持按需 `zoom` 16 分/三连音特写。
2. **CAGED 5 把位框 + Zero-Drop 648mm 生物力学引擎（`fingering`）**：
   - **带把位记忆的 CAGED Viterbi DP**：按每小节调性生成 5 个经典 4 品把位框（`C / A / G / E / D-shape`），DP 状态升级为 `(指型, 当前把位框)`——整段旋律稳稳锁在 1~2 个顺手把位框内，**彻底根除乐句中途突跳（如 `10→17→10`）**。
   - **主音避开五六弦 & 贝斯低把位偏好**：主音吉他优先编排在清晰明亮的 1–4 弦中高把位，电贝斯稳守浑厚的 `0–7` 品低把位。
   - **Zero-Drop 零删音物理校核**：648mm 真实品距、4 指与 5–6 弦横按、高把位空弦踏板、毫秒级换把判定与同弦击勾/滑弦锁。
3. **把乐感还给 LLM —— 告别高误报自动改谱（`articulate` 默认只读）**：
   - `band-tab-ai articulate` 降级为默认 `--report-only` 只读参考（仅生成 `articulation_report.json`），绝不再往清音/混响/钉鞋吉他上狂刷假推弦滑弦（仅在显式传 `--apply` 时才改写）。
4. **低误报质检门禁 + 原生 UTF-8 `.gp` 编译（`gate` + `audition` + `compile`）**：
   - `gate` 严格卡死 **6 项客观 P0 红线**（XML 结构、零不可弹、零超时换把、技巧物理合法、日摇乐理白名单、零同时小二度冲突）与 **CAGED 人体工学指标**（`rapid_gt6 <= 2%`、`box_stay >= 85%`）；高误报的原始 CQT 槽位统计仅作为非阻塞 `[INFO]` 诊断项输出（如需硬卡可传 `--strict-audio`）。
   - 人声轨支持原调 **口琴（GM 22）** / **中音萨克斯（GM 65）**（零降 E 移调），完整支持三连音、32 分音符、跨小节连音线、击勾弦、预推弦、泛音、忠实休止符与每小节动态调号。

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

## 🎛️ 核心 Agent-Native 命令 (v0.9)

```bash
# 1. 一键分离与出图：6轨分离 + 吉他(E2-E5)/人声(C3-C6)频谱 + 可选 LRC 歌词小节对齐 + HMM转调 + 干净鼓轨
band-tab-ai inspect "song.flac" --work-dir "./work/song" --lrc "song.lrc"

# 2. （LLM 直接听辨干净分轨 + 看频谱写谱；遇到 16 分速弹 Solo 或三连音时按需局部放大）
band-tab-ai zoom "./work/song" --bars 59-62 --subdiv 16

# 3. CAGED 5 把位框 + 主音 1-4 弦优先 + Zero-Drop 648mm 左手生物力学指板编排
band-tab-ai fingering "./work/song/band_score.json"

# 4. 低误报质检门禁 + 零依赖合成对比 + 编译原生 UTF-8 .gp
band-tab-ai gate "./work/song/band_score.json" --work-dir "./work/song"
band-tab-ai audition "./work/song/band_score.json" --work-dir "./work/song" --json
band-tab-ai compile "./work/song/band_score.json" --out "./output/song.gp"

# 可选只读声学技巧提示（默认 --report-only 不改动谱面，显式传 --apply 才改写）：
band-tab-ai articulate "./work/song/band_score.json" --work-dir "./work/song"

# ★ 外部谱面一键升格：把 Astra / DAW / 其他工具生成的 MIDI / MusicXML / GP5 / GP 导入并重排 CAGED 指法 + 导出原生 .gp
band-tab-ai import "external_draft.mid" --out "./work/song/band_score.json" --solve-fingering --compile-gp "./output/song_playable.gp"
```

*（仓库仍保留 `band-tab-ai run` 作为快速参考底稿命令，但真正可弹的吉他与乐队总谱强烈推荐走上述 Agent 6 步闭环。）*

### 逐轨核对节奏

`inspect` 会在写谱前生成 `rhythm_reference.json`。每个分轨按小节列出起音时间 `attacks_sec`（从录音开头算起，单位为秒）和有声的十六分音符位置 `sounding`（从 1 开始编号，在每格中点检测）。先听辨起音、延音和休止，再确定音高。仅凭贝斯根音无法判断何时再次拨弦。

```bash
band-tab-ai audition "./work/song/band_score.json" --bars 17-20 --json
```

打开 `audition/rhythm_*.wav`，左声道是原始分轨，右声道是谱面合成音。小节范围只决定导出的试听片段。`audition` 和 `audit` 都会核对音频覆盖的所有小节，并将 `rhythm_audit` 写入各自的 JSON 报告。

- `differences` 列出漏记或多记的起音时间（秒）和延音、休止有出入的十六分音符位置。延音线连接的音符只算一次起音，同时发声的音符也只算一次。鼓轨不比较时值。
- `recurring` 标出至少三个谱面节奏相同的小节中，在同一位置反复漏记或多记的起音。批量修改前请逐小节核实。
- `onset_f1_pct` 衡量起音时间的一致性。匹配误差须在 50 毫秒以内，且小于十六分音符时长的一半。共用同一分轨的声部会合并核对，缺少对应分轨时会标记为跳过。

串音、混响和较弱的起音都可能导致误报。检查不会改写谱面。`gate --strict-audio` 对每个可用分轨执行 `min_onset_f1_pct` 阈值检查。即使全曲通过，重复出现的差异仍会提示复核。

---

## 🤖 选择你的 AI Harness（一条命令安装适配包）

所有 Harness 共享同一套 Python 内核，根据不同模型的原生能力提供专属适配包：

| Harness | 启用能力组合 | 适配目录 | 一键安装命令 |
| --- | --- | --- | --- |
| **Antigravity (Gemini)** | 视觉看频谱 + **原生音频短片段听辨** + 6 工具与门禁闭环 | [harnesses/antigravity/](harnesses/antigravity/) | `band-tab-ai init-harness antigravity` |
| **Claude Code** | 视觉看图 + **`zoom` / `audition --json` / `gate` 自纠闭环** | [harnesses/claude-code/](harnesses/claude-code/) | `band-tab-ai init-harness claude-code` |
| **OpenAI Codex CLI** | 视觉看图 + **`zoom` / `audition --json` / `gate` 自纠闭环** | [harnesses/codex/](harnesses/codex/) | `band-tab-ai init-harness codex` |
| **DeepSeek Harness** | 视觉看图 + **`zoom` / `audition --json` / `gate` 自纠闭环** + 镜像提示 | [harnesses/deepseek/](harnesses/deepseek/) | `band-tab-ai init-harness deepseek` |

直接在 Claude Code / Codex / DeepSeek 中打开本仓库也通过根目录 [CLAUDE.md](CLAUDE.md) 与 [AGENTS.md](AGENTS.md) 零配置自动生效。

---

## 🧪 运行单元测试

测试使用合成音频，无需 GPU 或下载模型，覆盖原生 `.gp` 导出、导入、指法、和声、节奏、残差诊断和 `gate`。

```bash
pytest -v
```

---

## 🙏 致谢与协议

源代码采用 [MIT License](LICENSE) 开源；模型权重由 `band-tab-ai setup` 从上游官方发布页按需下载，详见 [NOTICE](NOTICE)。
