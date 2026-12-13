# 🎸 band-tab-ai

**为多模态 AI Agent 打造的日摇 / J-Pop 专业乐队扒谱工具链与质检门禁 —— 原生 UTF-8 Guitar Pro (`.gp`) 输出**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version: v0.8.0](https://img.shields.io/badge/Version-v0.8.0-blueviolet.svg)](pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

> **核心定位**：`band-tab-ai` 不是用来和顶级闭源原生音频大模型（如 GPT-6.3 Astra）比拼“谁的裸听耳朵更强”，而是**面向所有 AI 扒谱工作流的开源工程底座（Open-Source Harness & Post-Production Engine）**：
> 1. **多模型能力平权**：给没有顶级原生音频听觉的 Agent（Claude Code / DeepSeek / Codex / Gemini 等）配齐本地声学显微镜、干声分离与残差自检，让它们也能扒整曲日摇乐队谱；
> 2. **打通工程最后一公里**：哪怕是前沿大模型（如 Astra）或外部工具直出的 MIDI / MusicXML / GP5 / GP，也能通过 **`band-tab-ai import`** 一键导入，跑一遍 **Zero-Drop 左手 648mm 生物力学排指法、定点局部精修、日摇乐理校验与原生 UTF-8 `.gp` 编译**——把“听着很强”稳定变成“**拿真吉他就能弹、改哪小节不牵连全曲、TuxGuitar 零乱码**”。

---

## 🤔 在前沿原生音频大模型已经极强的今天，为什么还需要 `band-tab-ai`？

新一代闭源原生音频模型（如开启极限思考预算的 Astra）在听辨整曲旋律、节奏与编曲上已经跨过惊艳的临界点。但把 AI 扒谱真正放进吉他手和乐队的日常工作流，还有 **3 件“一次性对话直出”天然做不到、必须靠本地确定性工程工具解决的事**：

| 场景痛点 | 仅靠单次对话直出 / 传统自动转谱 | **搭配 `band-tab-ai v0.8` 开源工程底座** |
| --- | --- | --- |
| **没有顶级原生音频权限/预算** | 仅靠视觉/代码模型（DeepSeek / Claude / Codex）无法直接听全混音 | **两级分离（BS-RoFormer 6 轨 + 左/中/右声像剥离）+ `E2–E5` 连续 F0 显微镜 + `audition --json` 残差自检，视觉模型也能扒整曲** |
| **拿真吉他上手弹 & 换把可行性** | 模型缺乏物理指板几何约束，易出现跨度抽筋、手指打架或高速段落来不及换把 | **Zero-Drop 左手生物力学引擎（648mm 真实品距 + 4 指与 5~6 弦大横按 + 毫秒级“来不来得及换把”判定 + 同弦技巧锁）** |
| **95% 很准但想定点精修第 47 小节** | 要求对话模型重生成容易牵连改坏其他正常段落 | **结构化 `band_score.json` + 任意 2~4 小节 16 分/三连音 `zoom` 放大镜 + 秒级增量编译，改哪小节只动哪小节** |
| **外部草稿升格 & 乐队总谱规范** | 不同模型输出格式各异（MIDI / MusicXML / GP5 乱码），缺乏统一回归验收 | **通用 `import`（一键导入 MIDI / MusicXML / GP5 / GP）+ 声学技巧精测 `articulate` + 日摇变化音白名单 `audit` + 可调门禁 `gate` + 原生 UTF-8 `.gp`** |

**底层模型越强，接上 `band-tab-ai` 的上限就越高**——就像编程大模型越强，越离不开编译器、Debugger、Linter 与自动化测试门禁。

---

## 🏗️ v0.8 Agent-Native 6 工具闭环架构

```mermaid
flowchart LR
    A[原始音频<br/>.flac / .wav / .mp3] --> B[1. inspect 体检与解剖<br/>6轨分离 + 动态声道 + HMM转调<br/>节拍体检 + 串音/差异扫描 + 干净鼓组]
    B --> C[2. AI Agent 分段精扒<br/>难点按需调用 zoom 16分/三连音特写]
    C --> D[3. articulate 声学技巧精测<br/>推弦合并 / Pre-bend / 滑弦 / H-P / 闷音 / X]
    D --> E[4. fingering 无损左手生物力学<br/>零删音 + 648mm品距 + 4指横按 + 毫秒换把]
    E --> F[5. audition + audit 双自检<br/>残差漏错音 + 起音F1 + 日摇变化音白名单]
    F --> G{6. gate 硬门禁验收}
    G -- FAIL 按 fix_list 定点返修 --> C
    G -- PASS --> H[compile 原生 UTF-8 .gp<br/>GP7/8 & TuxGuitar 零乱码]
```

---

## ✨ v0.8 六大核心能力

1. **全套前置雷达（`inspect` + `zoom`）**：
   - **两级分离 + 动态主音声道绑定**：`BS-RoFormer-SW` 6 轨分离 + 立体声方位角拆分（`Hard-Left / Center / Hard-Right`），自动识别主音在居中、左声道、右声道还是双吉他对位，下游所有工具动态跟随绑定。
   - **HMM 动态转调 `key_map.json` + 调弦/Capo 建议**：自动追踪日摇常见的副歌升半音（`+1st`）/ 升全音（`+2st`）与关系大小调转调，且不被单小节借用和弦带偏。
   - **防翻车三件套**：自动产出前 16 小节带节拍器嘀嗒声的 `click_check` 节拍体检音频、标出可能混进吉他轨的**主唱串音警戒区 `[!VB]`**、扫描重复副歌里实际不同的小节（**段落差异警报**，防止长歌复制偷懒），并自动提取干净的 16 分 `drums_clean.json`。
   - **全音域 `E2–E5` 连续 F0 显微镜 + 按需 `zoom` 放大镜**：频谱图直接叠加连续微音高曲线与高频拨片起音包络；遇到 16 分速弹 Solo、三连音或半音经过音时，随时用 `zoom --bars 59-62 --subdiv 16`（或 `--subdiv 12`）切出超清特写图与数值表。
2. **吉他技巧全链路识别与导出（`articulate` + `gp_writer`）**：
   - 回源隔离吉他干声精测 **推弦 / 预推弦（Pre-bend）/ 推弦回落（自动合并被拆成两音的推弦）、滑弦（Shift / Legato / Slide-in）、击勾弦（Hammer-On / Pull-Off）、揉弦、手掌闷音（PM）与切音制音（X）**。
   - 24 ticks/拍原生 UTF-8 `.gp`（GPIF）编译器完整支持 **`HopoOrigin / HopoDestination`、Pre-bend、自然/人工泛音、三连音（`<PrimaryTuplet>`）、32 分音符、跨小节连音线（Cross-bar Tie）、每小节动态调号**，并默认**忠实保留休止符**。
3. **Zero-Drop 无损指板 + 左手生物力学仿真（`fingering`）**：
   - **绝不静默删音**：将音符准确度与指板排布彻底解耦；若物理真按不出来，直接报错并推荐降半音调弦、Capo 或双吉他拆轨。
   - **物理级左手模型**：按 **648mm 吉他真实品丝间距（毫米）**计算伸展跨度，完整支持 **4 指分配 + 5~6 弦大横按 / 局部小横按 + 高把位空弦踏板**，按真实 BPM 毫秒间隔判定**“来不来得及换把”**，并将击勾弦与滑弦强制锁在同一根弦上。
4. **日摇乐理智能审查（`audit`）**：
   - 按局部 `key_map` 审查：自动放行**半音经过音、副属和弦（V/x）、借用和弦（`iv / bVI / bVII / bIII`）、半音下行线条（Line Cliché）与转调段落**；精准拦截无依据调外音、`+12 / +19st` 失真泛音鬼音，以及真正同时发声的 Lead/Rhythm 物理小二度打架。
5. **零依赖表达合成与残差自检（`audition`）**：
   - 纯 NumPy 拨弦合成器（无需 FluidSynth / SoundFont），支持推弦回落、预推弦、滑入、击勾弦软起音、制音、泛音与轻量过载失真渲染；输出 Top-K 高残差窗口、逐拍 `missing_in_score` / `extra_or_wrong_in_score` JSON、防刷分的 **Missing% / Extra% / Onset F1%** 三联指标，以及左右耳 A/B 与顺序盲听 MP3。
6. **可调阈值硬性验收门禁（`gate`）**：
   - 汇总 **P0 一票否决红线**（XML 结构、零不可弹、零超时换把、技巧物理合法、零未解释鬼音、零同时小二度冲突）与 **P1 量化指标**，全部阈值封装在可配置的 `GateThresholds` 中（支持 `--config` 与 `--warn-only` 随真歌校准微调），返回 `PASS / FAIL` 与逐小节 `fix_list`。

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

# 2. （AI Agent 分段精扒，遇到 16 分速弹 Solo、三连音或推弦时随时放大局部特写）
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

# ★ 外部谱面一键升格：把 Astra / DAW / 其他工具生成的 MIDI / MusicXML / GP5 / GP 直接导入并重排左手生物力学指法 + 导出原生 .gp
band-tab-ai import "external_draft.mid" --out "./work/song/band_score.json" --solve-fingering --compile-gp "./output/song_playable.gp"
```

*（仓库仍保留 `band-tab-ai run` 作为快速参考底稿命令，但真正可弹的吉他与乐队总谱强烈推荐走上述 Agent 6 步闭环。）*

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

无需 GPU 与模型权重，3 秒内跑完 15 项全量核心单测（原生 `.gp` 技巧与三连音编译、MIDI/MusicXML/GP 通用导入、HMM 转调追踪、日摇变化音白名单与泛音排雷、左手 648mm/4指/毫秒换把生物力学、推弦合并、16 分放大镜、残差诊断与 `gate` 门禁）：

```bash
pytest -v
```

---

## 🙏 致谢与协议

源代码采用 [MIT License](LICENSE) 开源；模型权重由 `band-tab-ai setup` 从上游官方发布页按需下载，详见 [NOTICE](NOTICE)。
