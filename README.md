# 🎸 band-tab-ai

**The Acoustic Microscope, Biomechanical Left-Hand Engine & Quality Gate for AI Band-Score Transcription — Native UTF-8 Guitar Pro (`.gp`) Output**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version: v0.9.0](https://img.shields.io/badge/Version-v0.9.0-blueviolet.svg)](pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

> **Core Positioning**: `band-tab-ai` does not try to out-listen closed-source native-audio giants (such as GPT-6.3 Astra) — it is the **Open-Source Engineering Harness & Post-Production Engine** for ALL AI band-score transcription workflows:
> 1. **Model Democratization**: Equips vision/code Agents without flagship native-audio listening (Claude Code, DeepSeek, Codex, Gemini) with local 2-stage separation, full-range F0 microscopes, and structured residual loops so they can transcribe full-length J-Rock band scores;
> 2. **The Last Mile for Any Model (Including Astra)**: Import external `.mid`, `.musicxml`/`.mxl`, `.gp5`, or `.gp` drafts from any frontier model via **`band-tab-ai import`**, then run **Zero-Drop 648mm biomechanical left-hand fingering, surgical bar-level zoom edits, J-Rock harmony audits, and native UTF-8 `.gp` compilation** — turning impressive audio-level output into rehearsal-ready, human-playable Guitar Pro scores.

---

## 🤔 Why `band-tab-ai` Even When Frontier Native-Audio Models Are Already Incredible?

Frontier native-audio models (e.g., Astra with max thinking effort) have crossed an astonishing threshold in full-song listening and arrangement transcription. Yet turning AI output into **daily-driver, human-playable Guitar Pro band scores** still demands deterministic engineering tools that one-shot chat cannot replace:

| Real-World Workflow Need | One-Shot Chat / Raw Automated MIDI | **With `band-tab-ai v0.9` Open-Source Harness** |
| --- | --- | --- |
| **Clean Input for Any Multimodal LLM** | Dense full mixes bury Lead Guitar & 2-voice vocal harmonies | **2-stage separation (6-stem BS-RoFormer + L/C/R split) + Guitar (`E2–E5`) & Vocal (`C3–C6`) CQT spectrograms + optional `--lrc` lyric-to-bar alignment** |
| **Idiomatic CAGED Fretboard & Hand Ergonomics** | No fretboard box memory — prone to awkward low-string mud or mid-phrase fret spikes (`10→17→10`) | **CAGED 5-Box System + Lead strings 1–4 preference + Zero-Drop 648mm geometry (4-finger/barre + ms shift check + 0% rapid >6f jumps)** |
| **Trust LLM Ears Over Noisy DSP Heuristics** | Auto-articulation & monophonic pitch trackers spam fake bends/slides and drop harmonies | **`articulate` defaults to `--report-only`; `gate` enforces objective P0 + CAGED ergonomics while keeping noisy CQT heuristics advisory (`[INFO]`)** |
| **Surgical Edits & Native UTF-8 Delivery** | Re-prompting chat drifts unrelated bars; mixed `.mid` / garbled `.gp5` | **Structured `band_score.json` + on-demand 16th/triplet `zoom` + universal `import` + concert-pitch Harmonica/Sax vocals + native UTF-8 `.gp`** |

**The stronger the underlying model becomes, the higher the ceiling with `band-tab-ai`** — just as stronger coding models still rely on compilers, debuggers, linters, and test suites.

---

## 🏗️ v0.9 Streamlined 4-Step Agent-Native + CAGED Architecture

```mermaid
flowchart LR
    A[Input Audio + Optional .lrc] --> B[1. inspect<br/>6-Stem BS-RoFormer + L/C/R Split + HMM key_map<br/>Guitar E2-E5 & Vocal C3-C6 CQT + LRC Bars + Clean Drums]
    B --> C[2. Trust LLM Ears & Vision<br/>Direct stem listening + CQT reading<br/>On-demand 16th/triplet zoom]
    C --> D[3. fingering — CAGED 5-Box Engine<br/>Key-aware C/A/G/E/D boxes + Lead 1-4 strings<br/>Zero-Drop 648mm + 4-Finger Barre + ms Shift]
    D --> E{4. gate Quality Gate<br/>P0 Physical/Harmony + CAGED Ergonomics}
    E -- FAIL fix_list --> C
    E -- PASS --> F[compile Native UTF-8 .gp<br/>GP7/8 & TuxGuitar Ready]
```

---

## ✨ What's New & Core Capabilities (v0.9)

1. **Streamlined Separation, Guitar & Vocal CQT Microscope + `--lrc` (`inspect` + `zoom`)**:
   - **2-Stage Separation + Dynamic Lead Channel Binding**: `BS-RoFormer-SW` 6-stem separation + stereo azimuth split (`Hard-Left / Center / Hard-Right`) automatically binds `recommended_lead_channel`.
   - **First-Class Vocal CQT + Optional `--lrc` Alignment**: Automatically renders `vocal_cqt_B*.png` (`C3–C6`) directly from `stems/vocals.wav` (preserving 2-voice chorus harmonies that monophonic pitch trackers drop) and aligns `.lrc` lyric lines onto bar numbers (`lyrics_bars.txt`).
   - **HMM Dynamic `key_map.json` + Anti-Failure Sensors**: Tracks real J-Rock modulations, exports `click_check` metronome audio, flags `[!VB]` vocal-bleed bars, scans repeated-section diffs, extracts `drums_clean.json`, and supports on-demand 16th/triplet `zoom`.
2. **CAGED 5-Box + Zero-Drop Biomechanical Fretboard Engine (`fingering`)**:
   - **Key-Aware CAGED 5-Box DP**: Models left-hand state as `(voicing, caged_box)` across canonical 4-fret `C / A / G / E / D` boxes per bar's local key — keeping entire phrases locked comfortably inside 1–2 boxes with **0% gratuitous mid-phrase fret spikes** (`10→17→10` eliminated!).
   - **Lead Guitar Strings 1–4 Preference & Bass Low-Neck Focus**: Keeps Lead melodies bright and clear on strings 1–4 (avoiding muddy 5th/6th strings) and Bass grounded in warm frets `0–7`.
   - **Zero Silent Drops + 648mm Physics**: Models real millimeter fret spacing, 4-finger + 5–6 string barre & mini-barre, high-fret + open-string pedals, millisecond shift feasibility, and same-string H/P & slide locking.
3. **Trust the LLM — Zero Noisy Auto-Rewriters (`articulate` read-only by default)**:
   - `band-tab-ai articulate` now defaults to `--report-only` (read-only F0 contour hints saved to `articulation_report.json`) so heuristic DSP never spams false bends/slides onto clean, reverb, or shoegaze tracks unless `--apply` is explicitly passed.
4. **Low-False-Positive Quality Gate & Native UTF-8 `.gp` (`gate` + `audition` + `compile`)**:
   - `gate` strictly enforces **6 objective P0 blockers** (UTF-8 GPIF XML, zero unplayable voicings, feasible ms shifts, valid technique physics, J-Rock smart harmony whitelist, zero simultaneous minor-2nd clashes) plus **CAGED ergonomics** (`rapid_jump_gt6 <= 2%`, `box_stay >= 85%`), while displaying noisy raw-CQT slot metrics as non-blocking `[INFO]` diagnostics (opt-in `--strict-audio`).
   - Concert-pitch **Harmonica (GM 22)** / **Alto Sax (GM 65)** vocal track export, triplets, 32nds, cross-bar ties, H/P, pre-bends, harmonics, faithful rests, and per-bar key changes in native `.gp`.

---

## 🚀 Quickstart

### 1. Prerequisites
- Python **3.11+** (tested on 3.12 / 3.13)
- `ffmpeg` on `PATH`
- NVIDIA CUDA GPU recommended (8 GB VRAM, e.g. RTX 3060 / 4060 / 5060)

### 2. Install (Install CUDA PyTorch First!)

> **GPU Tip**: Install PyTorch with CUDA **before** installing `band-tab-ai` so transitive dependencies don't overwrite `torch` with a CPU-only build. `transformers==4.45.2` is pinned for `YourMT3+` compatibility.

```bash
git clone https://github.com/rimesekai/band-tab-ai.git
cd band-tab-ai

uv venv
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[dev]"
```

### 3. Download Upstream Open-Source Checkpoints (~1.34 GB)

```bash
# Optional mirror for users in China:
# export HF_ENDPOINT=https://hf-mirror.com
band-tab-ai setup
```

---

## 🎛️ Core Agent-Native Commands (v0.9)

```bash
# 1. Inspect: 2-stage separation + Guitar (E2-E5) & Vocal (C3-C6) CQT + optional LRC bar alignment + HMM key_map + clean Drums
band-tab-ai inspect "song.flac" --work-dir "./work/song" --lrc "song.lrc"

# 2. (LLM listens directly to isolated stems + reads CQT PNGs; optional 16th/triplet zoom for fast solos)
band-tab-ai zoom "./work/song" --bars 59-62 --subdiv 16

# 3. Fingering: CAGED 5-Box System + Lead 1-4 strings + Zero-Drop 648mm biomechanical TAB solver
band-tab-ai fingering "./work/song/band_score.json"

# 4. Low-False-Positive Quality Gate + Self-Audition + Native UTF-8 .gp Compile
band-tab-ai gate "./work/song/band_score.json" --work-dir "./work/song"
band-tab-ai audition "./work/song/band_score.json" --work-dir "./work/song" --json
band-tab-ai compile "./work/song/band_score.json" --out "./output/song.gp"

# Optional read-only articulation inspector (never mutates score unless --apply is passed):
band-tab-ai articulate "./work/song/band_score.json" --work-dir "./work/song"

# ★ Upgrade Any External Draft (Astra / DAW / MIDI / MusicXML / GP5 / GP) with CAGED biomechanical fingering & native UTF-8 .gp
band-tab-ai import "external_draft.mid" --out "./work/song/band_score.json" --solve-fingering --compile-gp "./output/song_playable.gp"
```

*(An optional `band-tab-ai run` command is also included for quick rough multi-track drafts, though the Agent-Native 6-tool loop above is strongly recommended for playable guitar scores.)*

### Check the rhythm of each instrument

`inspect` writes `rhythm_reference.json` before you enter notes. For each stem and bar, `attacks_sec` gives attack times in seconds from the start of the recording. `sounding` lists the sixteenth-note positions with sound at their midpoint, counting from 1. Use these as listening cues. A bass root alone tells you little about where to pick again.

```bash
band-tab-ai audition "./work/song/band_score.json" --bars 17-20 --json
```

Open `audition/rhythm_*.wav` to hear the stem on the left and the written part on the right. The range selects the clips. Both `audition` and `audit` check all covered bars and save `rhythm_audit` in their JSON reports.

- `differences` lists missing and extra attacks in seconds and differences in sounding sixteenths. Consecutive tied notes have one attack. Simultaneous hits count once. Drum lengths are ignored.
- `recurring` flags a missing or extra attack at the same sixteenth in at least three bars with the same written rhythm. Check the listed bars before copying a fix.
- `onset_f1_pct` measures attack timing. A match must be within 50 ms and less than half a sixteenth apart. Tracks that share a stem are checked together. Missing stems are marked as skipped.

Bleed, reverb and weak attacks can produce false warnings. The checks leave the score unchanged. `gate --strict-audio` enforces `min_onset_f1_pct` for each available stem. Recurring differences remain advisory even when the song passes.

---

## 🤖 Choose Your AI Harness (One-Command Setup)

All harnesses share the exact same Python engine; pick the adapter tailored to your agent's native capabilities:

| Harness | Capabilities Used | Adapter Pack | One-Line Install |
| --- | --- | --- | --- |
| **Antigravity (Gemini)** | Vision + **Native Audio** (`gemini-api` short-clip critique) + 6-Tool & Gate Loop | [harnesses/antigravity/](harnesses/antigravity/) | `band-tab-ai init-harness antigravity` |
| **Claude Code** | Vision (`Read` PNGs) + **`zoom` / `audition --json` / `gate` Self-Correction Loop** | [harnesses/claude-code/](harnesses/claude-code/) | `band-tab-ai init-harness claude-code` |
| **OpenAI Codex CLI** | Vision + **`zoom` / `audition --json` / `gate` Self-Correction Loop** | [harnesses/codex/](harnesses/codex/) | `band-tab-ai init-harness codex` |
| **DeepSeek Harness** | Vision + **`zoom` / `audition --json` / `gate` Self-Correction Loop** + Mirror tips | [harnesses/deepseek/](harnesses/deepseek/) | `band-tab-ai init-harness deepseek` |

Cloning this repo directly into Claude Code, Codex, or DeepSeek also works zero-config via the root [CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md). Then simply ask:

> *"Use band-tab-ai to transcribe `song.flac` into a playable native `.gp` band score."*

---

## 🧪 Running Tests

The tests use synthetic audio and require no GPU or model downloads. They cover native `.gp` export, imports, fingering, harmony, rhythm, residual diagnostics and `gate`.

```bash
pytest -v
```

---

## 🙏 Acknowledgments & License

Code in this repository is released under the [MIT License](LICENSE). Model checkpoints are downloaded directly from upstream open-source releases via `band-tab-ai setup`; see [NOTICE](NOTICE) for full attributions (`BS-RoFormer-SW`, `CPJKU/beat_this`, `YourMT3+`, `audio-separator`, `PyGuitarPro`).
