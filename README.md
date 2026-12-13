# 🎸 band-tab-ai

**Agent-Native, Playability-First J-Pop / J-Rock AI Band Score Transcriber — Native UTF-8 Guitar Pro (`.gp`) Output**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

Most AI audio-to-tab pipelines dump raw polyphonic MIDI straight onto a fretboard, producing unplayable `fret 2 + fret 19` stretches, open-string bouncing, CJK garbling in `.gp5`, and distorted rhythm harmonics masquerading as lead melodies.

**`band-tab-ai`** solves this from first principles — combining **local GPU two-stage source separation**, a **full-guitar-range (`E2–E5`) Pure-Center Lead CQT microscope**, a **hard-constraint human-playability fretboard solver**, a **native UTF-8 Guitar Pro 7/8 (`.gp`) compiler**, and a **bundled Agent Skill (`skills/band-tab-ai/SKILL.md`)** so multimodal coding agents (Antigravity, Claude Code, Codex, etc.) can transcribe and visually verify band scores like a real guitarist.

---

## ✨ Key Highlights

- **Native UTF-8 `.gp` (GPIF) Compiler (`gp_writer.py`)**: Generates standards-compliant Guitar Pro 7/8 ZIP/XML archives directly — works out of the box in **TuxGuitar 1.6+** and **Guitar Pro 7/8** with **zero Chinese/Japanese title or section garbling**, full support for variable time signatures, tempo automations, bends, slides, vibrato, palm mutes, let-ring, brush up/down, bass, drums, and keyboard/synth tracks.
- **Two-Stage Separation (`BS-Roformer-SW` + Stereo Azimuth Pan Masking)**:
  - Stage 1 separates the mix into 6 clean stems (`guitar / bass / drums / vocals / piano / other`) + scans `piano.wav` / `other.wav` to avoid hallucinating non-existent keyboards.
  - Stage 2 splits stereo `guitar.wav` into `Hard-Left / Center / Hard-Right` via STFT directional masking and computes **`Pure-Center Lead CQT = max(0, CQT(Center) - 0.45 * avg(L, R))`** across the **full guitar range (`E2–E5`, 36 bins/octave)** with a synchronized **Pick-Attack Onset Envelope**.
- **Strict Human-Playability Fretboard Guard (`fretboard.py`)**: Auto-detects tuning (`Standard E`, `Eb Half-Step Down`, `Drop D`, `Drop Db`), enforces a hard `max_span <= 4 frets` ceiling (zero unplayable `2+19` chords), uses 4-fret position-box inertia, and penalizes high-fret ↔ open-string bouncing.
- **Dual Closed-Loop Verification (`audit`)**:
  - **Diatonic Key Purity Audit** (catches stray overtone notes while preserving verified borrowed chords)
  - **Lead-vs-Rhythm Half-Step Clash Audit** (eliminates low-mid minor-2nd mud such as distorted `B3` vs `C4`)
  - **Lead-Only Exact-Pitch CQT Hit Ratio + Cyan-Box Visual Overlay PNGs** (prevents loud rhythm chords from masking lead melody errors in coarse chroma scores)
- **Dual Mode — CLI + Agent Skill**: Run fully automated (`band-tab-ai run`) for fast multi-track drafts, or invoke the bundled `skills/band-tab-ai/SKILL.md` with your AI agent (`inspect` → visual spectrogram decoding → `audit` → `compile`) for human-playable studio-grade tabs.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Input Audio<br/>.flac / .wav / .mp3] --> B[44.1 kHz 24-bit<br/>Normalization]
    B --> C[Stage 1: BS-RoFormer-SW<br/>6-Stem Separation]
    C --> D[beat_this<br/>Variable-Meter Grid]
    C --> E[Stage 2: STFT Azimuth Split<br/>Hard-L / Center / Hard-R]
    E --> F[Full-Range E2-E5 Pure-Lead CQT<br/>+ Pick-Attack Onset Pack]
    C --> G[YourMT3+ on Isolated Stems<br/>Drums / Bass / Lead / Synth]
    D --> H[Structured BandScore JSON]
    F --> H
    G --> H
    H --> I[Hard-Gate Audit<br/>Diatonic + Clash + Cyan-Box CQT]
    I --> J[Native UTF-8 .gp Compiler<br/>GP7/8 & TuxGuitar Ready]
```

### Automated Raw MT3 vs `band-tab-ai` V5

| Dimension | Raw Polyphonic MIDI-to-Tab | `band-tab-ai` Automated (`run`) | `band-tab-ai` Agent Mode (`inspect` + `audit`) |
| --- | --- | --- | --- |
| Output Format | `.gp5` (CJK garbling common) | **Native UTF-8 `.gp`** | **Native UTF-8 `.gp`** |
| Max Chord Fret Span | `10–19` frets (unplayable) | **`<= 4` frets (hard guard)** | **`<= 2–4` frets (box-locked)** |
| Lead vs Rhythm Isolation | Mixed guitar bleed | Stereo pan split + articulation | **Two-stage azimuth subtraction + E2–E5 CQT** |
| Verification | None | Self-audio chroma loop | **Diatonic + Clash + Lead-only Cyan-Box CQT (`86–95%`)** |

---

## 🚀 Quickstart

### 1. Prerequisites
- Python **3.11+** (tested on 3.12 / 3.13)
- `ffmpeg` available on `PATH`
- NVIDIA CUDA GPU recommended (8 GB VRAM, e.g. RTX 3060 / 4060 / 5060, runs a 4-minute song in ~2 minutes)

### 2. Install (Preserve Your CUDA PyTorch!)

> **Important GPU Tip**: Install PyTorch with CUDA **first**, then install `band-tab-ai` so transitive dependencies (like `diffq`) don't downgrade `torch` to CPU-only. `transformers==4.45.2` is intentionally pinned for `YourMT3+` compatibility.

```bash
git clone https://github.com/rimesekai/band-tab-ai.git
cd band-tab-ai

# 1. Create venv and install CUDA PyTorch (adjust cu124/cu128/cu132 for your GPU)
uv venv
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Install band-tab-ai in editable mode
uv pip install -e ".[dev]"
```

### 3. Download Upstream Open-Source Checkpoints (~1.34 GB)

```bash
# Optional mirror for users in China:
# export HF_ENDPOINT=https://hf-mirror.com
band-tab-ai setup
```

Checkpoints are stored in `~/.cache/band-tab-ai/models` by default (override via `BAND_TAB_AI_MODELS_DIR`).

---

## 🎛️ CLI Usage

### Mode A — Fast Automated Full-Band Transcription
```bash
band-tab-ai run "song.flac" \
  --out "./output/song.gp" \
  --title "Song Title" \
  --artist "Band Name"
```

### Mode B — Agent-Native Precision Workflow (Recommended)
```bash
# 1. Two-stage separation + beat grid + stem scan + full-range (E2-E5) Pure-Lead CQT pack
band-tab-ai inspect "song.flac" --work-dir "./work/song"

# 2. (Agent or guitarist writes/refines ./work/song/band_score.json using the CQT pack)

# 3. Fast (<1s) compile to native UTF-8 .gp
band-tab-ai compile "./work/song/band_score.json" --out "./output/song.gp"

# 4. Hard-gate audit: diatonic purity + half-step clash + cyan-box CQT overlay + XML check
band-tab-ai audit "./work/song/band_score.json" \
  --work-dir "./work/song" \
  --key C --mode major \
  --gp "./output/song.gp"
```

---

## 🤖 Installing the Agent Skill

Copy `skills/band-tab-ai/` into your AI coding agent's skills directory (e.g., `~/.gemini/config/skills/band-tab-ai/` for Antigravity, or `.claude/skills/band-tab-ai/` for Claude Code), then simply ask your agent:

> *"Use band-tab-ai to transcribe `song.flac` into a playable native `.gp` band score."*

---

## 🧪 Running Tests

Pure-Python unit tests run in `< 2 seconds` without GPU or downloaded weights:

```bash
pytest -v
```

---

## 🙏 Acknowledgments & License

Code in this repository is released under the [MIT License](LICENSE). Model weights are downloaded directly from upstream open-source releases via `band-tab-ai setup`; see [NOTICE](NOTICE) for full attributions (`BS-RoFormer-SW`, `CPJKU/beat_this`, `YourMT3+`, `audio-separator`, `PyGuitarPro`).
