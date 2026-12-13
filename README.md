# 🎸 band-tab-ai

**Agent-Native J-Pop / J-Rock Band Score Transcriber — Native UTF-8 Guitar Pro (`.gp`) Output**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

End-to-end automated MIDI-to-tab neural models consistently fail real guitarists: distorted power-chord harmonics masquerade as melodies, fingerings stretch across `fret 2 + fret 19`, `.gp5` garbles Chinese/Japanese titles, and loud rhythm chords mask wrong lead notes in coarse evaluations.

**`band-tab-ai`** takes a fundamentally different **Agent-Native** approach: it gives multimodal AI coding agents (Antigravity, Claude Code, Codex, etc.) **surgical eyes, ears, and a rhythm section** — automating two-stage stem separation, 3-channel full-range (`E2–E5`) pure-lead spectrograms, isolated-stem drum extraction, zero-dependency **self-audition synthesis & bar-level residual ranking**, diatonic/clash audits, and native UTF-8 `.gp` compilation — so the Agent focuses 100% of its musical reasoning on writing **genuinely playable Lead & Rhythm Guitar tabs**.

---

## ✨ Why Agent-Native Beats Raw Automated Transcription

- **Two-Stage Separation + 3-Channel Full-Range (`E2–E5`) Microscope (`inspect`)**:
  - **Stage 1**: `BS-RoFormer-SW` splits the song into 6 clean stems (`guitar / bass / drums / vocals / piano / other`), `beat_this` builds the variable-meter bar grid, `piano.wav` / `other.wav` are scanned to avoid hallucinating absent keyboards, and `drums_clean.json` is automatically extracted from isolated `drums.wav`.
  - **Stage 2**: Stereo `guitar.wav` is split via STFT azimuth masking into `Hard-Left / Center / Hard-Right`, automatically detecting **Center Lead** vs **Dual L/R Counterpoint** per 8-bar window and rendering subtracted Pure-Lead CQT spectrograms across the **full guitar range (`E2–E5`, 36 bins/octave)** with a synchronized **Pick-Attack Onset Envelope** (so low pedal tones and continuous 8th-note grooves are never missed!).
- **Zero-Dependency Self-Audition & Spectral Residual Critique (`audition`)**:
  - Built-in pure-NumPy Karplus-Strong plucked-string guitar/bass/drum synthesizer (no FluidSynth or SoundFont downloads needed!).
  - Renders `synth_lead.wav`, `synth_guitars.wav`, and `synth_full.wav`, computes **bar-by-bar exact-pitch CQT residuals** against the isolated original stems, plots `residual_overview.png`, and automatically exports **Stereo A/B (`L=Original, R=Synth`)** + **Sequential (`Orig → Synth`)** clips for the Top-K highest-mismatch windows so the Agent (or guitarist) catches errors *before* delivering the `.gp` file.
- **Hard-Gate Quality Audit (`audit`)**:
  - **Diatonic Key Purity Audit** (catches stray overtone `#4`/`#1` ghosts while keeping bass-verified borrowed chords)
  - **Lead-vs-Rhythm Half-Step Clash Audit** (eliminates low-mid minor-2nd mud such as distorted `B3` vs `C4`)
  - **Lead-Only Exact-Pitch CQT Cyan-Box Visual Overlays** + **Native `.gp` XML Structural Validation**
- **Native UTF-8 `.gp` (GPIF) Compiler (`gp_writer.py`)**: Works directly in **TuxGuitar 1.6+** and **Guitar Pro 7/8** with zero CJK garbling, supporting bends, slides, vibrato, palm mutes, let-ring, brush up/down, bass, drums, and synth/keyboard tracks.
- **Bundled Agent Skill (`skills/band-tab-ai/SKILL.md`)**: Drop straight into Antigravity, Claude Code, or Codex.

---

## 🏗️ Agent-Native Closed-Loop Architecture

```mermaid
flowchart LR
    A[Input Audio<br/>.flac / .wav / .mp3] --> B[band-tab-ai inspect<br/>BS-RoFormer 6-Stem + beat_this]
    B --> C[3-Channel L/C/R Azimuth Split<br/>Full-Range E2-E5 CQT + Onsets]
    B --> D[Auto Clean Drums JSON<br/>+ Bass Roots + Stem Scan]
    C --> E[AI Agent Musical Reasoning<br/>Lead + Rhythm Fretboard Box]
    D --> E
    E --> F[band-tab-ai audition<br/>Synth + Bar Residual Top-K + A/B Clips]
    F -- Self-correct weak bars --> E
    F --> G[band-tab-ai audit<br/>Diatonic + Clash + Cyan-Box CQT]
    G --> H[band-tab-ai compile<br/>Native UTF-8 .gp GP7/8 & TuxGuitar]
```

| Dimension | Raw Polyphonic MIDI-to-Tab | `band-tab-ai` Agent Workflow (`inspect` → `audition` → `audit`) |
| --- | --- | --- |
| Output Format | `.gp5` (CJK garbling common) | **Native UTF-8 `.gp` (GP7/8 & TuxGuitar)** |
| Max Chord Fret Span | `10–19` frets (unplayable) | **`<= 2–4` frets (ergonomic box-locked)** |
| Guitar Separation | Mixed distortion bleed | **Two-stage L/C/R azimuth subtraction + full `E2–E5` CQT + Onsets** |
| Pre-Delivery Verification | None | **Self-Audition Residual Top-K + Diatonic + Clash + Cyan-Box CQT (`86–95%`)** |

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

## 🎛️ Core Agent-Native Commands (v0.8)

```bash
# 1. Inspect: 2-stage separation + dynamic Lead channel + HMM key_map + click-check + vocal-bleed & section-diff scan + clean Drums
band-tab-ai inspect "song.flac" --work-dir "./work/song"

# 2. Zoom (on demand): 16th-note / triplet close-up PNG + 5-cent F0 contour & table for fast solos/bends/chromatic runs
band-tab-ai zoom "./work/song" --bars 59-62 --subdiv 16

# 3. Articulate: detect/merge Bends/Pre-bends/Releases, Slides, Hammer-On/Pull-Off, Vibrato, Palm Mute & Dead Notes (X)
band-tab-ai articulate "./work/song/band_score.json" --work-dir "./work/song"

# 4. Fingering: Zero-Drop biomechanical solver (648mm fret geometry + 4-finger/barre + ms hand-shift speed + same-string H/P & slide lock)
band-tab-ai fingering "./work/song/band_score.json"

# 5. Self-Audition + J-Rock Smart Audit (local key_map, passing/borrowed/V/x whitelist, +12/+19st ghost check) + Configurable Gate
band-tab-ai audition "./work/song/band_score.json" --work-dir "./work/song" --json
band-tab-ai audit "./work/song/band_score.json" --work-dir "./work/song"
band-tab-ai gate "./work/song/band_score.json" --work-dir "./work/song"

# 6. Compile native UTF-8 .gp (<1s — triplets, 32nds, cross-bar ties, H/P, pre-bends, harmonics, faithful rests & per-bar keys)
band-tab-ai compile "./work/song/band_score.json" --out "./output/song.gp"
```

*(An optional `band-tab-ai run` command is also included for quick rough multi-track drafts, though the Agent-Native loop above is strongly recommended for playable guitar scores.)*

---

## 🤖 Choose Your AI Harness (One-Command Setup)

All harnesses share the exact same Python engine; pick the adapter tailored to your agent's native capabilities:

| Harness | Capabilities Used | Adapter Pack | One-Line Install |
| --- | --- | --- | --- |
| **Antigravity (Gemini)** | Vision + **Native Audio** (`gemini-api` short-clip critique) + JSON Residual | [harnesses/antigravity/](harnesses/antigravity/) | `band-tab-ai init-harness antigravity` |
| **Claude Code** | Vision (`Read` PNGs) + **`audition --json` Missing/Extra Residual Loop** | [harnesses/claude-code/](harnesses/claude-code/) | `band-tab-ai init-harness claude-code` |
| **OpenAI Codex CLI** | Vision + **`audition --json` Missing/Extra Residual Loop** | [harnesses/codex/](harnesses/codex/) | `band-tab-ai init-harness codex` |
| **DeepSeek Harness** | Vision + **`audition --json` Missing/Extra Residual Loop** + Mirror tips | [harnesses/deepseek/](harnesses/deepseek/) | `band-tab-ai init-harness deepseek` |

Cloning this repo directly into Claude Code, Codex, or DeepSeek also works zero-config via the root [CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md). Then simply ask:

> *"Use band-tab-ai to transcribe `song.flac` into a playable native `.gp` band score."*

---

## 🧪 Running Tests

Pure-Python unit tests run in `< 2 seconds` with zero GPU or model downloads:

```bash
pytest -v
```

---

## 🙏 Acknowledgments & License

Code in this repository is released under the [MIT License](LICENSE). Model checkpoints are downloaded directly from upstream open-source releases via `band-tab-ai setup`; see [NOTICE](NOTICE) for full attributions (`BS-RoFormer-SW`, `CPJKU/beat_this`, `YourMT3+`, `audio-separator`, `PyGuitarPro`).
