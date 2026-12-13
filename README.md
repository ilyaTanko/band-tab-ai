# 🎸 band-tab-ai

**The Acoustic Microscope, Biomechanical Left-Hand Engine & Quality Gate for AI Band-Score Transcription — Native UTF-8 Guitar Pro (`.gp`) Output**

[English](README.md) | [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version: v0.8.0](https://img.shields.io/badge/Version-v0.8.0-blueviolet.svg)](pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Format: Guitar Pro 7/8 (.gp)](https://img.shields.io/badge/Output-Native%20.gp%20(GPIF)-orange.svg)](src/band_tab_ai/gp_writer.py)

> **Core Positioning**: `band-tab-ai` does not try to out-listen closed-source native-audio giants (such as GPT-6.3 Astra) — it is the **Open-Source Engineering Harness & Post-Production Engine** for ALL AI band-score transcription workflows:
> 1. **Model Democratization**: Equips vision/code Agents without flagship native-audio listening (Claude Code, DeepSeek, Codex, Gemini) with local 2-stage separation, full-range F0 microscopes, and structured residual loops so they can transcribe full-length J-Rock band scores;
> 2. **The Last Mile for Any Model (Including Astra)**: Import external `.mid`, `.musicxml`/`.mxl`, `.gp5`, or `.gp` drafts from any frontier model via **`band-tab-ai import`**, then run **Zero-Drop 648mm biomechanical left-hand fingering, surgical bar-level zoom edits, J-Rock harmony audits, and native UTF-8 `.gp` compilation** — turning impressive audio-level output into rehearsal-ready, human-playable Guitar Pro scores.

---

## 🤔 Why `band-tab-ai` Even When Frontier Native-Audio Models Are Already Incredible?

Frontier native-audio models (e.g., Astra with max thinking effort) have crossed an astonishing threshold in full-song listening and arrangement transcription. Yet turning AI output into **daily-driver, human-playable Guitar Pro band scores** still demands deterministic engineering tools that one-shot chat cannot replace:

| Real-World Workflow Need | One-Shot Chat / Raw Automated MIDI | **With `band-tab-ai v0.8` Open-Source Harness** |
| --- | --- | --- |
| **No Flagship Native-Audio Access / Budget** | Vision/code Agents (DeepSeek / Claude / Codex) cannot hear dense full mixes directly | **2-stage separation (6-stem BS-RoFormer + L/C/R azimuth split) + `E2–E5` continuous F0 microscope + `audition --json` residual loop** |
| **Real Left-Hand Playability & Shift Speed** | No physical fretboard geometry — prone to awkward stretches or physically impossible rapid shifts | **Zero-Drop biomechanical engine (648mm fret spacing + 4-finger & 5–6 string barre + millisecond shift feasibility + same-string H/P & slide lock)** |
| **Surgical Edits Without Breaking Other Bars** | Asking a chat model to fix Bar 47 often drifts or rewrites unrelated bars | **Structured `band_score.json` + on-demand 16th/triplet `zoom` close-up + sub-second incremental compile** |
| **Upgrading External Drafts & Uniform Delivery** | Mixed `.mid` / `.musicxml` / garbled `.gp5` outputs with no objective verification | **Universal `import` (MIDI / MusicXML / GP5 / GP) + acoustic `articulate` + J-Rock `audit` + configurable `gate` + native UTF-8 `.gp`** |

**The stronger the underlying model becomes, the higher the ceiling with `band-tab-ai`** — just as stronger coding models still rely on compilers, debuggers, linters, and test suites.

---

## 🏗️ v0.8 Agent-Native 6-Tool Closed-Loop Architecture

```mermaid
flowchart LR
    A[Input Audio<br/>.flac / .wav / .mp3] --> B[1. inspect<br/>6-Stem BS-RoFormer + Dynamic Pan + HMM key_map<br/>Click-Check + Bleed/Diff Scan + Clean Drums]
    B --> C[2. AI Agent Transcription<br/>On-demand 16th/triplet zoom for solos & chromatic runs]
    C --> D[3. articulate<br/>Acoustic Bend Merger / Pre-bend / Slide / H-P / PM / Dead Note]
    D --> E[4. fingering<br/>Zero-Drop 648mm Geometry + 4-Finger Barre + ms Shift Check]
    E --> F[5. audition + audit<br/>Missing/Extra/Onset F1 + J-Rock Harmony Whitelist]
    F --> G{6. gate Quality Gate}
    G -- FAIL fix_list loop --> C
    G -- PASS --> H[compile Native UTF-8 .gp<br/>GP7/8 & TuxGuitar Ready]
```

---

## ✨ What's New & Core Capabilities (v0.8)

1. **Acoustic Radar & 16th-Note Microscope (`inspect` + `zoom`)**:
   - **2-Stage Separation + Dynamic Lead Channel Binding**: `BS-RoFormer-SW` 6-stem separation + stereo azimuth split (`Hard-Left / Center / Hard-Right`) automatically binds `recommended_lead_channel` across all downstream tools (no hardcoded center assumption!).
   - **HMM Dynamic `key_map.json` + Tuning/Capo Hints**: Tracks real J-Rock modulations (`+1st` / `+2st` final chorus lifts, relative/parallel shifts) without flipping on 1-bar borrowed chords.
   - **Anti-Failure Sensors**: Exports `click_check` metronome audio for beat-grid verification, flags `[!VB]` vocal-bleed bars, runs a **section self-similarity diff scanner** to stop blind Chorus copy-pasting, and extracts clean 16th-note `drums_clean.json`.
   - **Continuous F0 Overlay + On-Demand `zoom`**: Overlays continuous sub-semitone F0 curves & pick-attack flux on full-range `E2–E5` CQT PNGs; run `band-tab-ai zoom --bars 59-62 --subdiv 16` (or `12` for triplets) for 2–4 bar close-up PNGs & tables.
2. **End-to-End Guitar Techniques (`articulate` + `gp_writer`)**:
   - Inspects isolated stems at transcribed windows to detect/merge **Bends, Pre-bends, Bend-Releases, Slides, Hammer-Ons / Pull-Offs, Vibrato, Palm Mutes, and Dead Notes (X)**.
   - 24 ticks/quarter native UTF-8 `.gp` (GPIF) compiler emits **`HopoOrigin / HopoDestination`, Pre-bends, Natural/Pinch/Artificial Harmonics, Triplets (`<PrimaryTuplet>`), 32nd notes, Cross-bar Ties, dynamic per-bar `<Key>` signatures**, and **faithful rests** by default.
3. **Zero-Drop Biomechanical Fretboard Engine (`fingering`)**:
   - **Zero silent note drops**: separates pitch accuracy from fingering ergonomics; reports unplayable beats with concrete tuning/Capo/split suggestions instead of silently deleting notes.
   - **Physical left-hand simulation**: models real **648mm guitar scale fret spacing (mm)**, **4-finger + 5–6 string barre & mini-barre assignment**, **J-Rock high-fret + open-string pedals**, **millisecond hand-shift feasibility**, and **same-string locking** for H/P and shift/legato slides.
4. **J-Rock Smart Harmony Audit (`audit`)**:
   - Evaluates Lead notes against each bar's **local key**, whitelisting legitimate **chromatic passing/neighbor tones, secondary dominants (`V/x`), modal-interchange borrowed chords (`iv`, `bVI`, `bVII`, `bIII`), and chromatic line clichés** while catching `+12 / +19st` distortion harmonic ghosts and truly simultaneous minor-2nd Lead/Rhythm clashes.
5. **Zero-Dependency Expressive Self-Audition (`audition`)**:
   - Pure-NumPy plucked-string synthesizer renders bends/releases/pre-bends, slide-ins, legato H/P soft attacks, palm mutes, dead notes, harmonics, and overdrive — outputting Top-K residual bars, per-beat `missing_in_score` / `extra_or_wrong_in_score` JSON, anti-Goodhart **Missing% / Extra% / Onset F1%** metrics, and Stereo A/B + Sequential MP3 clips.
6. **Configurable Hard Acceptance Gate (`gate`)**:
   - Enforces **P0 blockers** (GPIF XML integrity, zero unplayable voicings, feasible millisecond shifts, valid technique physics, zero unexplained ghosts, zero simultaneous clashes) plus tunable **P1 metrics** (`GateThresholds`, overridable via `--config` / `--warn-only`), producing a deterministic `PASS / FAIL` exit code and bar-by-bar `fix_list`.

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

# ★ Upgrade Any External Draft (Astra / DAW / MIDI / MusicXML / GP5 / GP) with Zero-Drop biomechanical fingering & native UTF-8 .gp
band-tab-ai import "external_draft.mid" --out "./work/song/band_score.json" --solve-fingering --compile-gp "./output/song_playable.gp"
```

*(An optional `band-tab-ai run` command is also included for quick rough multi-track drafts, though the Agent-Native 6-tool loop above is strongly recommended for playable guitar scores.)*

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

15 pure-Python unit tests run in `< 3 seconds` with zero GPU or model downloads (covering native `.gp` techniques/triplets/ties/key-changes, universal MIDI/MusicXML/GP import, HMM modulation tracking, J-Rock chromatic whitelist & harmonic ghost detection, 648mm biomechanical 4-finger/ms-shift solver, split-bend articulation merger, 16th-note zoom microscope, residual diagnostics & `gate`):

```bash
pytest -v
```

---

## 🙏 Acknowledgments & License

Code in this repository is released under the [MIT License](LICENSE). Model checkpoints are downloaded directly from upstream open-source releases via `band-tab-ai setup`; see [NOTICE](NOTICE) for full attributions (`BS-RoFormer-SW`, `CPJKU/beat_this`, `YourMT3+`, `audio-separator`, `PyGuitarPro`).
