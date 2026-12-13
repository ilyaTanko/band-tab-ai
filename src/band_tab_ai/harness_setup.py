"""
Multi-Harness Adapter Installer (`band-tab-ai init-harness`):
Installs tailored Agent Skill / instruction packs for:
- antigravity  (Vision + Native Audio Gemini short-clip critique)
- claude-code  (CLAUDE.md + .claude/skills/band-tab-ai/SKILL.md — Vision + JSON Residual Loop)
- codex        (AGENTS.md + .agents/skills/band-tab-ai/SKILL.md — Vision + JSON Residual Loop)
- deepseek     (AGENTS.md + skills/band-tab-ai/SKILL.md — Vision + JSON Residual Loop + Mirror tips)
"""
from __future__ import annotations

from pathlib import Path

SUPPORTED_HARNESSES = ("antigravity", "claude-code", "codex", "deepseek")

_CORE_WORKFLOW = """## Core Agent-Native Pipeline (v0.8 — 6 Tools + Hard Gate)

1. **Two-stage separation + Dynamic Pan/Key-Map + Bleed/Diff/Click Scan + Clean Drums (`inspect`)**:
   ```bash
   band-tab-ai inspect "<song.flac>" --work-dir "./work/<song>"
   ```
   Outputs `microscope_pack/` (full-range `E2–E5` CQT + continuous F0 contour + pick-attack flux + `bass_roots.txt` + `pure_lead_ridges.txt` + `click_check_B1_16.mp3`), `key_map.json` (HMM modulation tracker), `microscope_manifest.json` (`recommended_lead_channel`, `tuning_recommendation`, `vocal_bleed_bars`, `section_differences`, `stem_presence`), and ready-to-import `drums_clean.json`.

2. **Section-by-Section Guitar Transcription + On-Demand 16th-Note `zoom`**:
   - Inspect `key_map.json`, `bass_roots.txt`, `pure_lead_ridges.txt`, and section PNGs (`Intro / Verse / Pre-Chorus / Chorus / Solo / Bridge / Outro`) using your image-reading tool. Never blindly copy-paste repeated sections flagged in `section_differences`, and watch for `[!VB]` vocal-bleed warnings.
   - For fast 16th/triplet solos, chromatic passing runs, or subtle bends, run:
     ```bash
     band-tab-ai zoom "./work/<song>" --bars 59-62 --subdiv 16
     ```
   - Author `band_score.json` (include `key_map` and `lead_channel`, import `drums_clean.json`, lock Bass to `bass_roots.txt`, and focus musical reasoning on Lead & Rhythm Guitar).

3. **Acoustic Expressive Articulation (`articulate`)**:
   ```bash
   band-tab-ai articulate "./work/<song>/band_score.json" --work-dir "./work/<song>" --json
   ```
   Inspects isolated stems at transcribed windows to detect/merge **Bends / Pre-Bends / Releases, Slides, Hammer-On / Pull-Off, Vibrato, Palm Mute & Dead Notes (X)**.

4. **Zero-Drop Biomechanical Fingering (`fingering`)**:
   ```bash
   band-tab-ai fingering "./work/<song>/band_score.json" --json
   ```
   Assigns playable `(string, fret)` with **zero silent note drops**, modeling 648mm fret geometry, 4-finger + 5–6 string barre chords, high-fret + open-string pedals, millisecond hand-shift speed feasibility, and same-string H/P & slide locking.

5. **Self-Audition Residual Loop, J-Rock Smart Audit & Hard Acceptance Gate (`audition` + `audit` + `gate`)**:
   ```bash
   band-tab-ai audition "./work/<song>/band_score.json" --work-dir "./work/<song>" --json
   band-tab-ai audit "./work/<song>/band_score.json" --work-dir "./work/<song>"
   band-tab-ai gate "./work/<song>/band_score.json" --work-dir "./work/<song>" --json
   ```
   - `audit` uses local `key_map` + J-Rock chromatic whitelist (passing tones, secondary dominants, borrowed chords, line clichés) while catching `+12/+19st` distortion harmonic ghosts.
   - `gate` verifies P0 blockers (XML, zero unplayable voicings, feasible ms hand shifts, technique physics, zero unexplained ghosts, zero simultaneous minor-2nd clashes) and tunable P1 metrics (`--config gate_config.json`), returning a bar-by-bar `fix_list` until `PASS`.

6. **Compile & Deliver (`compile`)**:
   ```bash
   band-tab-ai compile "./work/<song>/band_score.json" --out "./output/<song>.gp"
   ```
   Share the native UTF-8 `.gp` (Guitar Pro 7/8 & TuxGuitar ready, supporting triplets, 32nds, cross-bar ties, H/P, pre-bends, harmonics, faithful rests & per-bar key changes), gate summary, and 3 spot-check bars.
"""


def get_harness_files(harness: str) -> dict[str, str]:
    h = harness.strip().lower()
    if h == "antigravity":
        return {
            "skills/band-tab-ai/SKILL.md": f"""---
name: band-tab-ai
description: "Antigravity Full-Power Profile (Vision + Native Audio): Agent-native J-Pop / J-Rock band score transcription outputting playable native UTF-8 Guitar Pro (.gp) files via inspect -> modular transcription -> audition (residual + audio listening) -> audit -> compile."
---

# Band Tab AI — Antigravity Profile (Vision + Native Audio)

{_CORE_WORKFLOW}

## Antigravity Exclusive Advantage (Native Audio Cross-Check)
- For dense Guitar Solos or ambiguous 8th-note pedal passages, slice `8–20s` clips of isolated `stems/guitar.wav` or `audition/seq_orig_then_synth_B*.mp3` and cross-check directly with `gemini-api analyze -m gemini-4-hydrogen` (or your native audio tool) before finalizing the `.gp`.
"""
        }

    if h == "claude-code":
        skill_md = f"""---
name: band-tab-ai
description: "Claude Code Profile (Vision + Structured JSON Residual Loop): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — Claude Code Profile

{_CORE_WORKFLOW}

## Claude Code Self-Correction Loop (No Audio Input Needed)
- Use your `Read` tool on `microscope_pack/*.png`, `audition/residual_overview.png`, and `audit_overlays/*.png` to visually inspect spectrograms and cyan note boxes.
- Because Claude Code does not listen to MP3 directly, rely on `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) + `band-tab-ai audit` to catch missed notes, wrong octaves, and out-of-key ghosts automatically before handing the `.gp` to the user.
"""
        claude_md = """# band-tab-ai (Claude Code Instructions)

When asked to transcribe a song into Guitar Pro (`.gp`) tabs, follow `.claude/skills/band-tab-ai/SKILL.md`.
Always use the Agent-Native 4-step loop:
`band-tab-ai inspect` -> inspect E2-E5 CQT PNGs & author `band_score.json` -> `band-tab-ai audition --json` (fix `missing_in_score` / `extra_or_wrong_in_score`) -> `band-tab-ai audit` & `band-tab-ai compile`.
"""
        return {
            "CLAUDE.md": claude_md,
            ".claude/skills/band-tab-ai/SKILL.md": skill_md,
        }

    if h == "codex":
        skill_md = f"""---
name: band-tab-ai
description: "OpenAI Codex Profile (Vision + Structured JSON Residual Loop): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — OpenAI Codex Profile

{_CORE_WORKFLOW}

## Codex Self-Correction Loop (Vision + JSON Diagnostics)
- Inspect `microscope_pack/*.png` and `audit_overlays/*.png` visually to align Lead Guitar melodies to the glowing CQT blocks and pick-attack onsets.
- Run `band-tab-ai audition --json` and iterate on `bar_diagnostics` (`missing_in_score` / `extra_or_wrong_in_score`) until high-residual bars are resolved, then compile native UTF-8 `.gp`.
"""
        agents_md = """# band-tab-ai (Codex Agent Instructions)

For music / guitar tab transcription tasks, read and follow `.agents/skills/band-tab-ai/SKILL.md`.
Use the Agent-Native loop: `band-tab-ai inspect` -> visual CQT transcription -> `band-tab-ai audition --json` -> `band-tab-ai audit` -> `band-tab-ai compile`.
"""
        return {
            "AGENTS.md": agents_md,
            ".agents/skills/band-tab-ai/SKILL.md": skill_md,
        }

    if h == "deepseek":
        skill_md = f"""---
name: band-tab-ai
description: "DeepSeek Harness Profile (Vision + Structured JSON Residual Loop + Mirror Ready): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — DeepSeek Harness Profile

> China network tip: set `HF_ENDPOINT=https://hf-mirror.com` before running `band-tab-ai setup`.

{_CORE_WORKFLOW}

## DeepSeek Visual + Structured Residual Loop
- Read `microscope_pack/*.png` (full `E2–E5` range + pick-attack onset envelope) together with `bass_roots.txt` and `pure_lead_ridges.txt`.
- Use `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) to objectively detect missed low pedal tones, octave slips, or spurious extra notes without needing audio playback, then verify cyan-box alignment in `audit_overlays/*.png`.
"""
        agents_md = """# band-tab-ai (DeepSeek Harness Instructions)

When transcribing songs into playable Guitar Pro (`.gp`) scores, follow `skills/band-tab-ai/SKILL.md`.
Workflow: `band-tab-ai inspect` -> inspect full-range CQT PNGs & author `band_score.json` -> `band-tab-ai audition --json` -> `band-tab-ai audit` -> `band-tab-ai compile`.
"""
        return {
            "AGENTS.md": agents_md,
            "skills/band-tab-ai/SKILL.md": skill_md,
        }

    raise ValueError(f"Unsupported harness '{harness}'. Choose one of: {', '.join(SUPPORTED_HARNESSES)}")


def install_harness_pack(harness: str, target_dir: str | Path) -> list[Path]:
    root = Path(target_dir).resolve()
    files = get_harness_files(harness)
    written: list[Path] = []
    for rel, content in files.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        written.append(dest)
    return written
