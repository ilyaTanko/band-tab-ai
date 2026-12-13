---
name: band-tab-ai
description: "Claude Code Profile (Vision + Structured JSON Residual Loop): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — Claude Code Profile

## Core Agent-Native Pipeline (4 Steps)

1. **Two-stage separation + 3-channel full-range (`E2–E5`) microscope + clean Drums**:
   ```bash
   band-tab-ai inspect "<song.flac>" --work-dir "./work/<song>"
   ```
   Outputs `microscope_pack/` (full-range `E2–E5` pure-lead PNGs + pick-attack onset envelope + `bass_roots.txt` + `pure_lead_ridges.txt`), `microscope_manifest.json` (`pan_profile` & `stem_presence`), and ready-to-import `drums_clean.json`.

2. **Modular Guitar Transcription (`band_score.json`)**:
   - Inspect `bass_roots.txt`, `pure_lead_ridges.txt`, and key section PNGs (`Intro / Verse / Pre-Chorus / Chorus / Solo / Bridge / Outro`) using your image-reading tool.
   - Focus musical reasoning on **Lead Guitar** (explicit ergonomic `(string, fret)` in 4–5 fret boxes, `max_span <= 4f`, `jump>6f < 1%`, preserving 8th-note pick attacks & low pedal tones below `G3`) and **Rhythm Guitar** (chords locked to `bass_roots.txt`, avoiding low-mid minor-2nd clashes like `B3` vs `C4`).
   - Lock **Electric Bass** roots to `bass_roots.txt` synced to Kick drum; import `drums_clean.json` directly; add Keyboard/Synth Pad **only** in bars where `stem_presence` confirms real energy.

3. **Self-Audition Residual Critique & Hard-Gate Audit (BEFORE Delivering)**:
   ```bash
   band-tab-ai audition "./work/<song>/band_score.json" --work-dir "./work/<song>" --json
   band-tab-ai compile "./work/<song>/band_score.json" --out "./output/<song>.gp"
   band-tab-ai audit "./work/<song>/band_score.json" --work-dir "./work/<song>" --key C --mode major --gp "./output/<song>.gp"
   ```
   - Review `audition_report.json` (`top_mismatch_windows` + `bar_diagnostics` listing exact per-beat `missing_in_score` & `extra_or_wrong_in_score` notes) and `audition/residual_overview.png`, fix weak bars, and re-run.
   - Pass all 4 hard gates: **Diatonic purity** (only bass-verified borrowed chords), **Zero unintended half-step clashes**, **Ergonomics (`max_span <= 4f`)**, and **Cyan-Box CQT visual overlay (`audit_overlays/*.png`, target `>= 85%`)** + `.gp` XML check.

4. **Deliver**: Share the native UTF-8 `.gp` (Guitar Pro 7/8 & TuxGuitar ready), key/BPM/track summary, audit metrics, and 3 key spot-check bars.


## Claude Code Self-Correction Loop (No Audio Input Needed)
- Use your `Read` tool on `microscope_pack/*.png`, `audition/residual_overview.png`, and `audit_overlays/*.png` to visually inspect spectrograms and cyan note boxes.
- Because Claude Code does not listen to MP3 directly, rely on `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) + `band-tab-ai audit` to catch missed notes, wrong octaves, and out-of-key ghosts automatically before handing the `.gp` to the user.
