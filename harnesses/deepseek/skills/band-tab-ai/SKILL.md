---
name: band-tab-ai
description: "DeepSeek Harness Profile (Vision + Structured JSON Residual Loop + Mirror Ready): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — DeepSeek Harness Profile

> China network tip: set `HF_ENDPOINT=https://hf-mirror.com` before running `band-tab-ai setup`.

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


## DeepSeek Visual + Structured Residual Loop
- Read `microscope_pack/*.png` (full `E2–E5` range + pick-attack onset envelope) together with `bass_roots.txt` and `pure_lead_ridges.txt`.
- Use `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) to objectively detect missed low pedal tones, octave slips, or spurious extra notes without needing audio playback, then verify cyan-box alignment in `audit_overlays/*.png`.
