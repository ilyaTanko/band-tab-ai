---
name: band-tab-ai
description: "DeepSeek Harness Profile (Vision + Structured JSON Residual Loop + Mirror Ready): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — DeepSeek Harness Profile

> China network tip: set `HF_ENDPOINT=https://hf-mirror.com` before running `band-tab-ai setup`.

## Core Agent-Native Pipeline (v0.8 — 6 Tools + Hard Gate)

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


## DeepSeek Visual + Structured Residual Loop
- Read `microscope_pack/*.png` (full `E2–E5` range + pick-attack onset envelope) together with `bass_roots.txt` and `pure_lead_ridges.txt`.
- Use `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) to objectively detect missed low pedal tones, octave slips, or spurious extra notes without needing audio playback, then verify cyan-box alignment in `audit_overlays/*.png`.
