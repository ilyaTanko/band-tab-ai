---
name: band-tab-ai
description: "DeepSeek Harness Profile (Vision + Structured JSON Residual Loop + Mirror Ready): Transcribe J-Pop / J-Rock audio into playable native UTF-8 Guitar Pro (.gp) band scores using band-tab-ai CLI."
---

# Band Tab AI — DeepSeek Harness Profile

> China network tip: set `HF_ENDPOINT=https://hf-mirror.com` before running `band-tab-ai setup`.

## Core Streamlined Agent-Native Pipeline (v0.9 — 4 Steps + CAGED + Low-FP Gate)

> Philosophy: **Trust the LLM's own multimodal ears & eyes for musical transcription** — let deterministic local tools handle separation, spectrograms/LRC alignment, CAGED biomechanical fingering, native `.gp` compilation, and objective quality gating (zero noisy auto-rewriters!).

1. **Separate Audio & Render Guitar + Vocal CQT Spectrograms (`inspect`)**:
   ```bash
   band-tab-ai inspect "<song.flac>" --work-dir "./work/<song>" --lrc "<song.lrc>"
   ```
   Outputs 6-stem `stems/`, stereo guitar azimuth splits `pan_stems/` (`Hard-L / Center / Hard-R`), `beat_grid.json`, HMM `key_map.json`, Guitar `E2–E5` & Vocal `C3–C6` CQT PNGs, optional bar-aligned `lyrics_bars.txt`, `bass_roots.txt`, `click_check_B1_16.mp3`, and ready-to-import `drums_clean.json`.

2. **Direct Multimodal Transcription — Trust LLM Ears + Vision (`zoom` on demand)**:
   - Inspect `key_map.json`, `bass_roots.txt`, `lyrics_bars.txt` (if provided), and Guitar/Vocal CQT PNGs section by section (`Intro / Verse / Chorus / Solo / Bridge / Outro`).
   - If your harness supports native audio reading (`read_file` on `.mp3`/`.wav`), listen directly to isolated stem clips (and `0.68x` FFmpeg slow-downs for fast riffs/solos) instead of trusting heuristic DSP pitch trackers or external CLIs.
   - For fast 16th-note / triplet solos, use on-demand zoom:
     ```bash
     band-tab-ai zoom "./work/<song>" --bars 59-62 --subdiv 16
     ```
   - Author `band_score.json`: import `drums_clean.json`, lock Bass to `bass_roots.txt`, use concert-pitch **Harmonica (`midi_program=22`)** as the default Vocal track timbre, and write clean, idiomatic Lead & Rhythm guitar (do NOT blindly auto-apply heuristic `articulate` bends/slides — `band-tab-ai articulate` defaults to `--report-only` read-only hints!).

3. **CAGED 5-Box + Zero-Drop Biomechanical TAB Arrangement (`fingering`)**:
   ```bash
   band-tab-ai fingering "./work/<song>/band_score.json" --json
   ```
   Locks guitar melodies into canonical key-aware **4-fret CAGED boxes** (`C/A/G/E/D` shapes) with **zero silent note drops**, avoids strings 5–6 for Lead Guitar (preferring clear strings 1–4 mid/high boxes without mid-phrase fret spikes), enforces 648mm fret geometry, 4-finger/barre chords, millisecond shift feasibility, and same-string H/P & slide locking.

4. **Low-False-Positive Quality Gate, Self-Audition & Native `.gp` Compile (`gate` + `audition` + `compile`)**:
   ```bash
   band-tab-ai gate "./work/<song>/band_score.json" --work-dir "./work/<song>"
   band-tab-ai audition "./work/<song>/band_score.json" --work-dir "./work/<song>" --json
   band-tab-ai compile "./work/<song>/band_score.json" --out "./output/<song>.gp"
   ```
   - `gate` enforces objective **P0 blockers** (valid UTF-8 GPIF XML, zero unplayable voicings, zero impossible ms shifts, valid technique physics, J-Rock smart harmony & zero simultaneous minor-2nd clashes) and **CAGED ergonomics** (`rapid_jump_gt6 <= 2%`, `box_stay >= 85%`), while printing raw CQT slot heuristics as non-blocking `[INFO]` diagnostics (pass `--strict-audio` only if desired).
   - `compile` exports native UTF-8 `.gp` ready for Guitar Pro 7/8 & TuxGuitar.


## DeepSeek Visual + Structured Residual Loop
- Read `microscope_pack/*.png` (full `E2–E5` range + pick-attack onset envelope) together with `bass_roots.txt` and `pure_lead_ridges.txt`.
- Use `band-tab-ai audition --json` (`bar_diagnostics.missing_in_score` and `bar_diagnostics.extra_or_wrong_in_score`) to objectively detect missed low pedal tones, octave slips, or spurious extra notes without needing audio playback, then verify cyan-box alignment in `audit_overlays/*.png`.
