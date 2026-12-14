---
name: band-tab-ai
description: "Antigravity Full-Power Profile (Vision + Native Audio): Agent-native J-Pop / J-Rock band score transcription outputting playable native UTF-8 Guitar Pro (.gp) files via inspect -> modular transcription -> audition (residual + audio listening) -> audit -> compile."
---

# Band Tab AI — Antigravity Profile (Vision + Native Audio)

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


## Antigravity Exclusive Advantage (Native Audio Cross-Check) & v0.8.2 Ergonomics
- **Direct Multimodal Audio Listening First**: When verifying dense Guitar Solos, 16th-note syncopations, or `audition/seq_orig_then_synth_B*.mp3` A/B clips, listen directly via your native audio reader (`read_file` on `.mp3`/`.wav`) whenever supported — avoid calling external `gemini-api` CLI unnecessarily.
- **Lead Guitar String Preference**: `band-tab-ai fingering` avoids 5th/6th strings for `lead_guitar` melodies and prefers clear mid/high frets on strings 1–4; avoid chopping sustained lead notes into repeated single 8th notes without genuine pick-attack onsets.
- **Vocal Track Timbre**: For `role="vocal"` tracks, default to concert-pitch **Harmonica (`midi_program=22`)** (or **Alto Sax `65`**) so TuxGuitar / GP7–8 renders clear singing vocal lines without Eb transposition.
- **No Blind Auto-Articulation Spam**: On clean, reverb-heavy, or shoegaze/overdrive tracks, do NOT blindly apply dozens of auto-detected bends/slides/let-ring from `articulate`; trust your direct ear listening (`read_file`) and only keep techniques that are genuinely played.
