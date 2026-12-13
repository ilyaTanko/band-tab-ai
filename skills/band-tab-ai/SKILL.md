---
name: band-tab-ai
description: "Agent-native, playability-first J-Pop / J-Rock band score transcription workflow outputting native UTF-8 Guitar Pro (.gp) files. Combines two-stage separation (6-stem BS-RoFormer-SW + stereo guitar azimuth pan masking), full-guitar-range (E2-E5) Pure-Center Lead CQT spectrograms with pick-attack onset envelopes, isolated-stem YourMT3+ transcription, diatonic/clash audits, and cyan-box CQT visual overlay verification."
---

# Band Tab AI — Agent-Native Band Score & Guitar Tab Workflow

Use this skill to transcribe full-band J-Pop / J-Rock songs into **actually playable, native UTF-8 `.gp`** (Guitar Pro 7/8 & TuxGuitar compatible, zero CJK garbling) scores.

## Prerequisites

Install the package and download upstream model weights (~1.34 GB, one-time):

```bash
band-tab-ai setup
```

> Environment variables (all optional):
> - `BAND_TAB_AI_MODELS_DIR`: custom model cache directory (defaults to `./models` or `~/.cache/band-tab-ai/models`)
> - `HF_ENDPOINT`: mirror URL for HuggingFace downloads if needed
> - `GEMINI_API_CLI`: optional path to `gemini-api` CLI for short-clip native audio verification

---

## Mode B (Recommended): Two-Stage Separation + Agent Spectrogram-Guided Precision Transcription

Use Mode B whenever the user wants a **human-playable, melodically accurate guitar & full-band `.gp` score** rather than noisy raw MIDI-to-tab output.

### Step 1 — Run Two-Stage Separation & Pure-Lead Microscope

```bash
band-tab-ai inspect "<path/to/song.flac>" --work-dir "./work/<song_name>"
```

This single command automatically:
1. Resamples Hi-Res audio (`96/192 kHz`) to `44.1 kHz 24-bit WAV`.
2. Runs **6-stem `BS-Roformer-SW`** (`guitar / bass / drums / vocals / piano / other`) + **`beat_this`** variable-meter downbeat tracking.
3. Scans **`piano.wav` & `other.wav`** RMS across 8-bar windows so you only add Keyboard/Synth Pad tracks where they genuinely exist.
4. Performs **second-stage stereo azimuth separation** on `guitar.wav` (`guitar_hard_L.wav`, `guitar_center.wav`, `guitar_hard_R.wav`).
5. Renders **full-guitar-range (`E2=40` – `E5=76`) Pure-Center Lead CQT spectrograms** (`max(0, CQT(Center) - 0.45*avg(L,R))`, 36 bins/oct) paired with a **Pick-Attack Onset Envelope**, plus `bass_roots.txt` and `pure_lead_ridges.txt`.

> Never crop spectrograms above `G3 (55)` — low guitar pedal tones (`C3–G3`) and continuous 8th-note attacks live right below `G3`!

### Step 2 — Visually Inspect & Cross-Check Every Instrument

1. Read `microscope_pack/bass_roots.txt` and `microscope_pack/pure_lead_ridges.txt`, and visually inspect key section PNGs (`Intro`, `Verse`, `Pre-Chorus`, `Chorus`, `Solo`, `Bridge`, `Outro`).
2. Cross-check ambiguous Lead sections and extract exact Drums / Bass / Synth notes by running `YourMT3+` directly on the **isolated stems** (`pan_stems/guitar_center.wav`, `stems/drums.wav`, `stems/bass.wav`, `stems/other.wav`), plus optional short-clip audio listening (`8–25s`) if an audio LLM is available.
3. Author a clean structured `band_score.json` (using `band_tab_ai.schema.BandScore`):
   - **Lead Guitar**: explicit comfortable `(string, fret)` inside a 4-5 fret box (`max_span <= 4`, `jump>6f < 1%`), matching exact 8th-note pick attacks and any low pedal tones.
   - **Rhythm Guitar**: idiomatic power/triad/open voicings (`span <= 3f`), palm muting in verses, crisp brush directions, avoiding low-mid minor-2nd clashes against Lead (e.g., prefer clean `C / C5` over distorted `Cmaj7` when Lead emphasizes `C4`).
   - **Electric Bass**: lock roots to `bass_roots.txt` (immune to neural dropout on loud sections), sync groove to Kick drum, include authentic passing notes at chord transitions.
   - **Drums**: quantize & deduplicate isolated `drums.wav` hits on a 16th-note grid using standard GP7 drum MIDI numbers (`36/38/42/46/49/51` and toms).
   - **Keyboard / Synth Pad**: include **only** in bars where `stem_presence` confirms real energy.

### Step 3 — Compile Native `.gp` & Run Hard-Gate Audit

```bash
band-tab-ai compile "./work/<song_name>/band_score.json" --out "./output/<song_name>.gp"
band-tab-ai audit "./work/<song_name>/band_score.json" \
  --work-dir "./work/<song_name>" \
  --key C --mode major \
  --gp "./output/<song_name>.gp"
```

Verify all 4 hard gates before delivering:
1. **Diatonic Audit**: eliminate stray harmonic overtone notes (`#4`, `#1`); keep only verified borrowed chords confirmed by `bass_roots.txt`.
2. **Half-Step Clash Audit**: verify zero unintended low-mid `B3 vs C4` / `E vs F` mud between Rhythm and Lead.
3. **Ergonomics**: `max_span <= 4f`, `wide_span_gt4_pct == 0.0%`, `big_jump_gt6_pct < 1.0%`.
4. **Lead-Only Visual Overlay**: inspect `audit_overlays/*.png` to verify cyan note boxes sit dead-center on the orange melody blocks (target exact-pitch hit ratio `>= 85%`) and confirm `.gp` XML validation passes.

---

## Mode A: Fast Automated GPU CLI (Full-Band Draft)

```bash
band-tab-ai run "<path/to/song.mp3>" --out "./output/<song_name>.gp" --title "<Title>" --artist "<Artist>"
```

Re-solve and recompile edited JSON in `< 1s`:

```bash
band-tab-ai recompile "./work/<song_name>/band_score.json" --out "./output/<song_name>_edited.gp"
```
