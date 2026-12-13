---
name: band-tab-ai
description: "Agent-native J-Pop / J-Rock band score transcription engine outputting playable native UTF-8 Guitar Pro (.gp) files. Uses two-stage separation (6-stem BS-RoFormer-SW + stereo guitar azimuth split), 3-channel full-range (E2-E5) Pure-Lead CQT microscope with pick-attack onset envelopes, auto-extracted clean Drums, zero-dependency self-audition synthesis with bar-level spectral residual ranking (`audition`), and diatonic/clash/cyan-box hard-gate verification (`audit`)."
---

# Band Tab AI — Agent-Native Band Score & Guitar Tab Workflow

Use this skill to transcribe J-Pop / J-Rock songs into **genuinely playable, native UTF-8 `.gp`** (Guitar Pro 7/8 & TuxGuitar compatible, zero CJK garbling) band scores.

> **Core Philosophy**: End-to-end automated MIDI-to-tab models suffer from distortion overtone hallucinations and unplayable fingerings. Instead, **`band-tab-ai` acts as the AI Agent's eyes, ears, and rhythm section** — automating separation, beat tracking, drum transcription, bass root locking, and self-audition residual detection so the Agent focuses 100% of its musical reasoning on Lead & Rhythm Guitar.

## Prerequisites

```bash
band-tab-ai setup   # Downloads BS-RoFormer-SW, beat_this, YourMT3+ (~1.34 GB) once
```

---

## Standard 4-Step Agent Precision Workflow

### Step 1 — Two-Stage Separation, 3-Channel Microscope & Clean Drums

```bash
band-tab-ai inspect "<path/to/song.flac>" --work-dir "./work/<song_name>"
```

Automatically performs:
1. Hi-Res audio normalization (`44.1 kHz 24-bit WAV`).
2. **6-stem `BS-RoFormer-SW`** (`guitar / bass / drums / vocals / piano / other`) + **`beat_this`** variable-meter bar grid + **`piano.wav` / `other.wav` presence scan** (never hallucinate absent keyboards).
3. **Second-stage stereo guitar azimuth separation** (`guitar_hard_L`, `guitar_center`, `guitar_hard_R`) + per-8-bar pan profiler (auto-switches between single tall Center view and **3-panel L / C / R view** for dual-guitar counterpoint mixes!).
4. **Full-guitar-range (`E2–E5`, 36 bins/oct)** subtracted Pure-Lead CQT PNGs + **Pick-Attack Onset Envelope** + `bass_roots.txt` + `pure_lead_ridges.txt`.
5. **Ready-to-import `drums_clean.json`** directly from isolated `drums.wav` (quantized 16th-note GP7 drum hits).

### Step 2 — Modular Guitar Transcription (Focus Brainpower on Lead & Rhythm!)

1. Read `microscope_pack/bass_roots.txt`, `microscope_pack/pure_lead_ridges.txt`, and `microscope_manifest.json` (`pan_profile` + `stem_presence`), and visually inspect key section PNGs (`Intro`, `Verse`, `Pre-Chorus`, `Chorus`, `Solo`, `Bridge`, `Outro`).
2. For ambiguous passages (e.g., dense Guitar Solo or fast 8th-note pedal riffs), optionally cross-check with `YourMT3+` on the isolated `pan_stems/guitar_center.wav` (or L/R dominant stem) and short `8–20s` audio clips via an audio LLM.
3. Author `./work/<song_name>/band_score.json`:
   - **Lead Guitar**: transcribe modularly (nail the core Intro / Verse / Pre-Chorus / Chorus / Solo hooks first, then adapt repeat tails); lock explicit `(string, fret)` inside comfortable 4–5 fret boxes (`max_span <= 4f`, `jump>6f < 1%`), matching exact 8th-note pick attacks and low pedal tones visible below `G3`.
   - **Rhythm Guitar**: lock chord roots to `bass_roots.txt`; use idiomatic power/triad/open voicings (`span <= 3f`), palm muting in verses, and avoid low-mid minor-2nd clashes against Lead (prefer `C/C5` over distorted `Cmaj7` when Lead emphasizes `C4`).
   - **Electric Bass**: lock roots to `bass_roots.txt` + sync groove to Kick drum + add passing notes at chord transitions.
   - **Drums**: directly import `drums_clean.json` from Step 1!
   - **Keyboard / Synth Pad**: include **only** in bars where `stem_presence` confirms real energy.

### Step 3 — Self-Audition Residual Loop & Hard-Gate Audit (BEFORE Delivering!)

```bash
# 1. Synthesize score & automatically find Top-K highest-mismatch bars!
band-tab-ai audition "./work/<song_name>/band_score.json" --work-dir "./work/<song_name>"

# 2. Compile native UTF-8 .gp & run diatonic / clash / cyan-box CQT audit
band-tab-ai compile "./work/<song_name>/band_score.json" --out "./output/<song_name>.gp"
band-tab-ai audit "./work/<song_name>/band_score.json" \
  --work-dir "./work/<song_name>" \
  --key C --mode major \
  --gp "./output/<song_name>.gp"
```

**Mandatory self-critique checklist before handing the `.gp` to the user**:
1. Inspect `audition/residual_overview.png` and review the **Top-K mismatch windows** (optionally feed `audition/seq_orig_then_synth_B*.mp3` to an audio LLM so you literally hear differences between the original guitar and your tab and fix them first!).
2. **Diatonic Audit**: eliminate stray harmonic overtone notes (`#4`, `#1`); keep only verified borrowed chords confirmed by `bass_roots.txt`.
3. **Half-Step Clash Audit**: verify zero unintended low-mid `B3 vs C4` / `E vs F` mud between Rhythm and Lead.
4. **Cyan-Box Visual Overlay & XML Check**: inspect `audit_overlays/*.png` (target Lead exact-pitch hit `>= 85%`), confirm `max_span <= 4f` & `jump>6f < 1%`, and confirm `.gp` XML passes validation.

### Step 4 — Deliver & Highlight 3 Key Spot-Check Bars

When delivering the `.gp` file, give the user:
- Clickable `.gp` path + track/key/BPM summary
- Quality gate results (diatonic audit, Lead exact-pitch CQT %, residual overview)
- **3 specific bars/sections** (e.g., Intro hook, Chorus 1, Guitar Solo) for quick 30-second play-along spot checking.
