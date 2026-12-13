"""
V0.8 J-Rock Harmony, Dynamic Modulation (HMM Key-Map) & Chromatic Whitelist Engine:
- Estimates bar-aligned local keys with a Viterbi HMM that models real J-Rock modulations
  (+1st/+2st chorus lifts, relative/parallel major-minor, fifth shifts) while ignoring
  1-bar borrowed chords.
- Classifies every non-diatonic Lead note into legitimate J-Rock musical idioms
  (passing/neighbor tone, chromatic line cliché, secondary dominant V/x, modal-interchange
  borrowed chord, explicit Agent annotation) vs high-risk distortion harmonic ghosts
  (+12st / +19st overtones) & unexplained out-of-key errors.
- Provides GPIF key-signature mapping and pre-transcription tuning/capo hints.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .schema import (
    BandScore,
    BeatGrid,
    KeySegment,
    NAMED_GUITAR_TUNINGS,
    NoteEvent,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
MINOR_INTERVALS = {0, 2, 3, 5, 7, 8, 10}

# Temperley / Krumhansl-Kessler hybrid key templates (rotated across 12 pitch classes)
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_MAJOR_PROFILE /= np.linalg.norm(_MAJOR_PROFILE)
_MINOR_PROFILE /= np.linalg.norm(_MINOR_PROFILE)

# 24 states: 0..11 = Major (C..B), 12..23 = Minor (C..B)
_KEY_TEMPLATES = np.zeros((24, 12), dtype=np.float64)
for _r in range(12):
    _KEY_TEMPLATES[_r] = np.roll(_MAJOR_PROFILE, _r)
    _KEY_TEMPLATES[12 + _r] = np.roll(_MINOR_PROFILE, _r)

# Circle-of-fifths accidental count for GPIF <Key><AccidentalCount>
_MAJOR_ACCIDENTALS = {
    0: 0,   # C
    7: 1,   # G
    2: 2,   # D
    9: 3,   # A
    4: 4,   # E
    11: 5,  # B
    6: 6,   # F#
    1: -5,  # Db
    8: -4,  # Ab
    3: -3,  # Eb
    10: -2, # Bb
    5: -1,  # F
}


def normalize_root_pc(key_root: str) -> int:
    norm = (
        key_root.strip()
        .upper()
        .replace("DB", "C#")
        .replace("EB", "D#")
        .replace("GB", "F#")
        .replace("AB", "G#")
        .replace("BB", "A#")
    )
    return NOTE_NAMES.index(norm) if norm in NOTE_NAMES else 0


def scale_pitch_classes(key_root: str = "C", mode: str = "major") -> set[int]:
    root_pc = normalize_root_pc(key_root)
    intervals = MINOR_INTERVALS if mode.lower().startswith("min") else MAJOR_INTERVALS
    return {(root_pc + i) % 12 for i in intervals}


def key_to_gpif_signature(key_root: str = "C", mode: str = "major") -> tuple[int, str]:
    """Return (AccidentalCount, Mode) for GPIF <MasterBar><Key>."""
    root_pc = normalize_root_pc(key_root)
    is_minor = mode.lower().startswith("min")
    rel_major_pc = (root_pc + 3) % 12 if is_minor else root_pc
    acc = _MAJOR_ACCIDENTALS.get(rel_major_pc, 0)
    return acc, ("Minor" if is_minor else "Major")


def key_for_bar(
    bar_num: int,
    key_map: list[KeySegment] | None,
    fallback_root: str = "C",
    fallback_mode: str = "major",
) -> tuple[str, str]:
    if key_map:
        for seg in key_map:
            if seg.start_bar <= bar_num <= seg.end_bar:
                return seg.key_root, seg.mode
        # Nearest segment fallback
        nearest = min(key_map, key=lambda s: min(abs(bar_num - s.start_bar), abs(bar_num - s.end_bar)))
        return nearest.key_root, nearest.mode
    return fallback_root, fallback_mode


def _state_to_key(state: int) -> tuple[str, str]:
    if state < 12:
        return NOTE_NAMES[state], "major"
    return NOTE_NAMES[state - 12], "minor"


def _build_jrock_transition_penalty() -> np.ndarray:
    """
    24x24 transition penalty matrix calibrated to [0, 1] cosine-similarity emission scale.
    Blocks 1-bar borrowed-chord flips (which only gain ~0.20 for 1 bar) while cleanly tracking
    genuine >=4-bar J-Rock modulations (+1st, +2st, relative/parallel major-minor, ±5th).
    """
    pen = np.full((24, 24), 0.95, dtype=np.float64)
    for i in range(24):
        pen[i, i] = 0.0
        r_i, m_i = i % 12, i // 12
        for j in range(24):
            if i == j:
                continue
            r_j, m_j = j % 12, j // 12
            diff = (r_j - r_i) % 12
            if m_i == m_j:
                if diff in (1, 2):       # Classic J-Rock final-chorus +1st / +2st modulation
                    pen[i, j] = 0.55
                elif diff in (5, 7):     # Subdominant / Dominant modulation
                    pen[i, j] = 0.60
                elif diff in (10, 11):   # Step-down modulation
                    pen[i, j] = 0.65
            else:
                if r_i == r_j:           # Parallel Major <-> Minor
                    pen[i, j] = 0.50
                elif (m_i == 0 and (r_i + 9) % 12 == r_j) or (m_i == 1 and (r_i + 3) % 12 == r_j):
                    pen[i, j] = 0.48     # Relative Major <-> Minor
    return pen


def estimate_key_map_from_chroma(
    bar_chromas: np.ndarray,
    min_segment_bars: int = 4,
    modulation_penalty_scale: float = 1.0,
) -> list[KeySegment]:
    """
    Estimate dynamic per-section key map via Viterbi HMM over per-bar 12-bin chroma vectors.
    `bar_chromas` has shape [n_bars, 12].
    """
    n_bars = int(bar_chromas.shape[0])
    if n_bars == 0:
        return [KeySegment(start_bar=1, end_bar=1, key_root="C", mode="major", confidence=0.0)]

    # Smooth chroma slightly over a 3-bar local window to stabilize against passing/borrowed chords
    smoothed = np.zeros_like(bar_chromas, dtype=np.float64)
    for i in range(n_bars):
        lo = max(0, i - 1)
        hi = min(n_bars, i + 2)
        v = np.mean(bar_chromas[lo:hi], axis=0)
        nrm = float(np.linalg.norm(v))
        smoothed[i] = v / nrm if nrm > 1e-8 else np.zeros(12, dtype=np.float64)

    # Emission score = cosine similarity with each of the 24 key templates
    em = smoothed @ _KEY_TEMPLATES.T  # [n_bars, 24]
    trans_pen = _build_jrock_transition_penalty() * float(modulation_penalty_scale)

    dp = np.zeros((n_bars, 24), dtype=np.float64)
    back = np.zeros((n_bars, 24), dtype=np.int32)
    dp[0] = em[0]

    for t in range(1, n_bars):
        # If bar is nearly silent, strongly prefer staying in previous key
        is_quiet = float(np.linalg.norm(bar_chromas[t])) < 1e-4
        step_pen = trans_pen * (3.0 if is_quiet else 1.0)
        scores = dp[t - 1][:, None] - step_pen + em[t][None, :]
        back[t] = np.argmax(scores, axis=0)
        dp[t] = scores[back[t], np.arange(24)]

    states = [0] * n_bars
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(n_bars - 2, -1, -1):
        states[t] = int(back[t + 1, states[t + 1]])

    # Collapse contiguous runs and absorb tiny (< min_segment_bars) blips into neighbors
    runs: list[list[int]] = []
    for idx, st in enumerate(states):
        if runs and runs[-1][2] == st:
            runs[-1][1] = idx + 1
        else:
            runs.append([idx + 1, idx + 1, st])

    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, (b0, b1, _st) in enumerate(runs):
            if (b1 - b0 + 1) < min_segment_bars:
                # Merge into longer adjacent run
                if i == 0:
                    runs[1][0] = b0
                elif i == len(runs) - 1:
                    runs[i - 1][1] = b1
                else:
                    left_len = runs[i - 1][1] - runs[i - 1][0] + 1
                    right_len = runs[i + 1][1] - runs[i + 1][0] + 1
                    if left_len >= right_len:
                        runs[i - 1][1] = b1
                    else:
                        runs[i + 1][0] = b0
                runs.pop(i)
                # Merge newly adjacent identical states
                merged: list[list[int]] = []
                for r in runs:
                    if merged and merged[-1][2] == r[2]:
                        merged[-1][1] = r[1]
                    else:
                        merged.append(r)
                runs = merged
                changed = True
                break

    segments: list[KeySegment] = []
    for b0, b1, st in runs:
        root, mode = _state_to_key(st)
        seg_em = em[b0 - 1 : b1, st]
        conf = float(np.clip(np.mean(seg_em), 0.0, 1.0)) if len(seg_em) else 0.0
        segments.append(
            KeySegment(
                start_bar=b0,
                end_bar=b1,
                key_root=root,
                mode=mode,  # type: ignore[arg-type]
                confidence=round(conf, 3),
            )
        )
    return segments


def estimate_key_map_from_audio(
    guitar_wav: str | Path,
    grid: BeatGrid,
    bass_wav: str | Path | None = None,
    min_segment_bars: int = 4,
) -> list[KeySegment]:
    """Compute bar-level chroma from isolated guitar + bass stems and run HMM key tracking."""
    yg, sr = sf.read(str(guitar_wav), always_2d=True)
    mono_g = np.mean(yg, axis=1).astype(np.float32)
    hop = 512
    Cg = librosa.feature.chroma_cqt(y=mono_g, sr=sr, hop_length=hop, fmin=float(librosa.midi_to_hz(40)), n_octaves=4)
    tg = librosa.frames_to_time(np.arange(Cg.shape[1]), sr=sr, hop_length=hop)

    Cb = None
    tb = None
    if bass_wav and Path(bass_wav).exists():
        yb, srb = sf.read(str(bass_wav), always_2d=True)
        mono_b = np.mean(yb, axis=1).astype(np.float32)
        Cb = librosa.feature.chroma_cqt(y=mono_b, sr=srb, hop_length=hop, fmin=float(librosa.midi_to_hz(28)), n_octaves=3)
        tb = librosa.frames_to_time(np.arange(Cb.shape[1]), sr=srb, hop_length=hop)

    n_bars = len(grid.bars)
    bar_chromas = np.zeros((n_bars, 12), dtype=np.float64)
    for i, bm in enumerate(grid.bars):
        ig = np.where((tg >= bm.start_sec) & (tg < bm.end_sec))[0]
        vg = np.mean(Cg[:, ig], axis=1) if len(ig) else np.zeros(12)
        if Cb is not None and tb is not None:
            ib = np.where((tb >= bm.start_sec) & (tb < bm.end_sec))[0]
            vb = np.mean(Cb[:, ib], axis=1) if len(ib) else np.zeros(12)
            # Weight bass strongly (1.5x) so root motion anchors the true key!
            bar_chromas[i] = vg + 1.5 * vb
        else:
            bar_chromas[i] = vg

    return estimate_key_map_from_chroma(bar_chromas, min_segment_bars=min_segment_bars)


def recommend_tuning_and_capo_from_pitches(
    guitar_pitches: list[int],
    key_segments: list[KeySegment] | None = None,
) -> dict:
    """
    Pre-transcription recommendation in `inspect`: scores Standard, Eb, Drop D, Drop Db
    plus Capo 0..7 against detected guitar pitch distribution & primary key.
    """
    if not guitar_pitches:
        return {
            "recommended_tuning": "standard",
            "recommended_capo": 0,
            "lowest_midi": None,
            "candidates": [],
        }

    min_p = min(guitar_pitches)
    n_total = len(guitar_pitches)
    key_open_bonus_pcs: set[int] = set()
    if key_segments:
        primary = max(key_segments, key=lambda s: s.end_bar - s.start_bar + 1)
        key_open_bonus_pcs = scale_pitch_classes(primary.key_root, primary.mode)

    cands = []
    for name, tuning in NAMED_GUITAR_TUNINGS.items():
        low_e = tuning[-1]
        out_of_range = sum(1 for p in guitar_pitches if p < low_e)
        open_set = set(tuning)
        open_hits = sum(1 for p in guitar_pitches if p in open_set)
        open_in_key = sum(1 for op in tuning if (op % 12) in key_open_bonus_pcs)
        prior = 0.08 * n_total if name == "standard" else 0.0
        score = open_hits * 1.1 + open_in_key * (0.04 * n_total) + prior - out_of_range * 14.0
        cands.append({
            "tuning": name,
            "score": round(float(score), 2),
            "out_of_range_notes": out_of_range,
            "open_in_key_strings": open_in_key,
        })
    cands.sort(key=lambda x: x["score"], reverse=True)
    best_tuning_name = cands[0]["tuning"]
    best_tuning = NAMED_GUITAR_TUNINGS[best_tuning_name]

    # Suggest Capo 0..7 for best tuning (only if standard/half_step_down and improves key-open resonance)
    best_capo = 0
    best_capo_score = -1e9
    for capo in range(0, 8):
        if best_tuning[-1] + capo > min_p:
            continue
        open_pcs = {(op + capo) % 12 for op in best_tuning}
        in_key = sum(1 for op in best_tuning if ((op + capo) % 12) in key_open_bonus_pcs)
        hit_open = sum(1 for p in guitar_pitches if (p % 12) in open_pcs)
        # Prefer Capo 0 unless a capo gives a clear open-string advantage
        sc = hit_open * 1.0 + in_key * (0.08 * n_total) - (0.0 if capo == 0 else 0.14 * n_total)
        if sc > best_capo_score:
            best_capo_score = sc
            best_capo = capo

    return {
        "recommended_tuning": best_tuning_name,
        "recommended_capo": best_capo,
        "lowest_midi": min_p,
        "candidates": cands,
    }


def classify_non_diatonic_notes(
    score: BandScore,
    key_map: list[KeySegment] | None = None,
    fallback_root: str = "C",
    fallback_mode: str = "major",
    bass_roots_by_bar: dict[int, set[int]] | None = None,
) -> dict:
    """
    J-Rock Smart Chromatic & Harmonic Ghost Classifier:
    Evaluates every Lead Guitar note against its bar's LOCAL key (supporting modulations!),
    separating legitimate J-Rock chromatic idioms from unexplained out-of-key errors &
    distortion harmonic ghosts (+12st / +19st overtones).
    """
    lead_track = next((t for t in score.tracks if t.role == "lead_guitar"), None)
    rhy_track = next((t for t in score.tracks if t.role == "rhythm_guitar"), None)
    bass_track = next((t for t in score.tracks if t.role == "bass"), None)

    if not lead_track or not lead_track.notes:
        return {
            "total_non_diatonic": 0,
            "legitimate_count": 0,
            "unexplained_count": 0,
            "harmonic_ghost_count": 0,
            "legitimate": [],
            "unexplained": [],
            "harmonic_ghosts": [],
        }

    # Build per-bar Rhythm & Bass pitch-class sets for borrowed-chord & secondary-dominant verification
    rhy_pcs_by_bar: dict[int, set[int]] = defaultdict(set)
    rhy_pitches_by_bar: dict[int, list[int]] = defaultdict(list)
    if rhy_track:
        for n in rhy_track.notes:
            if n.bar:
                rhy_pcs_by_bar[n.bar].add(n.pitch % 12)
                rhy_pitches_by_bar[n.bar].append(n.pitch)

    bass_pcs_by_bar: dict[int, set[int]] = defaultdict(set)
    if bass_track:
        for n in bass_track.notes:
            if n.bar:
                bass_pcs_by_bar[n.bar].add(n.pitch % 12)
    if bass_roots_by_bar:
        for b, pcs in bass_roots_by_bar.items():
            bass_pcs_by_bar[b].update(pcs)

    notes = sorted(lead_track.notes, key=lambda n: (n.bar or 0, n.beat_pos or 0.0, n.pitch))

    # Helper to compute absolute beat position
    def abs_beat(ev: NoteEvent) -> float:
        return ((ev.bar or 1) - 1) * 4.0 + (ev.beat_pos or 0.0)

    legitimate: list[dict] = []
    unexplained: list[dict] = []
    harmonic_ghosts: list[dict] = []

    for i, ev in enumerate(notes):
        bar = ev.bar or 1
        k_root, k_mode = key_for_bar(bar, key_map or score.key_map, fallback_root, fallback_mode)
        root_pc = normalize_root_pc(k_root)
        scale_pcs = scale_pitch_classes(k_root, k_mode)
        pc = ev.pitch % 12
        if pc in scale_pcs:
            continue

        rel_semi = (pc - root_pc) % 12
        item = {
            "bar": bar,
            "beat": round((ev.beat_pos or 0.0) + 1.0, 2),
            "note": f"{NOTE_NAMES[pc]}{(ev.pitch // 12) - 1}",
            "midi": ev.pitch,
            "local_key": f"{k_root} {k_mode}",
            "reason": "",
        }

        # 0. Explicit Agent annotation whitelist
        if ev.annotation and ev.annotation.strip():
            item["reason"] = f"annotated:{ev.annotation.strip()}"
            legitimate.append(item)
            continue

        # Gather tight temporal neighbors in Lead track
        cur_ab = abs_beat(ev)
        prev_ev = notes[i - 1] if i > 0 and (cur_ab - abs_beat(notes[i - 1])) <= 1.0 else None
        next_ev = notes[i + 1] if i + 1 < len(notes) and (abs_beat(notes[i + 1]) - cur_ab) <= 1.0 else None

        # 1. Chromatic Line Cliché (>= 3 consecutive semitone steps)
        is_line_cliche = False
        if prev_ev and next_ev:
            d1 = ev.pitch - prev_ev.pitch
            d2 = next_ev.pitch - ev.pitch
            if d1 in (-1, 1) and d1 == d2:
                is_line_cliche = True
        if is_line_cliche:
            item["reason"] = "chromatic_line_cliche"
            legitimate.append(item)
            continue

        # 2. Borrowed Chord (Modal Interchange: iv, bVI, bVII, bIII, bII) corroborated by Bass or Rhythm
        bar_harmony_pcs = rhy_pcs_by_bar.get(bar, set()) | bass_pcs_by_bar.get(bar, set())
        if k_mode == "major":
            # Borrowed scale degrees from parallel minor / Phrygian: b3(3), b6(8), b7(10), b2(1)
            borrowed_map = {
                10: ("borrowed_bVII_or_V/IV", {10, 2, 5, 0}),  # Bb major / C7
                8: ("borrowed_iv_or_bVI", {5, 8, 0, 3}),      # Fm / Ab major
                3: ("borrowed_bIII_or_i", {3, 7, 10, 0}),     # Eb major / Cm
                1: ("borrowed_bII_neapolitan", {1, 5, 8}),    # Db major
            }
            if rel_semi in borrowed_map:
                lbl, chord_pcs_rel = borrowed_map[rel_semi]
                abs_chord_pcs = {(root_pc + x) % 12 for x in chord_pcs_rel}
                if (pc in bar_harmony_pcs) or len(bar_harmony_pcs & abs_chord_pcs) >= 2:
                    item["reason"] = lbl
                    legitimate.append(item)
                    continue
        else:
            # In minor: harmonic/melodic minor leading tone #7(11), Dorian/melodic #6(9), Picardy #3(4)
            if rel_semi in (11, 9, 4):
                next_resolves_tonic = bool(next_ev and ((next_ev.pitch - root_pc) % 12 == 0) and abs(next_ev.pitch - ev.pitch) <= 2)
                if rel_semi == 11 and (next_resolves_tonic or (pc in bar_harmony_pcs) or ((root_pc + 7) % 12 in bass_pcs_by_bar.get(bar, set()))):
                    item["reason"] = "harmonic_minor_leading_tone"
                    legitimate.append(item)
                    continue
                if pc in bar_harmony_pcs:
                    item["reason"] = "modal_interchange_minor"
                    legitimate.append(item)
                    continue

        # 3. Secondary Dominant (V/ii, V/iii, V/V, V/vi) corroborated by Bass/Rhythm or half-step resolution
        if k_mode == "major":
            sec_dom_map = {
                8: ("V/vi_leading_tone", (root_pc + 4) % 12, (root_pc + 9) % 12),   # G# in E7 -> Am
                6: ("V/V_leading_tone", (root_pc + 2) % 12, (root_pc + 7) % 12),    # F# in D7 -> G
                1: ("V/ii_leading_tone", (root_pc + 9) % 12, (root_pc + 2) % 12),   # C# in A7 -> Dm
                3: ("V/iii_leading_tone", (root_pc + 11) % 12, (root_pc + 4) % 12), # D# in B7 -> Em
            }
            if rel_semi in sec_dom_map:
                lbl, dom_root_pc, target_pc = sec_dom_map[rel_semi]
                has_dom_bass = (dom_root_pc in bass_pcs_by_bar.get(bar, set())) or (pc in bar_harmony_pcs)
                resolves_up = bool(next_ev and (next_ev.pitch % 12 == target_pc) and (next_ev.pitch - ev.pitch) == 1)
                if has_dom_bass or resolves_up:
                    item["reason"] = lbl
                    legitimate.append(item)
                    continue

        # 4. Short Chromatic Passing or Neighbor Tone (<= 8th note, stepped by +-1st from adjacent note)
        dur_b = ev.duration_beats or 0.5
        step_prev = bool(prev_ev and abs(ev.pitch - prev_ev.pitch) == 1)
        step_next = bool(next_ev and abs(ev.pitch - next_ev.pitch) == 1)
        if dur_b <= 0.5 and (step_prev or step_next):
            # Reject if it sits on beat 1 with no stepwise entry AND resolves nowhere cleanly
            if step_prev and step_next:
                item["reason"] = "chromatic_passing_or_neighbor"
                legitimate.append(item)
                continue
            if (ev.beat_pos or 0.0) % 1.0 != 0.0:  # off-beat chromatic approach/escape tone
                item["reason"] = "chromatic_approach_tone"
                legitimate.append(item)
                continue

        # 5. Distortion Harmonic Ghost Suspect (+12st 2nd harmonic or +19st 3rd harmonic of lower sounding note)
        lower_bar_pitches = rhy_pitches_by_bar.get(bar, [])
        is_ghost = any((ev.pitch - lp) in (12, 19) for lp in lower_bar_pitches)
        if is_ghost:
            item["reason"] = "harmonic_overtone_ghost_suspect(+12/+19st)"
            harmonic_ghosts.append(item)
            unexplained.append(item)
            continue

        item["reason"] = "unexplained_non_diatonic"
        unexplained.append(item)

    return {
        "total_non_diatonic": len(legitimate) + len(unexplained),
        "legitimate_count": len(legitimate),
        "unexplained_count": len(unexplained),
        "harmonic_ghost_count": len(harmonic_ghosts),
        "legitimate": legitimate,
        "unexplained": unexplained,
        "harmonic_ghosts": harmonic_ghosts,
    }
