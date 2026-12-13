from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .schema import BeatGrid, NoteEvent, SectionTechniqueHint

logger = logging.getLogger(__name__)


def _pick_side_mono(audio_stereo: np.ndarray, side: str) -> np.ndarray:
    """Extract target channel (left / right / mono mix) from stereo guitar stem without phase distortion."""
    if audio_stereo.ndim == 1 or audio_stereo.shape[1] == 1:
        return audio_stereo.reshape(-1).astype(np.float32)
    if side == "left":
        return audio_stereo[:, 0].astype(np.float32)
    if side == "right":
        return audio_stereo[:, 1].astype(np.float32)
    return (0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])).astype(np.float32)


def _estimate_strum_direction(
    y: np.ndarray,
    sr: int,
    onset_sec: float,
    beat_pos: float,
) -> str:
    """
    Estimate strumming direction ('down' vs 'up') around an onset window [-10ms, +38ms]:
    - Downstroke sweeps low strings (E2-D3, 80-450 Hz) slightly BEFORE high strings (G3-E5, 700-3500 Hz).
    - Upstroke sweeps high strings slightly BEFORE low strings.
    Falls back cleanly to standard guitar rhythmic alternation (down on beat, up on off-beat)
    when low/high arrival times are ambiguous.
    """
    s0 = max(0, int((onset_sec - 0.012) * sr))
    s1 = min(len(y), int((onset_sec + 0.042) * sr))
    seg = y[s0:s1]
    if len(seg) < 256:
        return "down" if (beat_pos * 2) % 1.0 < 0.25 else "up"

    n_fft = 512
    hop = 64  # ~1.45 ms time resolution at 44.1 kHz
    S = np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    low_e = np.mean(S[(freqs >= 90) & (freqs <= 450), :], axis=0)
    high_e = np.mean(S[(freqs >= 900) & (freqs <= 4000), :], axis=0)

    if float(np.max(low_e)) < 1e-5 or float(np.max(high_e)) < 1e-5:
        return "down" if (beat_pos * 2) % 1.0 < 0.25 else "up"

    # Compute center-of-mass onset time (first 70% of peak rise)
    t_idx = np.arange(len(low_e), dtype=np.float64)
    low_c = float(np.sum(t_idx * (low_e ** 2)) / (np.sum(low_e ** 2) + 1e-9))
    high_c = float(np.sum(t_idx * (high_e ** 2)) / (np.sum(high_e ** 2) + 1e-9))
    diff_frames = high_c - low_c  # positive => low arrived first => downstroke

    if diff_frames > 0.65:
        return "down"
    if diff_frames < -0.65:
        return "up"

    # Subtle rhythmic alternation prior (beats 0, 1, 2, 3 & 8th-note downbeats -> down, off-beats -> up)
    sub_8th = int(round(beat_pos * 2)) % 2
    sub_16th = int(round(beat_pos * 4)) % 2
    if sub_16th == 1:
        return "up"
    return "down" if sub_8th == 0 else "up"


def rearticulate_rhythm_strums(
    rhythm_notes: list[NoteEvent],
    guitar_wav: Path,
    grid: BeatGrid,
    rhythm_side: str = "full",
    sections: list[SectionTechniqueHint] | None = None,
) -> list[NoteEvent]:
    """
    P0-2 (Inspired by Klangio Guitar Strumming Transcription + Pick-Attack Onset Flux):
    YourMT3+ often merges repeated distorted 8th/16th strums or palm-muted chugs into a single
    long sustained chord. This pass inspects high-frequency pick-attack transients (1.8k-6.5k Hz)
    in the rhythm guitar channel and re-articulates sustained chords onto actual strummed 8th/16th
    grid positions, annotating each chord stroke with 'down' or 'up' brush direction!
    """
    if not rhythm_notes or not guitar_wav.exists():
        return rhythm_notes

    audio, sr = sf.read(str(guitar_wav), always_2d=True)
    y = _pick_side_mono(audio, rhythm_side)
    if float(np.max(np.abs(y))) < 1e-5:
        return rhythm_notes

    # High-frequency pick-attack onset strength envelope (isolates plectrum scrapes in dense distortion)
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    pick_band = (freqs >= 1600) & (freqs <= 6500)
    pick_spec = librosa.power_to_db(S[pick_band, :] ** 2 + 1e-10, ref=np.max)
    # Positive spectral flux on pick band
    flux = np.maximum(0.0, np.diff(pick_spec, axis=1, prepend=pick_spec[:, :1]))
    pick_env = np.mean(flux, axis=0)
    # Normalize pick_env robustly
    med = float(np.median(pick_env))
    std = float(np.std(pick_env)) + 1e-6
    pick_z = (pick_env - med) / std

    # Broadband RMS envelope to verify guitar is actually sounding
    rms_env = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    rms_thresh = float(np.percentile(rms_env, 35)) * 1.15
    frame_times = librosa.frames_to_time(np.arange(len(pick_z)), sr=sr, hop_length=hop)

    # Index bars for exact time mapping
    bar_map = {b.bar_num: b for b in grid.bars}
    sections = sections or []

    def sec_for_bar(bar_num: int) -> SectionTechniqueHint | None:
        for s in sections:
            if s.start_bar <= bar_num <= s.end_bar:
                return s
        return None

    def beat_to_time(bar_num: int, beat_pos: float) -> float:
        bm = bar_map.get(bar_num)
        if bm and bm.beat_times:
            idx = int(beat_pos)
            frac = beat_pos - idx
            if 0 <= idx < len(bm.beat_times):
                t0 = bm.beat_times[idx]
                t1 = bm.beat_times[idx + 1] if idx + 1 < len(bm.beat_times) else bm.end_sec
                return t0 + frac * (t1 - t0)
            return bm.start_sec + beat_pos * (60.0 / bm.bpm)
        return grid.first_downbeat_sec + ((bar_num - 1) * grid.time_signature_num + beat_pos) * (60.0 / grid.bpm)

    # Group rhythm notes by (bar, beat_pos) into chord events
    by_bar: dict[int, dict[float, list[NoteEvent]]] = defaultdict(lambda: defaultdict(list))
    for n in rhythm_notes:
        if n.bar is not None and n.beat_pos is not None:
            by_bar[n.bar][n.beat_pos].append(n)

    out_notes: list[NoteEvent] = []
    added_rearticulations = 0

    for bar_num in sorted(by_bar.keys()):
        bm = bar_map.get(bar_num)
        bar_beats = bm.time_sig_num if bm else grid.time_signature_num
        bar_bpm = bm.bpm if bm else grid.bpm
        beat_dur = 60.0 / bar_bpm
        sec = sec_for_bar(bar_num)
        is_drive_section = bool(
            sec and (sec.rhythm_style in ("palm_mute", "power_chord", "chord_strum", "octave_riff") or sec.has_palm_mute)
        )
        # Stricter threshold for non-driving sections, gentler for J-Rock driving rhythm sections
        z_thresh = 0.85 if is_drive_section else 1.35

        pos_list = sorted(by_bar[bar_num].keys())
        for idx, bpos in enumerate(pos_list):
            evs = by_bar[bar_num][bpos]
            next_bpos = pos_list[idx + 1] if idx + 1 < len(pos_list) else float(bar_beats)
            max_dur = max((e.duration_beats or 0.5) for e in evs)
            avail = max(0.25, next_bpos - bpos)
            span_beats = min(max_dur, avail)

            # Check if we should re-articulate inside this span at 8th-note (0.5 beat) steps
            # (or 16th-note 0.25 beat steps in slower <=115 BPM palm-mute/strum sections)
            step = 0.25 if (is_drive_section and bar_bpm <= 118.0) else 0.5
            sub_hits: list[float] = [bpos]

            if span_beats >= 0.75:
                probe = round((bpos + step) / step) * step
                while probe < bpos + span_beats - 0.1:
                    t_probe = beat_to_time(bar_num, probe)
                    w = (frame_times >= t_probe - 0.045) & (frame_times <= t_probe + 0.045)
                    if np.any(w):
                        local_z = float(np.max(pick_z[w]))
                        local_rms = float(np.mean(rms_env[w]))
                        if local_z >= z_thresh and local_rms >= rms_thresh:
                            sub_hits.append(round(probe, 4))
                    probe = round(probe + step, 4)

            # Emit original hit + re-articulated hits with crisp durations & brush directions
            for h_i, h_pos in enumerate(sub_hits):
                h_end = sub_hits[h_i + 1] if h_i + 1 < len(sub_hits) else min(bpos + span_beats, next_bpos)
                h_dur = max(0.25, round((h_end - h_pos) * 4) / 4.0)
                t_hit = beat_to_time(bar_num, h_pos)
                b_dir = _estimate_strum_direction(y, sr, t_hit, h_pos) if len(evs) >= 2 else None
                if h_i > 0:
                    added_rearticulations += len(evs)
                for e in evs:
                    ne = e.model_copy()
                    ne.beat_pos = h_pos
                    ne.duration_beats = h_dur
                    ne.start_sec = round(t_hit, 4)
                    ne.end_sec = round(t_hit + h_dur * beat_dur, 4)
                    ne.brush_dir = b_dir
                    if h_i > 0:
                        ne.velocity = max(45, int(e.velocity * 0.92))
                    out_notes.append(ne)

    logger.info("P0-2 Rhythm strum re-articulation added %d note hits (total=%d)", added_rearticulations, len(out_notes))
    out_notes.sort(key=lambda e: (e.bar or 0, e.beat_pos or 0.0, e.pitch))
    return out_notes


def _track_local_pitch_cents(
    seg: np.ndarray,
    sr: int,
    target_midi: int,
    search_semitones: float = 3.2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast, distortion-resilient narrow-band continuous F0 contour tracker around `target_midi`.
    Uses harmonic-product magnitude scoring over fundamental + 2nd + 3rd harmonics with
    parabolic FFT bin interpolation (~3 cent precision at 10ms hop).
    """
    n_fft = 4096
    hop = 441  # 10ms at 44.1 kHz
    if len(seg) < n_fft // 2:
        return np.array([]), np.array([])

    S = np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    n_frames = S.shape[1]
    if n_frames < 5:
        return np.array([]), np.array([])

    f0_target = float(librosa.midi_to_hz(target_midi))
    f_lo = f0_target * (2.0 ** (-search_semitones / 12.0))
    f_hi = f0_target * (2.0 ** (search_semitones / 12.0))

    # Candidate frequency grid every 5 cents
    cand_cents = np.arange(-search_semitones * 100.0, search_semitones * 100.0 + 1.0, 5.0)
    cand_hz = f0_target * (2.0 ** (cand_cents / 1200.0))
    bin_hz = sr / float(n_fft)

    # Precompute bilinear bin indices for harmonics 1, 2, 3
    harm_weights = [(1.0, 0.55), (2.0, 0.30), (3.0, 0.15)]
    scores = np.zeros((len(cand_hz), n_frames), dtype=np.float32)

    for mult, w in harm_weights:
        h_hz = cand_hz * mult
        valid = h_hz < (sr * 0.45)
        if not np.any(valid):
            continue
        f_bins = h_hz[valid] / bin_hz
        b0 = np.floor(f_bins).astype(int)
        frac = (f_bins - b0)[:, None]
        b1 = np.minimum(b0 + 1, S.shape[0] - 1)
        mag = (1.0 - frac) * S[b0, :] + frac * S[b1, :]
        scores[valid, :] += w * mag

    best_idx = np.argmax(scores, axis=0)
    best_mag = scores[best_idx, np.arange(n_frames)]
    med_mag = float(np.median(best_mag)) + 1e-8
    conf = best_mag / med_mag
    cents_curve = cand_cents[best_idx]
    return cents_curve, conf


def detect_lead_expressive_techniques(
    lead_notes: list[NoteEvent],
    guitar_wav: Path,
    lead_side: str = "full",
) -> list[NoteEvent]:
    """
    P0-3 (Inspired by FretNet / Basic Pitch continuous pitch-contour tracking):
    Inspects continuous F0 cent contours on solo / melodic Lead Guitar notes to detect:
    1. Bends (half-step +0.5 / full-step +1.0, plus bend-and-release).
    2. Slides (slide-in from below/above, plus legato/shift slides between adjacent notes).
    3. Vibrato (4-8.5 Hz periodic pitch modulation on sustained notes >= 0.35s).
    """
    if not lead_notes or not guitar_wav.exists():
        return lead_notes

    audio, sr = sf.read(str(guitar_wav), always_2d=True)
    y = _pick_side_mono(audio, lead_side)
    if float(np.max(np.abs(y))) < 1e-5:
        return lead_notes

    # Group simultaneous onsets so we only run F0 bend/vibrato on single melodic notes or top voice
    by_onset: dict[tuple[int, float], list[int]] = defaultdict(list)
    for idx, n in enumerate(lead_notes):
        by_onset[(n.bar or 1, n.beat_pos or 0.0)].append(idx)

    out = [n.model_copy() for n in lead_notes]
    bend_cnt = slide_cnt = vib_cnt = 0

    for idx, n in enumerate(out):
        grp = by_onset[(n.bar or 1, n.beat_pos or 0.0)]
        # Skip low power-chord roots / dense chords; target melodic notes (>= D3 / MIDI 50)
        if len(grp) > 2 or n.pitch < 50:
            continue
        if len(grp) == 2 and n.pitch < max(out[g].pitch for g in grp):
            continue

        dur = n.end_sec - n.start_sec
        if dur < 0.14:
            continue

        s0 = max(0, int((n.start_sec - 0.015) * sr))
        s1 = min(len(y), int((n.end_sec + 0.015) * sr))
        seg = y[s0:s1]
        cents, conf = _track_local_pitch_cents(seg, sr, n.pitch)
        if len(cents) < 8:
            continue

        # Smooth 3-frame median to remove single-frame spikes
        if len(cents) >= 5:
            sm = np.array([np.median(cents[max(0, i - 1) : min(len(cents), i + 2)]) for i in range(len(cents))])
        else:
            sm = cents

        q1 = max(2, len(sm) // 4)
        start_c = float(np.median(sm[:q1]))
        mid_peak = float(np.percentile(sm[q1:], 90))
        end_c = float(np.median(sm[-q1:]))
        rise = mid_peak - start_c

        # 1. Detect Bend (starts near nominal pitch, rises smoothly by ~100 or ~200 cents)
        if abs(start_c) <= 55.0 and 78.0 <= rise <= 265.0:
            # Verify monotonic-ish upward climb rather than random jump
            if np.mean(sm[q1:] > start_c + 45.0) >= 0.35:
                semi = 1.0 if rise >= 150.0 else 0.5
                n.bend = True
                n.bend_semitones = semi
                if (mid_peak - end_c) >= 55.0 and abs(end_c) <= 65.0:
                    n.bend_release = True
                bend_cnt += 1
                continue

        # 2. Detect Slide-in (starts >= 200 cents below/above with smooth glide into stable target pitch)
        if abs(end_c) <= 35.0 and dur >= 0.22 and len(sm) >= 12:
            first_c = float(sm[0])
            if first_c <= -200.0 and (sm[q1] - first_c) >= 140.0 and float(np.max(np.diff(sm[: q1 + 1]))) < 140.0:
                n.slide = True
                n.slide_type = "into_below"
                slide_cnt += 1
            elif first_c >= 200.0 and (first_c - sm[q1]) >= 140.0 and float(np.max(np.diff(-sm[: q1 + 1]))) < 140.0:
                n.slide = True
                n.slide_type = "into_above"
                slide_cnt += 1

        # 3. Detect Vibrato on sustained notes (>= 0.36s, oscillating 4..8.5 Hz around target)
        if dur >= 0.36 and not n.bend and len(sm) >= 24:
            body = sm[q1 : -max(1, q1 // 2)]
            if len(body) >= 16:
                centered = body - np.median(body)
                std_c = float(np.std(centered))
                # Count sign zero-crossings
                zc = int(np.sum(np.diff(np.signbit(centered))))
                body_sec = len(body) * 0.01
                est_hz = (zc / 2.0) / max(body_sec, 0.1)
                if 18.0 <= std_c <= 65.0 and 3.8 <= est_hz <= 8.8 and zc >= 3:
                    n.vibrato = True
                    vib_cnt += 1

    # 4. Detect shift slides between consecutive melodic single notes (2..7 semitones, tight gap)
    single_indices = [i for i, n in enumerate(out) if len(by_onset[(n.bar or 1, n.beat_pos or 0.0)]) == 1]
    for a_idx, b_idx in zip(single_indices, single_indices[1:]):
        na, nb = out[a_idx], out[b_idx]
        gap = nb.start_sec - na.end_sec
        interval = abs(nb.pitch - na.pitch)
        if -0.02 <= gap <= 0.055 and 2 <= interval <= 7 and not na.bend and not na.slide:
            # Check audio energy stays continuous across transition (no silence gap between notes)
            t_mid = 0.5 * (na.end_sec + nb.start_sec)
            c0 = max(0, int((t_mid - 0.02) * sr))
            c1 = min(len(y), int((t_mid + 0.02) * sr))
            bridge_rms = float(np.sqrt(np.mean(y[c0:c1] ** 2))) if c1 > c0 else 0.0
            note_s0 = max(0, int(na.start_sec * sr))
            note_s1 = min(len(y), int(na.end_sec * sr))
            note_rms = float(np.sqrt(np.mean(y[note_s0:note_s1] ** 2))) if note_s1 > note_s0 else 1.0
            if bridge_rms >= note_rms * 0.75 and interval >= 4 and (na.end_sec - na.start_sec) >= 0.18:
                na.slide = True
                na.slide_type = "shift"
                slide_cnt += 1

    logger.info("P0-3 Lead F0 contour analysis: %d bends, %d slides, %d vibratos", bend_cnt, slide_cnt, vib_cnt)
    return out
