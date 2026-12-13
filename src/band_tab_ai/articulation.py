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


def _pick_attack_flux_at(y: np.ndarray, sr: int, onset_sec: float) -> float:
    """
    Measure normalized 1.8k-7.0k Hz positive spectral flux around an onset (distinguishes picked vs legato H/P).
    Uses `center=False` and RMS-normalized log-compression so boundary zero-padding or silence floors
    never masquerade as pick transients.
    """
    s0 = max(0, int((onset_sec - 0.04) * sr))
    s1 = min(len(y), int((onset_sec + 0.06) * sr))
    seg = y[s0:s1]
    if len(seg) < 640:
        return 0.0
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-5
    S = np.abs(librosa.stft(seg, n_fft=512, hop_length=64, center=False))
    if S.shape[1] < 2:
        return 0.0
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    band = (freqs >= 1800.0) & (freqs <= 7000.0)
    hi_norm = np.log1p(40.0 * (S[band, :] / rms))
    flux = np.maximum(0.0, np.diff(hi_norm, axis=1))
    return float(np.max(np.mean(flux, axis=0))) if flux.size else 0.0


def _measure_note_palm_mute_and_dead(seg: np.ndarray, sr: int) -> tuple[float, float]:
    """
    Return (palm_mute_conf, dead_note_conf) in [0.0, 1.0]:
    - Dead Note (X): high spectral flatness (broadband click, no pitched fundamental) + fast decay.
    - Palm Mute: low high-freq (>2.4kHz) energy relative to low-mid (100-500Hz) + short energy half-life.
    """
    if len(seg) < 512 or float(np.max(np.abs(seg))) < 1e-4:
        return 0.0, 0.0
    S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=128))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    flatness = float(np.median(librosa.feature.spectral_flatness(S=S + 1e-8)))

    lo_e = float(np.mean(S[(freqs >= 90.0) & (freqs <= 520.0), :])) + 1e-6
    hi_e = float(np.mean(S[(freqs >= 2400.0) & (freqs <= 7000.0), :]))
    hi_lo_ratio = hi_e / lo_e

    # Energy decay ratio: tail half vs attack quarter
    n = len(seg)
    head_rms = float(np.sqrt(np.mean(seg[: max(64, n // 3)] ** 2))) + 1e-6
    tail_rms = float(np.sqrt(np.mean(seg[n // 2 :] ** 2)))
    decay_ratio = tail_rms / head_rms

    dead_conf = 0.0
    if flatness >= 0.30 and decay_ratio < 0.45:
        dead_conf = float(np.clip((flatness - 0.25) * 2.2, 0.0, 1.0))

    pm_conf = 0.0
    if dead_conf < 0.5 and hi_lo_ratio < 0.14 and decay_ratio < 0.42:
        pm_conf = float(np.clip((0.18 - hi_lo_ratio) * 5.0 * (0.55 - decay_ratio) * 2.5, 0.0, 1.0))

    return round(pm_conf, 3), round(dead_conf, 3)


def articulate_band_score(
    score: "BandScore",
    work_dir: str | Path,
    lead_channel: str = "auto",
    apply_confidence: float = 0.80,
    merge_split_bends: bool = True,
) -> tuple["BandScore", dict]:
    """
    V0.8 Agent-Mode Expressive Technique Engine (`band-tab-ai articulate`):
    Inspects isolated guitar stems at the exact Agent-transcribed note windows to detect:
    1. Bends, Bend-Releases, Pre-Bends (including auto-merging split 2-note bends!)
    2. Slides (into_below, into_above, shift, legato)
    3. Hammer-Ons & Pull-Offs (weak pick-attack flux + tight same-string step)
    4. Vibrato (4.2-8.5 Hz periodic pitch modulation)
    5. Palm Mutes & Dead Notes (spectral decay & flatness)
    Auto-applies detections with `confidence >= apply_confidence` and outputs medium-confidence
    items in `review_candidates` for Agent inspection.
    """
    from .microscope import midi_to_name, resolve_lead_channel
    from .schema import BandScore

    work = Path(work_dir).resolve()
    pan_dir = work / "pan_stems"
    stems_dir = work / "stems"
    eff_ch = resolve_lead_channel(
        explicit=lead_channel if lead_channel != "auto" else score.lead_channel,
        manifest_path=work / "microscope_manifest.json",
    )

    ch_map = {
        "center": pan_dir / "guitar_center.wav",
        "hard_l": pan_dir / "guitar_hard_L.wav",
        "hard_r": pan_dir / "guitar_hard_R.wav",
        "mixed": stems_dir / "guitar.wav",
    }
    lead_wav = ch_map.get(eff_ch, pan_dir / "guitar_center.wav")
    if not lead_wav.exists():
        lead_wav = stems_dir / "guitar.wav"
    if not lead_wav.exists():
        raise FileNotFoundError(f"No isolated guitar audio found under {work}")

    y_arr, sr = sf.read(str(lead_wav), always_2d=True)
    y_lead = np.mean(y_arr, axis=1).astype(np.float32)

    out_score = score.model_copy(deep=True)
    applied: list[dict] = []
    review_candidates: list[dict] = []
    merged_bends = 0

    for track in out_score.tracks:
        if track.role not in ("lead_guitar", "rhythm_guitar") or not track.notes:
            continue

        notes = sorted(track.notes, key=lambda n: (n.bar or 0, n.beat_pos or 0.0, n.pitch))
        by_onset: dict[tuple[int, float], list[int]] = defaultdict(list)
        for idx, n in enumerate(notes):
            by_onset[(n.bar or 1, n.beat_pos or 0.0)].append(idx)

        # Compute reference pick-attack flux distribution for H/P vs picked discrimination
        flux_vals = [_pick_attack_flux_at(y_lead, sr, n.start_sec) for n in notes]
        nonzero_flux = [v for v in flux_vals if v > 0.05]
        med_flux = float(np.median(nonzero_flux)) if nonzero_flux else 0.25

        # 0. Rhythm track Palm Mute & Dead Note detection
        if track.role == "rhythm_guitar":
            rhy_wav = stems_dir / "guitar.wav"
            if rhy_wav.exists():
                yr_arr, sr_r = sf.read(str(rhy_wav), always_2d=True)
                y_rhy = np.mean(yr_arr, axis=1).astype(np.float32)
            else:
                y_rhy, sr_r = y_lead, sr

            for tk, idxs in by_onset.items():
                n0 = notes[idxs[0]]
                s0 = max(0, int(n0.start_sec * sr_r))
                s1 = min(len(y_rhy), int(max(n0.end_sec, n0.start_sec + 0.12) * sr_r))
                pm_c, dead_c = _measure_note_palm_mute_and_dead(y_rhy[s0:s1], sr_r)
                if dead_c >= apply_confidence:
                    for i in idxs:
                        notes[i].dead_note = True
                    applied.append({"track": track.name, "bar": n0.bar, "beat": round((n0.beat_pos or 0) + 1, 2), "technique": "dead_note", "confidence": dead_c})
                elif pm_c >= apply_confidence and min(notes[i].pitch for i in idxs) <= 58:
                    for i in idxs:
                        notes[i].palm_mute = True
                    applied.append({"track": track.name, "bar": n0.bar, "beat": round((n0.beat_pos or 0) + 1, 2), "technique": "palm_mute", "confidence": pm_c})
            track.notes = notes
            continue

        # 1. Lead single-note & top-voice F0 analysis (Bend / Pre-bend / Release / Slide-in / Vibrato)
        drop_indices: set[int] = set()
        single_indices = [i for i, n in enumerate(notes) if len(by_onset[(n.bar or 1, n.beat_pos or 0.0)]) == 1]

        # 1a. Optional split-bend merger: consecutive single notes +1 or +2 semitones with smooth upward F0 & weak 2nd pick
        if merge_split_bends:
            for pos in range(len(single_indices) - 1):
                ia, ib = single_indices[pos], single_indices[pos + 1]
                if ia in drop_indices:
                    continue
                na, nb = notes[ia], notes[ib]
                dp = nb.pitch - na.pitch
                gap = nb.start_sec - na.end_sec
                if dp in (1, 2) and -0.02 <= gap <= 0.06 and na.pitch >= 50:
                    flux_b = flux_vals[ib]
                    if flux_b < med_flux * 0.52:
                        s0 = max(0, int((na.start_sec - 0.01) * sr))
                        s1 = min(len(y_lead), int((nb.end_sec + 0.01) * sr))
                        cents, _ = _track_local_pitch_cents(y_lead[s0:s1], sr, na.pitch, search_semitones=3.0)
                        if len(cents) >= 10:
                            c_start = float(np.median(cents[: max(2, len(cents) // 5)]))
                            c_end = float(np.median(cents[-max(2, len(cents) // 4) :]))
                            target_c = dp * 100.0
                            if abs(c_start) <= 50.0 and abs(c_end - target_c) <= 45.0:
                                # Confirm intermediate ramp frames exist (smooth bend, not instant step)
                                mid = cents[len(cents) // 5 : -max(2, len(cents) // 4)]
                                if len(mid) >= 3 and np.any((mid > 25.0) & (mid < target_c - 20.0)):
                                    na.bend = True
                                    na.bend_semitones = float(dp) * 0.5 if dp == 1 else 1.0
                                    na.end_sec = nb.end_sec
                                    na.duration_beats = round((na.duration_beats or 0.5) + (nb.duration_beats or 0.5), 3)
                                    drop_indices.add(ib)
                                    merged_bends += 1
                                    applied.append({
                                        "track": track.name,
                                        "bar": na.bar,
                                        "beat": round((na.beat_pos or 0.0) + 1.0, 2),
                                        "note": midi_to_name(na.pitch),
                                        "technique": f"merged_bend(+{na.bend_semitones}st)",
                                        "confidence": 0.90,
                                    })

        # 1b. Per-note F0 bend / pre-bend / slide-in / vibrato / dead-note check
        for idx, n in enumerate(notes):
            if idx in drop_indices:
                continue
            grp = by_onset[(n.bar or 1, n.beat_pos or 0.0)]
            if len(grp) > 2 or n.pitch < 48:
                continue
            if len(grp) == 2 and n.pitch < max(notes[g].pitch for g in grp):
                continue

            dur = n.end_sec - n.start_sec
            s0 = max(0, int((n.start_sec - 0.015) * sr))
            s1 = min(len(y_lead), int((n.end_sec + 0.015) * sr))
            seg = y_lead[s0:s1]

            # Dead note check on short percussive hits
            if dur <= 0.25:
                _pm_c, dead_c = _measure_note_palm_mute_and_dead(seg, sr)
                if dead_c >= apply_confidence:
                    n.dead_note = True
                    applied.append({"track": track.name, "bar": n.bar, "beat": round((n.beat_pos or 0) + 1, 2), "note": midi_to_name(n.pitch), "technique": "dead_note", "confidence": dead_c})
                    continue

            if dur < 0.13 or n.bend:
                continue

            cents, _ = _track_local_pitch_cents(seg, sr, n.pitch, search_semitones=3.2)
            if len(cents) < 8:
                continue
            sm = np.array([np.median(cents[max(0, i - 1) : min(len(cents), i + 2)]) for i in range(len(cents))])
            q1 = max(2, len(sm) // 4)
            start_c = float(np.median(sm[:q1]))
            mid_peak = float(np.percentile(sm[q1:], 90))
            end_c = float(np.median(sm[-q1:]))
            rise = mid_peak - start_c

            # Pre-bend & release: genuine guitar bends occur on treble/melodic strings (>= A3=57) & dur >= 0.24s
            if n.pitch >= 57 and dur >= 0.26 and 80.0 <= start_c <= 245.0 and abs(end_c) <= 40.0 and (start_c - end_c) >= 85.0:
                conf = round(float(np.clip(0.75 + 0.20 * (1.0 - abs(end_c) / 45.0), 0.55, 0.96)), 3)
                semi = 1.0 if start_c >= 150.0 else 0.5
                rec = {"track": track.name, "bar": n.bar, "beat": round((n.beat_pos or 0) + 1, 2), "note": midi_to_name(n.pitch), "technique": f"pre_bend_release(+{semi}st)", "confidence": conf}
                if conf >= max(apply_confidence, 0.85):
                    n.bend = True
                    n.bend_pre = True
                    n.bend_release = True
                    n.bend_semitones = semi
                    applied.append(rec)
                elif conf >= 0.55:
                    review_candidates.append(rec)
                continue

            # Standard Bend / Bend-Release (melodic register >= A3=57, dur >= 0.24s)
            if n.pitch >= 57 and dur >= 0.24 and abs(start_c) <= 50.0 and 82.0 <= rise <= 260.0:
                climb_frac = float(np.mean(sm[q1:] > start_c + 48.0))
                if climb_frac >= 0.35:
                    semi = 1.0 if rise >= 150.0 else 0.5
                    is_rel = dur >= 0.28 and (mid_peak - end_c) >= 60.0 and abs(end_c) <= 60.0
                    conf = round(float(np.clip(0.65 + 0.32 * climb_frac, 0.55, 0.97)), 3)
                    tech_name = f"bend_release(+{semi}st)" if is_rel else f"bend(+{semi}st)"
                    rec = {"track": track.name, "bar": n.bar, "beat": round((n.beat_pos or 0) + 1, 2), "note": midi_to_name(n.pitch), "technique": tech_name, "confidence": conf}
                    if conf >= apply_confidence:
                        n.bend = True
                        n.bend_semitones = semi
                        n.bend_release = is_rel
                        applied.append(rec)
                    elif conf >= 0.55:
                        review_candidates.append(rec)
                    continue

            # Slide-in from below/above
            if abs(end_c) <= 35.0 and dur >= 0.20 and len(sm) >= 10:
                first_c = float(sm[0])
                if first_c <= -190.0 and (sm[q1] - first_c) >= 130.0:
                    conf = round(float(np.clip(0.75 + 0.18 * min(1.0, abs(first_c) / 300.0), 0.60, 0.95)), 3)
                    rec = {"track": track.name, "bar": n.bar, "beat": round((n.beat_pos or 0) + 1, 2), "note": midi_to_name(n.pitch), "technique": "slide_into_below", "confidence": conf}
                    if conf >= apply_confidence:
                        n.slide = True
                        n.slide_type = "into_below"
                        applied.append(rec)
                    else:
                        review_candidates.append(rec)
                    continue
                if first_c >= 190.0 and (first_c - sm[q1]) >= 130.0:
                    conf = round(float(np.clip(0.75 + 0.18 * min(1.0, abs(first_c) / 300.0), 0.60, 0.95)), 3)
                    rec = {"track": track.name, "bar": n.bar, "beat": round((n.beat_pos or 0) + 1, 2), "note": midi_to_name(n.pitch), "technique": "slide_into_above", "confidence": conf}
                    if conf >= apply_confidence:
                        n.slide = True
                        n.slide_type = "into_above"
                        applied.append(rec)
                    else:
                        review_candidates.append(rec)
                    continue

            # Vibrato on sustained notes
            if dur >= 0.32 and len(sm) >= 22:
                body = sm[q1 : -max(1, q1 // 2)]
                if len(body) >= 14:
                    centered = body - np.median(body)
                    std_c = float(np.std(centered))
                    zc = int(np.sum(np.diff(np.signbit(centered))))
                    est_hz = (zc / 2.0) / max(len(body) * 0.01, 0.1)
                    if 16.0 <= std_c <= 65.0 and 4.0 <= est_hz <= 8.8 and zc >= 3:
                        conf = round(float(np.clip(0.72 + 0.22 * min(1.0, zc / 6.0), 0.60, 0.95)), 3)
                        rec = {"track": track.name, "bar": n.bar, "beat": round((n.beat_pos or 0) + 1, 2), "note": midi_to_name(n.pitch), "technique": "vibrato", "confidence": conf}
                        if conf >= apply_confidence:
                            n.vibrato = True
                            applied.append(rec)
                        else:
                            review_candidates.append(rec)

        # 2. Pairwise transitions: Hammer-On / Pull-Off & Shift/Legato Slides
        kept_singles = [i for i in single_indices if i not in drop_indices]
        for ia, ib in zip(kept_singles, kept_singles[1:]):
            na, nb = notes[ia], notes[ib]
            gap = nb.start_sec - na.end_sec
            interval = abs(nb.pitch - na.pitch)
            if not (-0.025 <= gap <= 0.065) or interval == 0 or na.bend:
                continue

            flux_b = flux_vals[ib]
            flux_ratio = flux_b / max(med_flux, 1e-4)

            # Check bridge RMS continuity across transition
            t_mid = 0.5 * (na.end_sec + nb.start_sec)
            c0 = max(0, int((t_mid - 0.02) * sr))
            c1 = min(len(y_lead), int((t_mid + 0.02) * sr))
            bridge_rms = float(np.sqrt(np.mean(y_lead[c0:c1] ** 2))) if c1 > c0 else 0.0
            na_s0, na_s1 = max(0, int(na.start_sec * sr)), min(len(y_lead), int(na.end_sec * sr))
            na_rms = float(np.sqrt(np.mean(y_lead[na_s0:na_s1] ** 2))) if na_s1 > na_s0 else 1.0
            rms_ratio = bridge_rms / max(na_rms, 1e-5)

            # Hammer-On / Pull-Off: 1..4 semitones, weak pick attack on 2nd note, continuous energy
            if 1 <= interval <= 4 and flux_ratio < 0.48 and rms_ratio >= 0.45 and not na.slide:
                conf = round(float(np.clip(0.88 - 0.65 * flux_ratio, 0.55, 0.95)), 3)
                lbl = "hammer_on" if nb.pitch > na.pitch else "pull_off"
                rec = {
                    "track": track.name,
                    "bar": na.bar,
                    "beat": round((na.beat_pos or 0) + 1, 2),
                    "note": f"{midi_to_name(na.pitch)}->{midi_to_name(nb.pitch)}",
                    "technique": lbl,
                    "confidence": conf,
                }
                if conf >= apply_confidence:
                    na.hammer_pull = True
                    applied.append(rec)
                elif conf >= 0.55:
                    review_candidates.append(rec)
                continue

            # Shift / Legato Slide: 3..9 semitones, continuous bridge energy AND verified F0 glide across intermediate semitones!
            if 3 <= interval <= 9 and rms_ratio >= 0.78 and (na.end_sec - na.start_sec) >= 0.20 and not na.slide:
                g0 = max(0, int((na.end_sec - 0.08) * sr))
                g1 = min(len(y_lead), int((nb.start_sec + 0.08) * sr))
                glide_cents, _ = _track_local_pitch_cents(y_lead[g0:g1], sr, na.pitch, search_semitones=float(interval) + 1.0)
                if len(glide_cents) >= 6:
                    target_c = float((nb.pitch - na.pitch) * 100.0)
                    sgn = 1.0 if target_c > 0 else -1.0
                    # Must actually pass through intermediate pitch region (25%..75% of interval)
                    in_mid = np.any((glide_cents * sgn > abs(target_c) * 0.25) & (glide_cents * sgn < abs(target_c) * 0.75))
                    reaches_end = float(np.median(glide_cents[-2:]) * sgn) >= abs(target_c) * 0.75
                    starts_near = abs(float(np.median(glide_cents[:2]))) <= 55.0
                    if in_mid and reaches_end and starts_near:
                        s_type = "legato" if flux_ratio < 0.45 else "shift"
                        conf = round(float(np.clip(0.76 + 0.20 * min(1.0, rms_ratio), 0.65, 0.96)), 3)
                        rec = {
                            "track": track.name,
                            "bar": na.bar,
                            "beat": round((na.beat_pos or 0) + 1, 2),
                            "note": f"{midi_to_name(na.pitch)}->{midi_to_name(nb.pitch)}",
                            "technique": f"slide_{s_type}",
                            "confidence": conf,
                        }
                        if conf >= apply_confidence:
                            na.slide = True
                            na.slide_type = s_type
                            applied.append(rec)
                        elif conf >= 0.55:
                            review_candidates.append(rec)

        track.notes = [n for i, n in enumerate(notes) if i not in drop_indices]

    report = {
        "lead_channel": eff_ch,
        "apply_confidence": apply_confidence,
        "merged_split_bends": merged_bends,
        "applied_count": len(applied),
        "review_candidate_count": len(review_candidates),
        "applied": applied,
        "review_candidates": review_candidates,
    }
    return out_score, report
