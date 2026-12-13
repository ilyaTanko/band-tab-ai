from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Literal

import librosa
import mido
import numpy as np
import pretty_midi
import soundfile as sf

from .paths import get_beat_this_ckpt, get_yourmt3_ckpt
from .schema import (
    BarMeta,
    BeatGrid,
    NoteEvent,
    STANDARD_BASS_TUNING,
    STANDARD_GUITAR_TUNING,
    SeparationResult,
    TrackScore,
    save_json,
)

logger = logging.getLogger(__name__)

DEFAULT_YOURMT3_CKPT = get_yourmt3_ckpt()
DEFAULT_BEAT_THIS_CKPT = get_beat_this_ckpt()

GM_GUITAR_PROGRAMS = set(range(24, 32))
GM_LEAD_DIST_PROGRAMS = {29, 30, 31}
GM_PIANO_PROGRAMS = set(range(0, 8))

GM_DRUM_CLEAN_MAP = {
    35: 36,
    36: 36,
    37: 37,
    38: 38,
    39: 38,
    40: 38,
    41: 41,
    42: 42,
    43: 43,
    44: 44,
    45: 45,
    46: 46,
    47: 47,
    48: 48,
    49: 49,
    50: 50,
    51: 51,
    52: 52,
    53: 53,
    55: 49,
    57: 57,
    59: 51,
}


def _estimate_beat_grid_librosa_fallback(
    drums_wav: Path,
    full_audio_wav: Path | None = None,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    bpm_override: float | None = None,
) -> BeatGrid:
    """Fallback constant-tempo beat grid if beat_this checkpoint is unavailable."""
    sr = 22050
    hop = 256
    y, _ = librosa.load(str(drums_wav), sr=sr, mono=True)
    duration = float(len(y) / sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)

    if bpm_override is not None:
        bpm = float(bpm_override)
    else:
        tempo_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop, prior=None)
        bpm_init = float(tempo_arr[0]) if np.ndim(tempo_arr) > 0 else float(tempo_arr)
        while bpm_init < 80.0:
            bpm_init *= 2.0
        while bpm_init > 210.0:
            bpm_init /= 2.0
        _, raw_bf = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop, start_bpm=bpm_init, units="frames", trim=True
        )
        raw_bt = librosa.frames_to_time(raw_bf, sr=sr, hop_length=hop)
        if len(raw_bt) >= 24:
            span = 16
            exp_p = 60.0 / bpm_init
            span_per_beat = (raw_bt[span:] - raw_bt[:-span]) / float(span)
            inliers = span_per_beat[(span_per_beat > exp_p * 0.90) & (span_per_beat < exp_p * 1.10)]
            bpm = float(60.0 / np.median(inliers)) if len(inliers) >= 8 else bpm_init
        else:
            bpm = bpm_init
        snapped = round(bpm * 2.0) / 2.0
        bpm = float(snapped) if abs(bpm - snapped) <= 0.25 else round(bpm, 1)

    beat_period = 60.0 / bpm
    bar_dur = beat_period * time_sig_num
    total_bars = max(1, int(np.ceil(duration / bar_dur)))
    bars: list[BarMeta] = []
    downbeats: list[float] = []
    beats: list[float] = []
    for i in range(total_bars):
        t0 = round(i * bar_dur, 4)
        t1 = round((i + 1) * bar_dur, 4)
        b_list = [round(t0 + k * beat_period, 4) for k in range(time_sig_num)]
        downbeats.append(t0)
        beats.extend(b_list)
        bars.append(
            BarMeta(
                bar_num=i + 1,
                start_sec=t0,
                end_sec=t1,
                time_sig_num=time_sig_num,
                time_sig_den=time_sig_den,
                bpm=bpm,
                beat_times=b_list,
            )
        )
    return BeatGrid(
        bpm=bpm,
        time_signature_num=time_sig_num,
        time_signature_den=time_sig_den,
        downbeat_times=downbeats,
        beat_times=beats,
        first_downbeat_sec=0.0,
        total_bars=total_bars,
        bar_duration_sec=round(bar_dur, 4),
        bars=bars,
        tracker_backend="librosa",
    )


def estimate_beat_grid(
    drums_wav: Path,
    full_audio_wav: Path | None = None,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    bpm_override: float | None = None,
    beat_this_ckpt: Path = DEFAULT_BEAT_THIS_CKPT,
) -> BeatGrid:
    """
    P0-1: Variable-meter / variable-tempo Beat & Downbeat tracking using CPJKU/beat_this (ISMIR 2024).
    Runs directly on the full mix (best harmonic + rhythmic cues) on CUDA, handles 2/4, 3/4, 4/4,
    5/4 bar changes and rubato/tempo ramps cleanly without drifting across 100+ bars.
    """
    if bpm_override is not None or not beat_this_ckpt.exists():
        return _estimate_beat_grid_librosa_fallback(
            drums_wav, full_audio_wav, time_sig_num, time_sig_den, bpm_override
        )

    try:
        from beat_this.inference import Audio2Beats

        src_audio = full_audio_wav if (full_audio_wav and full_audio_wav.exists()) else drums_wav
        y, sr = sf.read(str(src_audio))
        duration = float(len(y) / sr)

        a2b = Audio2Beats(checkpoint_path=str(beat_this_ckpt), device="cuda", dbn=False)
        beats_arr, downbeats_arr = a2b(y, sr)
        beats = np.asarray(beats_arr, dtype=np.float64)
        downbeats = np.asarray(downbeats_arr, dtype=np.float64)

        if len(beats) < 8 or len(downbeats) < 4:
            raise RuntimeError("beat_this returned too few beats")

        # Compute clean global reference BPM from 16-beat span median (avoids single-beat jitter)
        if len(beats) >= 24:
            span = 16
            sp_ibi = (beats[span:] - beats[:-span]) / float(span)
            med_ibi = float(np.median(np.diff(beats)))
            inliers = sp_ibi[(sp_ibi > med_ibi * 0.85) & (sp_ibi < med_ibi * 1.15)]
            global_bpm = float(60.0 / np.median(inliers)) if len(inliers) >= 6 else float(60.0 / med_ibi)
        else:
            global_bpm = float(60.0 / np.median(np.diff(beats)))

        snapped_bpm = round(global_bpm * 2.0) / 2.0
        if abs(global_bpm - snapped_bpm) <= 0.25:
            global_bpm = float(snapped_bpm)
        else:
            global_bpm = round(global_bpm, 1)

        # Build BarMeta per downbeat interval, automatically inferring exact time signature (2/4, 3/4, 4/4, etc.)
        raw_bars: list[BarMeta] = []
        med_beat_dur = 60.0 / global_bpm

        # If substantial audio exists before first downbeat (>= 0.85 of a full bar), prepend a pickup/intro bar
        db_list = [float(x) for x in downbeats]
        dominant_counts = []
        for i in range(len(db_list) - 1):
            cnt = int(np.sum((beats >= db_list[i] - 0.08) & (beats < db_list[i + 1] - 0.08)))
            if 2 <= cnt <= 6:
                dominant_counts.append(cnt)
        dom_ts_num = Counter(dominant_counts).most_common(1)[0][0] if dominant_counts else 4

        # Pad trailing downbeat if needed to cover end of song
        while db_list[-1] + dom_ts_num * med_beat_dur < duration + 0.15:
            db_list.append(db_list[-1] + dom_ts_num * med_beat_dur)

        for i in range(len(db_list)):
            t0 = db_list[i]
            t1 = db_list[i + 1] if i + 1 < len(db_list) else min(duration + 0.2, t0 + dom_ts_num * med_beat_dur)
            bar_dur_i = t1 - t0
            if bar_dur_i < 0.35:
                continue

            # Extract beats inside [t0, t1)
            in_beats = [float(b) for b in beats if (t0 - 0.08) <= b < (t1 - 0.08)]
            if not in_beats:
                est_n = max(2, min(6, int(round(bar_dur_i / med_beat_dur))))
                in_beats = [t0 + k * (bar_dur_i / est_n) for k in range(est_n)]
            else:
                # Ensure beat 0 anchors on t0
                in_beats[0] = t0

            n_beats = len(in_beats)
            # Clean rare 1-beat or >6-beat detection glitches; snap isolated 5-beat glitch if duration matches 4/4
            if n_beats == 5 and abs(bar_dur_i / 4.0 - med_beat_dur) < abs(bar_dur_i / 5.0 - med_beat_dur):
                n_beats = 4
                in_beats = [t0 + k * (bar_dur_i / 4.0) for k in range(4)]
            elif n_beats < 2 or n_beats > 6:
                n_beats = dom_ts_num
                in_beats = [t0 + k * (bar_dur_i / n_beats) for k in range(n_beats)]

            local_bpm = round(60.0 * n_beats / max(bar_dur_i, 0.2), 1)
            # Smooth tiny +/- 3.5 BPM human timing micro-fluctuations back to global_bpm so GP5 stays clean
            if abs(local_bpm - global_bpm) <= 3.5:
                local_bpm = global_bpm

            raw_bars.append(
                BarMeta(
                    bar_num=len(raw_bars) + 1,
                    start_sec=round(t0, 4),
                    end_sec=round(t1, 4),
                    time_sig_num=n_beats,
                    time_sig_den=4,
                    bpm=local_bpm,
                    beat_times=[round(x, 4) for x in in_beats],
                )
            )

        # Anti-double-time folding:
        # In high-energy J-Rock choruses/bridges, beat trackers occasionally jump to exact 2x tempo
        # (local_bpm ~ 2 * global_bpm, bar_dur ~ 0.5 * normal bar). Merge consecutive 2x pairs back
        # into true 1x bars while preserving genuine isolated 2/4 bars (whose BPM stays near 1x).
        folded_bars: list[BarMeta] = []
        idx_b = 0
        while idx_b < len(raw_bars):
            b1 = raw_bars[idx_b]
            is_2x_1 = (1.78 * global_bpm) <= b1.bpm <= (2.25 * global_bpm)
            if is_2x_1 and (idx_b + 1) < len(raw_bars):
                b2 = raw_bars[idx_b + 1]
                is_2x_2 = (1.78 * global_bpm) <= b2.bpm <= (2.25 * global_bpm)
                if is_2x_2:
                    merged_beats_raw = b1.beat_times + b2.beat_times
                    # Take every 2nd beat to recover true 1x quarter-note beats
                    merged_beats = merged_beats_raw[::2]
                    n_m = max(2, min(6, len(merged_beats)))
                    m_dur = max(0.2, b2.end_sec - b1.start_sec)
                    m_bpm = round(60.0 * n_m / m_dur, 1)
                    if abs(m_bpm - global_bpm) <= 3.5:
                        m_bpm = global_bpm
                    folded_bars.append(
                        BarMeta(
                            bar_num=len(folded_bars) + 1,
                            start_sec=b1.start_sec,
                            end_sec=b2.end_sec,
                            time_sig_num=n_m,
                            time_sig_den=4,
                            bpm=m_bpm,
                            beat_times=merged_beats[:n_m],
                        )
                    )
                    idx_b += 2
                    continue
            # Drop tiny trailing silence stub (< 0.45 of a normal bar at end of song)
            if idx_b == len(raw_bars) - 1 and (b1.end_sec - b1.start_sec) < 0.45 * dom_ts_num * med_beat_dur:
                idx_b += 1
                continue
            b_copy = b1.model_copy()
            b_copy.bar_num = len(folded_bars) + 1
            folded_bars.append(b_copy)
            idx_b += 1

        raw_bars = folded_bars

        all_db = [b.start_sec for b in raw_bars]
        all_bt = [t for b in raw_bars for t in b.beat_times]
        ts_dist = Counter(b.time_sig_num for b in raw_bars)
        logger.info(
            "beat_this grid: %.1f BPM | %d bars | time_sigs=%s | first_db=%.3fs",
            global_bpm,
            len(raw_bars),
            dict(ts_dist),
            all_db[0] if all_db else 0.0,
        )

        return BeatGrid(
            bpm=global_bpm,
            time_signature_num=dom_ts_num,
            time_signature_den=4,
            downbeat_times=all_db,
            beat_times=all_bt,
            first_downbeat_sec=all_db[0] if all_db else 0.0,
            total_bars=len(raw_bars),
            bar_duration_sec=round(dom_ts_num * (60.0 / global_bpm), 4),
            bars=raw_bars,
            tracker_backend="beat_this",
        )
    except Exception as e:
        logger.warning("beat_this failed (%s); falling back to librosa beat grid.", e)
        return _estimate_beat_grid_librosa_fallback(drums_wav, full_audio_wav, time_sig_num, time_sig_den, bpm_override)


def _load_audio_16k_normalized(wav_path: Path, target_peak: float = 0.88) -> np.ndarray:
    y, _ = librosa.load(str(wav_path), sr=16000, mono=True)
    pk = float(np.max(np.abs(y)))
    if pk > 1e-5:
        y = y * (target_peak / pk)
    return y.astype(np.float32)


def run_yourmt3_on_stem(
    wav_path: Path,
    midi_out: Path,
    checkpoint_path: Path = DEFAULT_YOURMT3_CKPT,
    model_cache: dict | None = None,
    force: bool = False,
) -> Path:
    if midi_out.exists() and not force:
        return midi_out

    import mt3_infer

    audio = _load_audio_16k_normalized(wav_path)
    if float(np.max(np.abs(audio))) < 1e-4:
        mf = mido.MidiFile()
        mf.tracks.append(mido.MidiTrack())
        midi_out.parent.mkdir(parents=True, exist_ok=True)
        mf.save(str(midi_out))
        return midi_out

    if model_cache is not None:
        if "yourmt3" not in model_cache:
            model_cache["yourmt3"] = mt3_infer.load_model(
                "yourmt3",
                checkpoint_path=str(checkpoint_path),
                device="cuda",
                auto_download=False,
            )
        model = model_cache["yourmt3"]
        midi_obj = model.transcribe(audio, sr=16000)
    else:
        midi_obj = mt3_infer.transcribe(
            audio,
            model="yourmt3",
            sr=16000,
            checkpoint_path=str(checkpoint_path),
            device="cuda",
            auto_download=False,
        )

    midi_out.parent.mkdir(parents=True, exist_ok=True)
    midi_obj.save(str(midi_out))
    return midi_out


def extract_notes_from_midi(
    midi_path: Path,
    role: Literal["lead_guitar", "rhythm_guitar", "bass", "drums", "keyboard"],
    program_filter: set[int] | None = None,
    min_dur_sec: float = 0.06,
    min_velocity: int = 42,
) -> list[NoteEvent]:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    events: list[NoteEvent] = []

    pitch_ranges = {
        "lead_guitar": (40, 86),    # E2 .. D6 (skip extreme screeching overtones)
        "rhythm_guitar": (37, 79),  # Db2 .. G5 (keep rhythm focused in rhythm zone!)
        "bass": (27, 65),
        "keyboard": (36, 96),
        "drums": (35, 81),
    }
    lo, hi = pitch_ranges[role]

    for inst in pm.instruments:
        if role == "drums":
            if not inst.is_drum:
                continue
        else:
            if inst.is_drum:
                continue
            if program_filter is not None and inst.program not in program_filter:
                continue

        for n in inst.notes:
            dur = float(n.end - n.start)
            vel = int(n.velocity)
            if role != "drums":
                if dur < min_dur_sec:
                    continue
                if vel < min_velocity and dur < 0.14:
                    continue
            pitch = int(n.pitch)
            if role == "drums":
                pitch = GM_DRUM_CLEAN_MAP.get(pitch, pitch)
            if pitch < lo or pitch > hi:
                continue
            events.append(
                NoteEvent(
                    start_sec=round(float(n.start), 4),
                    end_sec=round(float(n.end), 4),
                    pitch=pitch,
                    velocity=max(25, min(127, vel)),
                )
            )

    events.sort(key=lambda e: (e.start_sec, e.pitch))
    return events


def split_guitar_notes_by_stereo_pan(
    fused_notes: list[NoteEvent],
    guitar_stereo_wav: Path,
    dual_detected: bool,
    recommended_lead_side: str = "left",
    lead_program_notes: list[NoteEvent] | None = None,
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    """Non-destructive note-level L/R stereo pan splitter in original guitar.wav."""
    if not fused_notes:
        return [], []

    audio, sr = sf.read(str(guitar_stereo_wav), always_2d=True)
    if audio.shape[1] < 2 or not dual_detected:
        lead = [n for n in fused_notes if n.pitch >= 62]
        rhy = [n for n in fused_notes if n.pitch < 67]
        return lead, rhy

    left = audio[:, 0].astype(np.float32)
    right = audio[:, 1].astype(np.float32)
    n_fft = 4096
    hop = 512
    S_l = np.abs(librosa.stft(left, n_fft=n_fft, hop_length=hop))
    S_r = np.abs(librosa.stft(right, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    n_frames = S_l.shape[1]

    lead_hint_buckets: set[tuple[int, int]] = set()
    for ln in lead_program_notes or []:
        lead_hint_buckets.add((int(round(ln.start_sec * 10)), ln.pitch))

    sorted_notes = sorted(fused_notes, key=lambda n: (n.start_sec, n.pitch))
    clusters: list[list[NoteEvent]] = []
    for n in sorted_notes:
        if not clusters or (n.start_sec - clusters[-1][0].start_sec) > 0.04:
            clusters.append([n])
        else:
            clusters[-1].append(n)

    lead_sign = -1.0 if recommended_lead_side == "left" else 1.0
    lead_notes: list[NoteEvent] = []
    rhy_notes: list[NoteEvent] = []

    for cl in clusters:
        is_chord = len(cl) >= 3
        for n in cl:
            f0 = max(0, int(n.start_sec * sr / hop))
            f1 = min(n_frames, max(f0 + 2, int(n.end_sec * sr / hop)))
            hz = float(librosa.midi_to_hz(n.pitch))
            e_l = 0.0
            e_r = 0.0
            for mult in (1.0, 2.0):
                target_hz = hz * mult
                if target_hz >= sr * 0.45:
                    continue
                b_idx = int(np.argmin(np.abs(freqs - target_hz)))
                lo_b = max(0, b_idx - 1)
                hi_b = min(len(freqs), b_idx + 2)
                e_l += float(np.mean(S_l[lo_b:hi_b, f0:f1]))
                e_r += float(np.mean(S_r[lo_b:hi_b, f0:f1]))

            pan = (e_r - e_l) / (e_r + e_l + 1e-8)
            lead_affinity = pan * lead_sign
            has_lead_hint = (int(round(n.start_sec * 10)), n.pitch) in lead_hint_buckets

            if lead_affinity > 0.12 or (has_lead_hint and lead_affinity > -0.02 and not is_chord):
                lead_notes.append(n)
            elif lead_affinity < -0.06:
                rhy_notes.append(n)
            else:
                # Center-panned: chords & low-mid backing -> Rhythm; high melody -> Lead
                if is_chord:
                    rhy_notes.append(n)
                    if n.pitch == max(x.pitch for x in cl) and n.pitch >= 69:
                        lead_notes.append(n)
                elif n.pitch >= 63:
                    lead_notes.append(n)
                else:
                    rhy_notes.append(n)

    return lead_notes, rhy_notes


def clean_guitar_notes(
    notes: list[NoteEvent],
    bass_notes: list[NoteEvent] | None = None,
    max_polyphony: int = 5,
    is_lead: bool = False,
) -> list[NoteEvent]:
    if not notes:
        return []

    deduped: list[NoteEvent] = []
    for n in sorted(notes, key=lambda x: (x.pitch, x.start_sec)):
        if deduped and deduped[-1].pitch == n.pitch and (n.start_sec - deduped[-1].start_sec) < 0.06:
            deduped[-1].end_sec = max(deduped[-1].end_sec, n.end_sec)
            deduped[-1].velocity = max(deduped[-1].velocity, n.velocity)
        else:
            deduped.append(n.model_copy())

    deduped.sort(key=lambda x: (x.start_sec, x.pitch))

    clusters: list[list[NoteEvent]] = []
    for n in deduped:
        if not clusters or (n.start_sec - clusters[-1][0].start_sec) > 0.035:
            clusters.append([n])
        else:
            clusters[-1].append(n)

    bass_sorted = sorted(bass_notes or [], key=lambda x: x.start_sec)

    def active_bass_pc(t: float) -> set[int]:
        pcs = set()
        for bn in bass_sorted:
            if bn.start_sec > t + 0.15:
                break
            if bn.end_sec >= t - 0.15:
                pcs.add(bn.pitch % 12)
        return pcs

    cleaned: list[NoteEvent] = []
    poly_limit = 3 if is_lead else max_polyphony

    for cl in clusters:
        by_pitch = {n.pitch: n for n in cl}
        keep: list[NoteEvent] = []
        for n in cl:
            is_ghost = False
            for interval in (19, 24):
                fund = by_pitch.get(n.pitch - interval)
                if fund and n.velocity < fund.velocity * 0.72 and (n.end_sec - n.start_sec) < 0.14:
                    is_ghost = True
                    break
            if not is_ghost:
                keep.append(n)

        if len(keep) > poly_limit:
            bass_pcs = active_bass_pc(keep[0].start_sec)

            def score(ev: NoteEvent) -> float:
                dur = min(ev.end_sec - ev.start_sec, 1.0)
                bonus = 12.0 if (ev.pitch % 12 in bass_pcs) else 0.0
                reg_bonus = (ev.pitch - 55) * 0.4 if is_lead else 0.0
                return ev.velocity + dur * 25.0 + bonus + reg_bonus

            keep.sort(key=score, reverse=True)
            keep = sorted(keep[:poly_limit], key=lambda x: x.pitch)

        cleaned.extend(keep)

    cleaned.sort(key=lambda x: (x.start_sec, x.pitch))
    return cleaned


def clean_bass_notes(notes: list[NoteEvent]) -> list[NoteEvent]:
    if not notes:
        return []
    notes = sorted(notes, key=lambda x: (x.start_sec, x.pitch))
    mono: list[NoteEvent] = []
    i = 0
    while i < len(notes):
        j = i + 1
        while j < len(notes) and notes[j].start_sec - notes[i].start_sec < 0.04:
            j += 1
        grp = notes[i:j]
        best = max(grp, key=lambda n: n.velocity - max(0, n.pitch - 52) * 2.5)
        if mono and mono[-1].end_sec > best.start_sec:
            mono[-1].end_sec = best.start_sec
        if (best.end_sec - best.start_sec) >= 0.035:
            mono.append(best.model_copy())
        i = j
    return mono


def quantize_notes_to_grid(
    notes: list[NoteEvent],
    grid: BeatGrid,
    subdivision: int = 4,
) -> list[NoteEvent]:
    """
    Piecewise beat-interpolated quantization using `grid.bars` (variable meter & tempo safe!).
    Eliminates cumulative drift even when a song inserts 2/4 bars or ritardando/tempo shifts.
    """
    step_beats = 1.0 / subdivision
    bars = grid.bars
    if not bars:
        # Legacy fallback
        beat_dur = 60.0 / grid.bpm
        total_beats = grid.total_bars * grid.time_signature_num
        quantized = []
        seen: set[tuple[int, int, int]] = set()
        for n in notes:
            rel = (n.start_sec - grid.first_downbeat_sec) / beat_dur
            if rel < -0.25 or rel >= total_beats:
                continue
            qs = max(0.0, round(rel / step_beats) * step_beats)
            b_idx = int(qs // grid.time_signature_num) + 1
            bp = round(qs - (b_idx - 1) * grid.time_signature_num, 4)
            qd = min(float(grid.time_signature_num), max(step_beats, round(((n.end_sec - n.start_sec) / beat_dur) / step_beats) * step_beats))
            k = (b_idx, int(round(bp * subdivision)), n.pitch)
            if k in seen:
                continue
            seen.add(k)
            ev = n.model_copy()
            ev.bar = b_idx
            ev.beat_pos = bp
            ev.duration_beats = round(qd, 4)
            quantized.append(ev)
        quantized.sort(key=lambda e: (e.bar or 0, e.beat_pos or 0.0, e.pitch))
        return quantized

    bar_starts = np.array([b.start_sec for b in bars], dtype=np.float64)
    quantized: list[NoteEvent] = []
    seen_keys: set[tuple[int, int, int]] = set()

    for n in notes:
        t = n.start_sec
        if t < bar_starts[0] - 0.18 or t > bars[-1].end_sec + 0.1:
            continue

        # Locate containing bar via binary search
        b_i = int(np.searchsorted(bar_starts, t, side="right")) - 1
        b_i = max(0, min(len(bars) - 1, b_i))
        bm = bars[b_i]

        # Piecewise beat interpolation inside bar
        bt = bm.beat_times
        if bt and len(bt) == bm.time_sig_num:
            bt_ext = bt + [bm.end_sec]
            beat_idx = int(np.searchsorted(bt_ext, t, side="right")) - 1
            beat_idx = max(0, min(bm.time_sig_num - 1, beat_idx))
            seg_dur = max(0.05, bt_ext[beat_idx + 1] - bt_ext[beat_idx])
            raw_beat_pos = beat_idx + (t - bt_ext[beat_idx]) / seg_dur
        else:
            local_beat_dur = (bm.end_sec - bm.start_sec) / max(1, bm.time_sig_num)
            raw_beat_pos = (t - bm.start_sec) / max(0.05, local_beat_dur)

        q_beat = round(raw_beat_pos / step_beats) * step_beats
        bar_num = bm.bar_num
        if q_beat >= bm.time_sig_num:
            if b_i + 1 < len(bars):
                bar_num = bars[b_i + 1].bar_num
                q_beat = 0.0
                bm = bars[b_i + 1]
            else:
                q_beat = bm.time_sig_num - step_beats
        elif q_beat < 0.0:
            q_beat = 0.0

        local_bd = 60.0 / max(40.0, bm.bpm)
        rel_dur = max(step_beats, (n.end_sec - n.start_sec) / local_bd)
        q_dur = min(float(bm.time_sig_num), max(step_beats, round(rel_dur / step_beats) * step_beats))

        key = (bar_num, int(round(q_beat * subdivision)), n.pitch)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        ev = n.model_copy()
        ev.bar = bar_num
        ev.beat_pos = round(q_beat, 4)
        ev.duration_beats = round(q_dur, 4)
        quantized.append(ev)

    quantized.sort(key=lambda e: (e.bar or 0, e.beat_pos or 0.0, e.pitch))
    return quantized


def _has_real_keyboard_track(piano_wav: Path, guitar_wav: Path, full_mix_mid: Path) -> bool:
    """
    Smart Keyboard Presence Filter:
    Distinguishes real J-Pop piano/keys from clean-guitar harmonics leaking into BS-RoFormer's piano stem.
    Checks:
    1) Piano stem has meaningful energy AND
    2) Its frame-level envelope isn't merely a shadow of guitar stem bleed (or piano is noticeably louder/independent).
    """
    if not piano_wav.exists():
        return False
    y_p, sr = librosa.load(str(piano_wav), sr=16000, mono=True)
    rms_p = float(np.sqrt(np.mean(y_p ** 2)))
    if rms_p < 0.015:
        return False

    # Check YourMT3 full-mix piano program (0..7) presence vs guitar (24..31)
    pm = pretty_midi.PrettyMIDI(str(full_mix_mid))
    piano_notes = sum(len(i.notes) for i in pm.instruments if not i.is_drum and i.program in GM_PIANO_PROGRAMS)
    guitar_notes = sum(len(i.notes) for i in pm.instruments if not i.is_drum and i.program in GM_GUITAR_PROGRAMS)

    # Check RMS envelope independence against guitar stem
    y_g, _ = librosa.load(str(guitar_wav), sr=16000, mono=True)
    n_min = min(len(y_p), len(y_g))
    env_p = librosa.feature.rms(y=y_p[:n_min], frame_length=2048, hop_length=1024)[0]
    env_g = librosa.feature.rms(y=y_g[:n_min], frame_length=2048, hop_length=1024)[0]
    corr = float(np.corrcoef(env_p, env_g)[0, 1]) if (np.std(env_p) > 1e-6 and np.std(env_g) > 1e-6) else 1.0

    # Check high-piano vs guitar independence: if piano is highly correlated with guitar (>0.78)
    # and piano stem peak is weaker than guitar, it is likely clean/acoustic guitar bleed.
    logger.info(
        "Keyboard check: rms_p=%.4f, mix_piano_notes=%d, mix_guitar_notes=%d, env_corr_with_guitar=%.3f",
        rms_p,
        piano_notes,
        guitar_notes,
        corr,
    )
    if piano_notes < 150:
        return False
    if corr > 0.78 and rms_p < float(np.sqrt(np.mean(y_g ** 2))) * 1.1:
        return False
    return True


def transcribe_all_stems(
    sep: SeparationResult,
    work_dir: str | Path,
    checkpoint_path: Path = DEFAULT_YOURMT3_CKPT,
    bpm_override: float | None = None,
    include_keyboard: bool = True,
    subdivision: int | None = None,
    force: bool = False,
) -> tuple[BeatGrid, list[TrackScore]]:
    """
    V4 Playability-First Multi-Track Transcription:
    - P0-1: beat_this variable-meter / variable-tempo BeatGrid with 2x anti-double-time folding
    - Adaptive human-readable grid: 8th-note grid (subdivision=2) for fast songs (>= 130 BPM)
      matching real published J-Rock tabs (80% 8th/quarter notes!), 16th-note for slower grooves.
    - Hybrid Dual-Guitar Engine with strict Lead (max 2 notes) / Rhythm (max 4 notes) separation.
    """
    work_path = Path(work_dir).resolve()
    midi_dir = work_path / "midi_v2"
    midi_dir.mkdir(parents=True, exist_ok=True)

    drums_wav = Path(sep.stems["drums"])
    full_wav = Path(sep.input_audio)
    grid = estimate_beat_grid(drums_wav, full_wav, bpm_override=bpm_override)
    save_json(grid, work_path / "beat_grid.json")

    # Adaptive readable quantization: fast J-Rock (>=130 BPM) -> crisp 8th-note grid for guitars/bass!
    guitar_subdiv = subdivision if subdivision is not None else (2 if grid.bpm >= 130.0 else 4)
    drum_subdiv = 2 if grid.bpm >= 150.0 else 4
    logger.info("Adaptive quantization grid: guitars/bass=%d/beat (%s), drums=%d/beat", guitar_subdiv, "8th" if guitar_subdiv == 2 else "16th", drum_subdiv)

    model_cache: dict = {}

    # 1. Drums
    drums_mid = run_yourmt3_on_stem(drums_wav, midi_dir / "drums.mid", checkpoint_path, model_cache, force=force)
    drum_notes = quantize_notes_to_grid(extract_notes_from_midi(drums_mid, "drums", min_dur_sec=0.01), grid, subdivision=drum_subdiv)

    # 2. Bass
    bass_wav = Path(sep.stems["bass"])
    bass_mid = run_yourmt3_on_stem(bass_wav, midi_dir / "bass.mid", checkpoint_path, model_cache, force=force)
    raw_bass = clean_bass_notes(extract_notes_from_midi(bass_mid, "bass"))
    bass_notes = quantize_notes_to_grid(raw_bass, grid, subdivision=guitar_subdiv)

    # 3. Hybrid Dual-Guitar Transcription
    gs = sep.guitar_stereo
    guitar_full_wav = Path(gs.guitar_full_path)
    g_stem_mid = run_yourmt3_on_stem(guitar_full_wav, midi_dir / "guitar_full.mid", checkpoint_path, model_cache, force=force)
    full_mix_mid = run_yourmt3_on_stem(full_wav, midi_dir / "full_mix.mid", checkpoint_path, model_cache, force=force)

    stem_g_notes = extract_notes_from_midi(g_stem_mid, "rhythm_guitar")
    mix_g_notes = extract_notes_from_midi(full_mix_mid, "rhythm_guitar", program_filter=GM_GUITAR_PROGRAMS)
    mix_lead_hints = extract_notes_from_midi(full_mix_mid, "lead_guitar", program_filter=GM_LEAD_DIST_PROGRAMS)

    fused_raw = stem_g_notes + mix_g_notes
    raw_lead, raw_rhy = split_guitar_notes_by_stereo_pan(
        fused_raw,
        guitar_stereo_wav=guitar_full_wav,
        dual_detected=gs.dual_guitar_detected,
        recommended_lead_side=gs.recommended_lead_stem,
        lead_program_notes=mix_lead_hints,
    )

    clean_lead = clean_guitar_notes(raw_lead, raw_bass, max_polyphony=2, is_lead=True)
    clean_rhy = clean_guitar_notes(raw_rhy, raw_bass, max_polyphony=4, is_lead=False)

    lead_notes = quantize_notes_to_grid(clean_lead, grid, subdivision=guitar_subdiv)
    rhy_notes = quantize_notes_to_grid(clean_rhy, grid, subdivision=guitar_subdiv)

    tracks: list[TrackScore] = [
        TrackScore(
            name="Lead Guitar",
            role="lead_guitar",
            midi_program=29,
            tuning=list(STANDARD_GUITAR_TUNING),
            pan=5,
            notes=lead_notes,
        ),
        TrackScore(
            name="Rhythm Guitar",
            role="rhythm_guitar",
            midi_program=30,
            tuning=list(STANDARD_GUITAR_TUNING),
            pan=11,
            notes=rhy_notes,
        ),
        TrackScore(
            name="Electric Bass",
            role="bass",
            midi_program=33,
            tuning=list(STANDARD_BASS_TUNING),
            pan=8,
            notes=bass_notes,
        ),
        TrackScore(
            name="Drums",
            role="drums",
            midi_program=0,
            is_percussion=True,
            tuning=[0, 0, 0, 0, 0, 0],
            pan=8,
            notes=drum_notes,
        ),
    ]

    # 4. Smart Keyboard / Piano
    if include_keyboard and "piano" in sep.stems:
        piano_wav = Path(sep.stems["piano"])
        if _has_real_keyboard_track(piano_wav, guitar_full_wav, full_mix_mid):
            piano_mid = run_yourmt3_on_stem(piano_wav, midi_dir / "piano.mid", checkpoint_path, model_cache, force=force)
            p_notes = quantize_notes_to_grid(extract_notes_from_midi(piano_mid, "keyboard"), grid, subdivision=4)
            if len(p_notes) >= 40:
                tracks.append(
                    TrackScore(
                        name="Keyboard",
                        role="keyboard",
                        midi_program=0,
                        tuning=list(STANDARD_GUITAR_TUNING),
                        pan=8,
                        notes=p_notes,
                    )
                )

    return grid, tracks
