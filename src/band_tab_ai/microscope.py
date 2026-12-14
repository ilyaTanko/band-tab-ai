"""
V0.8 Agent-Native Microscope, 16th-Note Zoom & J-Rock Smart Audit Engine:
- Second-stage stereo azimuth pan separation (Hard-Left / Center / Hard-Right) + dynamic Lead channel binding
- HMM Dynamic Key-Map & Pre-Transcription Tuning/Capo Recommendation
- Grid Sanity Click-Check (`click_check_B1_16.wav` + drum downbeat alignment score)
- Vocal/Synth Bleed Warning Mask (`[!VOCAL_BLEED?]`)
- Section Repeat & Diff Matrix (prevents LLM copy-paste fatigue on varied Choruses)
- Full-guitar-range (E2=40..E5=76) Pure-Lead CQT + continuous F0 micro-pitch overlay + Pick-Attack Hardness
- On-demand `render_zoom_microscope()` (2-4 bar 16th-note / triplet close-up for solos & chromatic runs)
- J-Rock Smart Audit (local key_map, passing/borrowed/secondary-dominant whitelist, +12/+19st ghost detector)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from .harmony import (
    MAJOR_INTERVALS,
    MINOR_INTERVALS,
    NOTE_NAMES,
    classify_non_diatonic_notes,
    estimate_key_map_from_audio,
    key_for_bar,
    recommend_tuning_and_capo_from_pitches,
    scale_pitch_classes,
)
from .schema import BandScore, BeatGrid, KeySegment, NoteEvent, TrackScore, save_json


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def ensure_44k_wav(audio_path: str | Path, out_wav: str | Path) -> Path:
    """Resample Hi-Res (>=96 kHz) or compressed audio cleanly to 44.1 kHz 24-bit WAV for BS-RoFormer."""
    src = Path(audio_path).resolve()
    dst = Path(out_wav).resolve()
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-ar", "44100", "-c:a", "pcm_s24le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, timeout=120)
    return dst


def pan_subseparate_guitar(
    guitar_wav: str | Path,
    out_dir: str | Path,
    n_fft: int = 4096,
    hop_length: int = 512,
) -> dict[str, Path | float]:
    """
    Second-stage stereo azimuth separation of the isolated guitar stem into:
    - guitar_hard_L.wav (pan > +0.15)
    - guitar_center.wav (|pan| <= 0.15)
    - guitar_hard_R.wav (pan < -0.15)
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    y, sr = sf.read(str(guitar_wav), always_2d=True)
    left = y[:, 0].astype(np.float32)
    right = y[:, 1].astype(np.float32) if y.shape[1] > 1 else left.copy()

    Z_L = librosa.stft(left, n_fft=n_fft, hop_length=hop_length)
    Z_R = librosa.stft(right, n_fft=n_fft, hop_length=hop_length)
    mag_L = np.abs(Z_L)
    mag_R = np.abs(Z_R)
    pan = (mag_L - mag_R) / (mag_L + mag_R + 1e-8)

    mask_L = np.clip((pan - 0.15) / 0.35, 0.0, 1.0)
    mask_R = np.clip((-pan - 0.15) / 0.35, 0.0, 1.0)
    mask_C = np.clip(1.0 - mask_L - mask_R, 0.0, 1.0)

    y_L = librosa.istft(Z_L * mask_L, hop_length=hop_length, length=len(left))
    y_R = librosa.istft(Z_R * mask_R, hop_length=hop_length, length=len(right))
    y_C = librosa.istft(0.5 * (Z_L + Z_R) * mask_C, hop_length=hop_length, length=len(left))

    p_L = out / "guitar_hard_L.wav"
    p_C = out / "guitar_center.wav"
    p_R = out / "guitar_hard_R.wav"
    sf.write(str(p_L), y_L, sr)
    sf.write(str(p_C), y_C, sr)
    sf.write(str(p_R), y_R, sr)

    return {
        "hard_L": p_L,
        "center": p_C,
        "hard_R": p_R,
        "rms_L": round(float(np.sqrt(np.mean(y_L ** 2))), 4),
        "rms_C": round(float(np.sqrt(np.mean(y_C ** 2))), 4),
        "rms_R": round(float(np.sqrt(np.mean(y_R ** 2))), 4),
    }


def scan_stem_presence(stems_dir: str | Path, grid: BeatGrid, threshold: float = 0.015) -> dict:
    """Scan piano.wav & other.wav RMS in 8-bar windows to detect genuine keyboard/synth sections."""
    sdir = Path(stems_dir)
    report: dict[str, dict] = {}
    for stem_name in ("piano.wav", "other.wav"):
        p = sdir / stem_name
        if not p.exists():
            continue
        y, sr = sf.read(str(p), always_2d=True)
        mono = np.mean(y, axis=1).astype(np.float32)
        full_rms = float(np.sqrt(np.mean(mono ** 2)))
        active_windows = []
        for b0 in range(1, grid.total_bars + 1, 8):
            b1 = min(grid.total_bars, b0 + 7)
            a0 = int(grid.bars[b0 - 1].start_sec * sr)
            a1 = int(grid.bars[b1 - 1].end_sec * sr)
            seg = mono[a0:a1]
            r = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
            if r >= threshold:
                active_windows.append({"bars": f"B{b0}-B{b1}", "rms": round(r, 4)})
        report[stem_name] = {
            "full_rms": round(full_rms, 5),
            "active_windows": active_windows,
        }
    return report


def _cqt_semitone_36bpo(sig: np.ndarray, sr: int, fmin_midi: int, n_semi: int, hop: int = 256) -> np.ndarray:
    C = np.abs(
        librosa.cqt(
            sig,
            sr=sr,
            hop_length=hop,
            fmin=float(librosa.midi_to_hz(fmin_midi)),
            n_bins=n_semi * 3,
            bins_per_octave=36,
        )
    )
    return C.reshape(n_semi, 3, -1).max(axis=1).astype(np.float32)


def _cqt_36bpo_raw(sig: np.ndarray, sr: int, fmin_midi: int, n_semi: int, hop: int = 256) -> np.ndarray:
    """High-resolution 3-bins-per-semitone (~33 cent) CQT for smooth F0 micro-pitch tracking."""
    return np.abs(
        librosa.cqt(
            sig,
            sr=sr,
            hop_length=hop,
            fmin=float(librosa.midi_to_hz(fmin_midi)),
            n_bins=n_semi * 3,
            bins_per_octave=36,
        )
    ).astype(np.float32)


def _extract_continuous_f0_midi(
    C_36: np.ndarray,
    fmin_midi: int,
    energy_quantile: float = 0.35,
) -> np.ndarray:
    """
    Extract continuous sub-semitone MIDI pitch trajectory (1/3-semitone + parabolic interpolation)
    from a 36-bpo CQT matrix. Returns NaN where frames are below active melodic energy.
    """
    n_bins, n_frames = C_36.shape
    if n_frames == 0:
        return np.array([], dtype=np.float32)

    # Light harmonic salience boost (subharmonic summation at +36 bins = +12 semitones)
    sal = C_36.copy()
    if n_bins > 36:
        sal[:-36] += 0.30 * C_36[36:]
        sal[36:] = np.maximum(0.0, sal[36:] - 0.45 * C_36[:-36])

    peak_idx = np.argmax(sal, axis=0)
    peak_val = sal[peak_idx, np.arange(n_frames)]
    thresh = max(float(np.quantile(peak_val, energy_quantile)) * 1.15, float(np.max(peak_val)) * 0.16, 1e-4)

    f0_midi = np.full(n_frames, np.nan, dtype=np.float32)
    for t in range(n_frames):
        if peak_val[t] < thresh:
            continue
        k = int(peak_idx[t])
        delta = 0.0
        if 0 < k < n_bins - 1:
            y0, y1, y2 = float(sal[k - 1, t]), float(sal[k, t]), float(sal[k + 1, t])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
        f0_midi[t] = fmin_midi + (k + delta) / 3.0
    return f0_midi


def _compute_pick_flux_envelope(sig: np.ndarray, sr: int, hop: int = 256) -> np.ndarray:
    """High-frequency (1.8k-7.0k Hz) positive spectral flux isolating plectrum pick attacks vs legato H/P."""
    S = np.abs(librosa.stft(sig, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    mask = (freqs >= 1800.0) & (freqs <= 7000.0)
    spec_db = librosa.power_to_db(S[mask, :] ** 2 + 1e-10, ref=np.max)
    flux = np.maximum(0.0, np.diff(spec_db, axis=1, prepend=spec_db[:, :1]))
    return np.mean(flux, axis=0).astype(np.float32)


def scan_guitar_pan_profile(
    yL: np.ndarray,
    yC: np.ndarray,
    yR: np.ndarray,
    sr: int,
    grid: BeatGrid,
    bars_per_window: int = 8,
) -> list[dict]:
    """
    Scan high-frequency (>=300 Hz) energy across Hard-L, Center, and Hard-R per window.
    Detects whether Lead guitar sits in Center OR splits across Hard-L / Hard-R (dual-guitar counterpoint).
    """
    profile = []
    for b0 in range(1, grid.total_bars + 1, bars_per_window):
        b1 = min(grid.total_bars, b0 + bars_per_window - 1)
        s0 = max(0, int(grid.bars[b0 - 1].start_sec * sr))
        s1 = min(len(yC), int(grid.bars[b1 - 1].end_sec * sr))
        if s1 - s0 < 2048:
            continue

        def hi_rms(sig: np.ndarray) -> float:
            S = np.abs(librosa.stft(sig[s0:s1], n_fft=2048, hop_length=512))
            f = librosa.fft_frequencies(sr=sr, n_fft=2048)
            return float(np.sqrt(np.mean(S[f >= 300.0] ** 2)))

        eL, eC, eR = hi_rms(yL), hi_rms(yC), hi_rms(yR)
        dom = "C" if (eC >= eL and eC >= eR) else ("L" if eL >= eR else "R")
        dual_lr = (max(eL, eR) > 1.15 * max(eC, 1e-6)) and (min(eL, eR) > 0.55 * max(eL, eR))
        profile.append({
            "bar_start": b0,
            "bar_end": b1,
            "hi_rms_L": round(eL, 3),
            "hi_rms_C": round(eC, 3),
            "hi_rms_R": round(eR, 3),
            "dominant": dom,
            "dual_lr_counterpoint": dual_lr,
        })
    return profile


def resolve_lead_channel(
    pan_profile: list[dict] | None = None,
    explicit: str = "auto",
    manifest_path: str | Path | None = None,
) -> str:
    """
    Dynamically resolve which sub-separated guitar channel carries the Lead melody:
    returns one of 'center', 'hard_l', 'hard_r', or 'mixed'.
    """
    exp = (explicit or "auto").strip().lower()
    if exp in ("center", "hard_l", "hard_r", "mixed"):
        return exp
    if exp in ("left", "l"):
        return "hard_l"
    if exp in ("right", "r"):
        return "hard_r"

    if pan_profile is None and manifest_path and Path(manifest_path).exists():
        try:
            mdata = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            rec = mdata.get("recommended_lead_channel")
            if rec in ("center", "hard_l", "hard_r", "mixed"):
                return rec
            pan_profile = mdata.get("pan_profile")
        except Exception:
            pan_profile = None

    if not pan_profile:
        return "center"

    dom_counts = Counter(p.get("dominant", "C") for p in pan_profile)
    top_dom, top_n = dom_counts.most_common(1)[0]
    dual_ratio = sum(1 for p in pan_profile if p.get("dual_lr_counterpoint")) / max(1, len(pan_profile))
    if top_dom == "C" and top_n >= 0.45 * len(pan_profile):
        return "center"
    if top_dom == "L" and dual_ratio < 0.7:
        return "hard_l"
    if top_dom == "R" and dual_ratio < 0.7:
        return "hard_r"
    if top_dom == "L":
        return "hard_l"
    if top_dom == "R":
        return "hard_r"
    return "center"


def load_pure_lead_cqt(
    pan_stems_dir: str | Path,
    lead_channel: str,
    t0: float,
    t1: float,
    fmin_midi: int = 40,
    fmax_midi: int = 76,
    hop: int = 256,
    fallback_guitar_wav: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Load & compute subtracted pure-lead CQT and mono target waveform for the bound `lead_channel`.
    Returns (C_lead [n_semi, T], times [T], target_sig, sr).
    """
    pdir = Path(pan_stems_dir)
    n_semi = fmax_midi - fmin_midi + 1
    pL, pC, pR = pdir / "guitar_hard_L.wav", pdir / "guitar_center.wav", pdir / "guitar_hard_R.wav"

    if pL.exists() and pC.exists() and pR.exists():
        yL, sr = sf.read(str(pL), always_2d=True)
        yC, _ = sf.read(str(pC), always_2d=True)
        yR, _ = sf.read(str(pR), always_2d=True)
        sL = np.mean(yL, axis=1).astype(np.float32)
        sC = np.mean(yC, axis=1).astype(np.float32)
        sR = np.mean(yR, axis=1).astype(np.float32)
        s0, s1 = max(0, int(t0 * sr)), min(len(sC), int(t1 * sr))
        if s1 - s0 < 512:
            return np.zeros((n_semi, 1), dtype=np.float32), np.array([t0]), np.zeros(512, dtype=np.float32), sr

        CL = _cqt_semitone_36bpo(sL[s0:s1], sr, fmin_midi, n_semi, hop)
        CC = _cqt_semitone_36bpo(sC[s0:s1], sr, fmin_midi, n_semi, hop)
        CR = _cqt_semitone_36bpo(sR[s0:s1], sr, fmin_midi, n_semi, hop)

        if lead_channel == "hard_l":
            C_lead = np.maximum(0.0, CL - 0.45 * (0.5 * (CC + CR)))
            sig = sL[s0:s1]
        elif lead_channel == "hard_r":
            C_lead = np.maximum(0.0, CR - 0.45 * (0.5 * (CC + CL)))
            sig = sR[s0:s1]
        elif lead_channel == "mixed":
            C_lead = np.maximum(CC, np.maximum(CL, CR))
            sig = 0.5 * (sL[s0:s1] + sR[s0:s1]) + 0.5 * sC[s0:s1]
        else:  # center
            C_lead = np.maximum(0.0, CC - 0.45 * (0.5 * (CL + CR)))
            sig = sC[s0:s1]

        times = librosa.frames_to_time(np.arange(C_lead.shape[1]), sr=sr, hop_length=hop) + t0
        return C_lead, times, sig, sr

    if fallback_guitar_wav and Path(fallback_guitar_wav).exists():
        yg, sr = sf.read(str(fallback_guitar_wav), always_2d=True)
        mono = np.mean(yg, axis=1).astype(np.float32)
        s0, s1 = max(0, int(t0 * sr)), min(len(mono), int(t1 * sr))
        C_lead = _cqt_semitone_36bpo(mono[s0:s1], sr, fmin_midi, n_semi, hop)
        times = librosa.frames_to_time(np.arange(C_lead.shape[1]), sr=sr, hop_length=hop) + t0
        return C_lead, times, mono[s0:s1], sr

    raise FileNotFoundError(f"No pan stems or guitar stem found under {pdir}")


def scan_vocal_bleed_mask(
    stems_dir: str | Path,
    grid: BeatGrid,
    ratio_threshold: float = 1.65,
) -> dict:
    """
    Compare vocals.wav (high-mid 260-3200 Hz) against guitar.wav per bar & 8th-note slot.
    Flags bars/slots where loud singing can bleed residual harmonics into guitar.wav (`[!VOCAL_BLEED?]`).
    """
    sdir = Path(stems_dir)
    v_wav = sdir / "vocals.wav"
    g_wav = sdir / "guitar.wav"
    if not v_wav.exists() or not g_wav.exists():
        return {"flagged_bars": [], "bar_bleed_ratios": {}, "flagged_slots": {}}

    yv, srv = sf.read(str(v_wav), always_2d=True)
    yg, srg = sf.read(str(g_wav), always_2d=True)
    mv = np.mean(yv, axis=1).astype(np.float32)
    mg = np.mean(yg, axis=1).astype(np.float32)
    if srv != srg:
        mv = librosa.resample(mv, orig_sr=srv, target_sr=srg)
        srv = srg

    hop = 512
    Sv = np.abs(librosa.stft(mv, n_fft=2048, hop_length=hop))
    Sg = np.abs(librosa.stft(mg, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=srv, n_fft=2048)
    band = (freqs >= 260.0) & (freqs <= 3200.0)

    ev = np.sqrt(np.mean(Sv[band, :] ** 2, axis=0))
    eg = np.sqrt(np.mean(Sg[band, :] ** 2, axis=0))
    n_f = min(len(ev), len(eg))
    ev, eg = ev[:n_f], eg[:n_f]
    times = librosa.frames_to_time(np.arange(n_f), sr=srv, hop_length=hop)
    v_floor = float(np.percentile(ev, 60)) * 0.8 + 1e-5

    flagged_bars: list[int] = []
    bar_ratios: dict[int, float] = {}
    flagged_slots: dict[int, list[int]] = {}

    for bm in grid.bars:
        idx_b = np.where((times >= bm.start_sec) & (times < bm.end_sec))[0]
        if not len(idx_b):
            continue
        vr = float(np.mean(ev[idx_b]))
        gr = float(np.mean(eg[idx_b])) + 1e-5
        ratio = vr / gr
        bar_ratios[bm.bar_num] = round(ratio, 2)
        if vr >= v_floor and ratio >= ratio_threshold:
            flagged_bars.append(bm.bar_num)

        bd = (bm.end_sec - bm.start_sec) / 8.0
        bad_e: list[int] = []
        for e in range(8):
            idx_e = np.where((times >= bm.start_sec + e * bd) & (times < bm.start_sec + (e + 1) * bd))[0]
            if len(idx_e):
                ve = float(np.mean(ev[idx_e]))
                ge = float(np.mean(eg[idx_e])) + 1e-5
                if ve >= v_floor and (ve / ge) >= ratio_threshold:
                    bad_e.append(e)
        if bad_e:
            flagged_slots[bm.bar_num] = bad_e

    return {
        "flagged_bars": flagged_bars,
        "bar_bleed_ratios": bar_ratios,
        "flagged_slots": flagged_slots,
    }


def scan_section_differences(
    guitar_wav: str | Path,
    grid: BeatGrid,
    block_bars: int = 4,
    repeat_threshold: float = 0.80,
    diff_bar_threshold: float = 0.75,
) -> list[dict]:
    """
    Audio Self-Similarity & Section Diff Scanner:
    Finds repeated 4-bar / 8-bar sections in `guitar.wav` and explicitly highlights any individual
    bars inside those repeated pairs that DIFFER acoustically — preventing LLM copy-paste errors!
    """
    if not Path(guitar_wav).exists() or len(grid.bars) < block_bars * 2:
        return []

    yg, sr = sf.read(str(guitar_wav), always_2d=True)
    mono = np.mean(yg, axis=1).astype(np.float32)
    hop = 512
    C = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=hop)
    oe = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)

    # Represent each bar as a 4-beat x (12 chroma + 1 onset) = 52-dim normalized feature vector
    bar_vecs = np.zeros((len(grid.bars), 52), dtype=np.float32)
    bar_rms = np.zeros(len(grid.bars), dtype=np.float32)
    for i, bm in enumerate(grid.bars):
        qdur = (bm.end_sec - bm.start_sec) / 4.0
        feats = []
        for q in range(4):
            idx = np.where((times >= bm.start_sec + q * qdur) & (times < bm.start_sec + (q + 1) * qdur))[0]
            if len(idx):
                ch = np.mean(C[:, idx], axis=1)
                on = float(np.mean(oe[idx]))
            else:
                ch = np.zeros(12)
                on = 0.0
            feats.append(np.concatenate([ch, [on * 0.25]]))
        vec = np.concatenate(feats).astype(np.float32)
        nrm = float(np.linalg.norm(vec))
        bar_rms[i] = nrm
        bar_vecs[i] = vec / nrm if nrm > 1e-6 else vec

    n_bars = len(grid.bars)
    sim_mat = bar_vecs @ bar_vecs.T  # [n_bars, n_bars]

    pairs: list[dict] = []
    # Scan non-overlapping block_bars windows aligned on block boundaries
    for a0 in range(0, n_bars - block_bars * 2 + 1, block_bars):
        if float(np.mean(bar_rms[a0 : a0 + block_bars])) < 0.2:
            continue
        for b0 in range(a0 + block_bars, n_bars - block_bars + 1, block_bars):
            if float(np.mean(bar_rms[b0 : b0 + block_bars])) < 0.2:
                continue
            bar_sims = [float(sim_mat[a0 + k, b0 + k]) for k in range(block_bars)]
            mean_sim = float(np.mean(bar_sims))
            if mean_sim >= repeat_threshold:
                diff_bars = [
                    {
                        "bar_a": a0 + k + 1,
                        "bar_b": b0 + k + 1,
                        "similarity": round(bar_sims[k], 3),
                    }
                    for k in range(block_bars)
                    if bar_sims[k] < diff_bar_threshold
                ]
                pairs.append({
                    "section_a": f"B{a0 + 1}-B{a0 + block_bars}",
                    "section_b": f"B{b0 + 1}-B{b0 + block_bars}",
                    "mean_similarity": round(mean_sim, 3),
                    "differing_bars": diff_bars,
                    "warning": (
                        f"DO NOT blindly copy-paste! Differing bars: {[d['bar_b'] for d in diff_bars]}"
                        if diff_bars
                        else "High match across all bars in block."
                    ),
                })

    pairs.sort(key=lambda x: (len(x["differing_bars"]) > 0, x["mean_similarity"]), reverse=True)
    return pairs[:24]


def render_click_check(
    audio_wav: str | Path,
    grid: BeatGrid,
    out_dir: str | Path,
    max_bars: int = 16,
    drums_wav: str | Path | None = None,
) -> dict:
    """
    Grid Sanity Check:
    1. Synthesizes a short metronome click overlay (high woodblock on Beat 1, lower click on Beats 2..N)
       mixed with the first `max_bars` of audio so humans/LLMs can verify BPM & downbeat before transcribing.
    2. Computes quantitative beat/downbeat alignment score against drum onset peaks.
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not grid.bars:
        return {"click_wav": None, "click_mp3": None, "alignment_score": 0.0}

    sel_bars = grid.bars[: min(max_bars, len(grid.bars))]
    t_end = sel_bars[-1].end_sec
    y, sr = sf.read(str(audio_wav), always_2d=True)
    mono = np.mean(y, axis=1).astype(np.float32)
    n_sam = min(len(mono), int(round(t_end * sr)))
    if n_sam < sr // 2:
        return {"click_wav": None, "click_mp3": None, "alignment_score": 0.0}

    mix = mono[:n_sam] * 0.55

    def _make_click(freq: float, dur: float = 0.035) -> np.ndarray:
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        return (np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 95.0) * 0.45).astype(np.float32)

    hi_click = _make_click(1650.0)
    lo_click = _make_click(980.0)

    downbeat_times: list[float] = []
    for bm in sel_bars:
        bt = bm.beat_times if bm.beat_times else [
            bm.start_sec + k * ((bm.end_sec - bm.start_sec) / max(1, bm.time_sig_num))
            for k in range(bm.time_sig_num)
        ]
        for idx, t_b in enumerate(bt):
            if idx == 0:
                downbeat_times.append(t_b)
            s0 = int(round(t_b * sr))
            clk = hi_click if idx == 0 else lo_click
            s1 = min(n_sam, s0 + len(clk))
            if 0 <= s0 < s1:
                mix[s0:s1] += clk[: s1 - s0]

    pk = float(np.max(np.abs(mix)))
    if pk > 0.95:
        mix *= 0.95 / pk

    wav_path = out / f"click_check_B1_{len(sel_bars)}.wav"
    sf.write(str(wav_path), mix, sr)
    mp3_path = None
    if shutil.which("ffmpeg"):
        cand = wav_path.with_suffix(".mp3")
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", "160k", str(cand)], check=True, timeout=20)
            mp3_path = str(cand)
        except Exception:
            mp3_path = None

    # Quantitative downbeat alignment against active drum bars (falls back to full audio if intro has no drums)
    ref_sig = mono
    check_bars = sel_bars
    if drums_wav and Path(drums_wav).exists():
        yd, srd = sf.read(str(drums_wav), always_2d=True)
        md = np.mean(yd, axis=1).astype(np.float32)
        if srd != sr:
            md = librosa.resample(md, orig_sr=srd, target_sr=sr)
        # Pick up to 16 bars where drums actually play (RMS > 0.015) so silent piano intros don't report 0%!
        active_drum_bars = [
            bm for bm in grid.bars
            if int(bm.end_sec * sr) <= len(md)
            and float(np.sqrt(np.mean(md[int(bm.start_sec * sr) : int(bm.end_sec * sr)] ** 2))) > 0.015
        ]
        if active_drum_bars:
            ref_sig = md
            check_bars = active_drum_bars[:16]

    hop = 256
    oenv = librosa.onset.onset_strength(y=ref_sig, sr=sr, hop_length=hop)
    ot = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=hop)
    pos_o = oenv[oenv > 0]
    med_o = float(np.median(pos_o)) + 1e-6 if len(pos_o) else 1e-6
    hits = 0
    for bm in check_bars:
        td = bm.beat_times[0] if bm.beat_times else bm.start_sec
        w = (ot >= td - 0.045) & (ot <= td + 0.045)
        if np.any(w) and float(np.max(oenv[w])) >= med_o * 1.4:
            hits += 1
    align_pct = round(100.0 * hits / max(1, len(check_bars)), 1)

    return {
        "click_wav": str(wav_path),
        "click_mp3": mp3_path,
        "bars_checked": len(sel_bars),
        "downbeat_alignment_pct": align_pct,
        "status": "ok" if align_pct >= 65.0 else "warn_verify_downbeat",
    }


def extract_clean_drums_track(
    drums_wav: str | Path,
    grid: BeatGrid,
    out_json: str | Path,
    checkpoint_path: str | Path,
    force: bool = False,
) -> TrackScore:
    """
    Run YourMT3+ directly on isolated drums.wav, map to valid GP7/TuxGuitar drum MIDI pitches,
    deduplicate & quantize cleanly onto a 16th-note bar grid, and save as a ready-to-import TrackScore JSON.
    """
    out_p = Path(out_json).resolve()
    if out_p.exists() and not force:
        return TrackScore.model_validate_json(out_p.read_text(encoding="utf-8"))

    import mt3_infer
    import pretty_midi
    from .transcribe import GM_DRUM_CLEAN_MAP

    valid_gp_drums = {36, 37, 38, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 57}
    y, sr = sf.read(str(drums_wav), always_2d=True)
    mono = np.mean(y, axis=1).astype(np.float32)
    pk = float(np.max(np.abs(mono)))
    if pk > 1e-4:
        mono *= 0.88 / pk
    y16 = librosa.resample(mono, orig_sr=sr, target_sr=16000)

    model = mt3_infer.load_model("yourmt3", checkpoint_path=str(checkpoint_path), device="cuda", auto_download=False)
    mf = model.transcribe(y16, sr=16000)
    tmp_mid = out_p.with_suffix(".mid")
    mf.save(str(tmp_mid))
    pm = pretty_midi.PrettyMIDI(str(tmp_mid))

    seen: set[tuple[int, int, int]] = set()
    drum_notes: list[NoteEvent] = []
    bars = grid.bars
    total_bars = len(bars)

    for inst in pm.instruments:
        for n in inst.notes:
            p = GM_DRUM_CLEAN_MAP.get(n.pitch, n.pitch)
            if p not in valid_gp_drums:
                continue
            bar_found = None
            beat_q = 0.0
            for bm in bars:
                if bm.start_sec - 0.045 <= n.start < bm.end_sec - 0.025:
                    bar_found = bm.bar_num
                    bar_slots = max(4, int(round(bm.time_sig_num * (16 / bm.time_sig_den))))
                    rel = (n.start - bm.start_sec) / max(0.1, bm.end_sec - bm.start_sec)
                    slot = int(round(rel * bar_slots))
                    if slot >= bar_slots:
                        if bar_found < total_bars:
                            bar_found += 1
                            slot = 0
                        else:
                            slot = bar_slots - 1
                    slot = max(0, min(bar_slots - 1, slot))
                    beat_q = slot / 4.0
                    break
            if bar_found is None:
                continue
            key = (bar_found, int(round(beat_q * 4)), p)
            if key in seen:
                continue
            seen.add(key)
            bm_ref = bars[bar_found - 1]
            t0 = round(bm_ref.start_sec + beat_q * ((bm_ref.end_sec - bm_ref.start_sec) / max(1, bm_ref.time_sig_num)), 4)
            drum_notes.append(
                NoteEvent(
                    start_sec=t0,
                    end_sec=round(t0 + 0.15, 4),
                    pitch=p,
                    velocity=min(110, max(72, int(n.velocity))),
                    bar=bar_found,
                    beat_pos=beat_q,
                    duration_beats=0.5,
                )
            )
    drum_notes.sort(key=lambda e: (e.bar or 0, e.beat_pos or 0.0, e.pitch))
    track = TrackScore(
        name="Drums",
        role="drums",
        midi_program=0,
        is_percussion=True,
        tuning=[],
        pan=8,
        notes=drum_notes,
    )
    save_json(track, out_p)
    return track


_LRC_TAG_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_OFFSET_RE = re.compile(r"\[offset:\s*([+-]?\d+)\s*\]", re.IGNORECASE)


def align_lrc_to_bars(
    lrc_path: str | Path,
    grid: BeatGrid,
    out_txt: str | Path | None = None,
) -> dict:
    """
    Parse a standard .lrc lyrics file and align every timestamped lyric line onto the
    song's bar/beat grid so the LLM immediately sees vocal vs instrumental sections
    and syllable density per bar.
    """
    src = Path(lrc_path).resolve()
    raw = src.read_text(encoding="utf-8-sig", errors="replace")

    offset_sec = 0.0
    m_off = _LRC_OFFSET_RE.search(raw)
    if m_off:
        offset_sec = float(m_off.group(1)) / 1000.0

    entries: list[tuple[float, str]] = []
    for line in raw.splitlines():
        tags = list(_LRC_TAG_RE.finditer(line))
        if not tags:
            continue
        text = _LRC_TAG_RE.sub("", line).strip()
        if not text:
            continue
        for m in tags:
            mm = int(m.group(1))
            ss = int(m.group(2))
            frac_s = m.group(3) or "0"
            frac = int(frac_s) / (1000.0 if len(frac_s) == 3 else (100.0 if len(frac_s) == 2 else 10.0))
            t_sec = max(0.0, mm * 60.0 + ss + frac + offset_sec)
            entries.append((t_sec, text))

    entries.sort(key=lambda x: x[0])
    lyrics_by_bar: dict[int, list[str]] = defaultdict(list)
    aligned_rows: list[dict] = []
    txt_lines = [f"# LRC Lyrics Aligned to Beat Grid ({grid.bpm} BPM, {grid.total_bars} bars)"]

    for t_sec, text in entries:
        bar_num = grid.total_bars
        beat_pos = 0.0
        for bm in grid.bars:
            if bm.start_sec <= t_sec < bm.end_sec:
                bar_num = bm.bar_num
                beat_dur = max(0.05, (bm.end_sec - bm.start_sec) / max(1, bm.time_sig_num))
                beat_pos = round((t_sec - bm.start_sec) / beat_dur, 2)
                break
            if t_sec < grid.bars[0].start_sec:
                bar_num = 1
                beat_pos = 0.0
                break
        lyrics_by_bar[bar_num].append(text)
        aligned_rows.append({"bar": bar_num, "beat": round(beat_pos + 1.0, 2), "sec": round(t_sec, 2), "text": text})
        txt_lines.append(f"B{bar_num:3d} (beat {beat_pos + 1.0:4.2f} | {t_sec:6.2f}s): {text}")

    out_path_str: str | None = None
    if out_txt is not None:
        op = Path(out_txt).resolve()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text("\n".join(txt_lines), encoding="utf-8")
        out_path_str = str(op)

    return {
        "lrc_path": str(src),
        "lyrics_bars_txt": out_path_str,
        "line_count": len(aligned_rows),
        "vocal_bars": sorted(lyrics_by_bar.keys()),
        "lyrics_by_bar": {int(k): v for k, v in lyrics_by_bar.items()},
        "rows": aligned_rows,
    }


def render_vocal_cqt_pack(
    vocals_wav: str | Path,
    grid: BeatGrid,
    out_dir: str | Path,
    bars_per_image: int = 16,
    fmin_midi: int = 48,
    fmax_midi: int = 84,
    lyrics_by_bar: dict[int, list[str]] | None = None,
) -> dict:
    """
    Render clean CQT spectrograms (C3..C6) directly from isolated `stems/vocals.wav` so the LLM
    can read both solo vocals AND 2-voice chorus harmonies cleanly without monophonic pYIN dropouts.
    """
    vpath = Path(vocals_wav).resolve()
    if not vpath.exists():
        return {"vocal_png_count": 0, "vocal_pngs": [], "vocal_rms": 0.0}

    y, sr = sf.read(str(vpath), always_2d=True)
    mono = np.mean(y, axis=1).astype(np.float32)
    rms = float(np.sqrt(np.mean(mono ** 2))) if len(mono) else 0.0
    if rms < 0.005:
        return {"vocal_png_count": 0, "vocal_pngs": [], "vocal_rms": round(rms, 5)}

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    n_semi = fmax_midi - fmin_midi + 1
    hop = 256
    pngs: list[str] = []

    for b0 in range(1, grid.total_bars + 1, bars_per_image):
        b1 = min(grid.total_bars, b0 + bars_per_image - 1)
        t0 = grid.bars[b0 - 1].start_sec
        t1 = grid.bars[b1 - 1].end_sec
        s0, s1 = max(0, int(t0 * sr)), min(len(mono), int(t1 * sr))
        if s1 - s0 < 2048:
            continue
        seg = mono[s0:s1]
        if float(np.sqrt(np.mean(seg ** 2))) < 0.004:
            continue

        C = np.abs(
            librosa.cqt(
                seg,
                sr=sr,
                hop_length=hop,
                fmin=float(librosa.midi_to_hz(fmin_midi)),
                n_bins=n_semi,
                bins_per_octave=12,
            )
        )
        times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop) + t0
        db = librosa.amplitude_to_db(C + 1e-6, ref=max(float(np.max(C)), 0.20))

        fig, ax = plt.subplots(1, 1, figsize=(18, 6.2))
        ax.imshow(
            db,
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-30,
            vmax=0,
            extent=[times[0], times[-1], fmin_midi - 0.5, fmax_midi + 0.5],
        )
        for b in range(b0, b1 + 1):
            bm = grid.bars[b - 1]
            ax.axvline(bm.start_sec, color="lime", linewidth=1.2, alpha=0.85)
            has_lyr = bool(lyrics_by_bar and b in lyrics_by_bar)
            lbl = f"B{b}*" if has_lyr else f"B{b}"
            ax.text(bm.start_sec + 0.03, fmax_midi - 1.4, lbl, color="#7df9ff" if has_lyr else "lime", fontsize=9, fontweight="bold")
            for k in range(1, 4):
                bt = bm.start_sec + k * (bm.end_sec - bm.start_sec) / 4.0
                ax.axvline(bt, color="white", linewidth=0.35, linestyle="--", alpha=0.35)

        ax.set_yticks(range(fmin_midi, fmax_midi + 1, 1))
        ax.set_yticklabels(
            [f"{midi_to_name(m)} ({m})" if m % 12 in MAJOR_INTERVALS else "" for m in range(fmin_midi, fmax_midi + 1)],
            fontsize=7.2,
        )
        ax.grid(axis="y", color="cyan", alpha=0.22, linewidth=0.45)
        ax.set_title(f"Isolated Vocal CQT ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)}): Bars {b0}..{b1}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (sec)")

        png_path = out / f"vocal_cqt_B{b0:03d}_{b1:03d}.png"
        fig.tight_layout()
        fig.savefig(png_path, dpi=140)
        plt.close(fig)
        pngs.append(str(png_path))

    return {"vocal_png_count": len(pngs), "vocal_pngs": pngs, "vocal_rms": round(rms, 5)}


def render_pure_lead_pack(
    work_dir: str | Path,
    bars_per_image: int = 8,
    fmin_midi: int = 40,
    fmax_midi: int = 76,
    channels: str = "auto",
    out_dir: str | Path | None = None,
    source_audio_wav: str | Path | None = None,
    lrc_path: str | Path | None = None,
) -> dict:
    """
    V0.8 Full-Range (E2-E5) Adaptive Microscope Pack:
    - Pan sub-separation + dynamic `recommended_lead_channel` binding
    - HMM dynamic `key_map` (modulation tracking) + tuning/capo recommendations
    - Vocal bleed mask (`[!VOCAL_BLEED?]`) overlaid on PNGs & ridge tables
    - Section repeat & diff matrix (prevents copy-paste errors)
    - Click-check audio (`click_check_B1_16.wav`) for grid sanity verification
    - Continuous F0 micro-pitch curve overlay + pick-attack hardness tags (`*` pick / `~` legato)
    """
    work = Path(work_dir).resolve()
    grid = BeatGrid.model_validate_json((work / "beat_grid.json").read_text(encoding="utf-8"))
    stems_dir = work / "stems"
    pan_dir = work / "pan_stems"
    guitar_wav = stems_dir / "guitar.wav"
    bass_wav = stems_dir / "bass.wav"
    pan_info = pan_subseparate_guitar(guitar_wav, pan_dir)

    out = Path(out_dir or (work / "microscope_pack")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    yL, sr = sf.read(str(pan_info["hard_L"]))
    yC, _ = sf.read(str(pan_info["center"]))
    yR, _ = sf.read(str(pan_info["hard_R"]))
    yb, srb = sf.read(str(bass_wav), always_2d=True)
    yb_mono = np.mean(yb, axis=1).astype(np.float32)

    pan_profile = scan_guitar_pan_profile(yL, yC, yR, sr, grid, bars_per_window=bars_per_image)
    pan_by_start = {p["bar_start"]: p for p in pan_profile}
    rec_lead_channel = resolve_lead_channel(pan_profile=pan_profile)

    # Dynamic Key-Map (HMM modulation tracking)
    key_segments = estimate_key_map_from_audio(guitar_wav, grid, bass_wav=bass_wav if bass_wav.exists() else None)
    key_map_dicts = [k.model_dump() for k in key_segments]
    (work / "key_map.json").write_text(json.dumps(key_map_dicts, indent=2, ensure_ascii=False), encoding="utf-8")

    # Vocal Bleed Mask & Section Diff Matrix
    bleed_report = scan_vocal_bleed_mask(stems_dir, grid)
    section_diffs = scan_section_differences(guitar_wav, grid)

    # Grid Sanity Click-Check
    click_ref = Path(source_audio_wav) if source_audio_wav and Path(source_audio_wav).exists() else guitar_wav
    click_report = render_click_check(
        click_ref,
        grid,
        out_dir=out,
        max_bars=min(16, grid.total_bars),
        drums_wav=stems_dir / "drums.wav",
    )

    # Half-bar Bass root table (E1=28..D#3=51)
    Cb = np.abs(librosa.cqt(yb_mono, sr=srb, hop_length=512, fmin=librosa.midi_to_hz(28), n_bins=24, bins_per_octave=12))
    tb = librosa.frames_to_time(np.arange(Cb.shape[1]), sr=srb, hop_length=512)
    bass_lines = ["# Half-bar Bass Fundamentals (E1..D#3) + Local Key"]
    for bm in grid.bars:
        mid = 0.5 * (bm.start_sec + bm.end_sec)
        i1 = np.where((tb >= bm.start_sec + 0.04) & (tb < mid - 0.02))[0]
        i2 = np.where((tb >= mid + 0.02) & (tb < bm.end_sec - 0.04))[0]
        v1 = np.mean(Cb[:, i1], axis=1) if len(i1) else np.zeros(24)
        v2 = np.mean(Cb[:, i2], axis=1) if len(i2) else np.zeros(24)
        p1, p2 = 28 + int(np.argmax(v1)), 28 + int(np.argmax(v2))
        kr, km = key_for_bar(bm.bar_num, key_segments)
        bass_lines.append(
            f"B{bm.bar_num:3d} ({bm.start_sec:6.2f}s) [{kr:2s} {km[:3]}]: H1={midi_to_name(p1):3s}({np.max(v1):4.1f}) | H2={midi_to_name(p2):3s}({np.max(v2):4.1f})"
        )
    bass_txt = out / "bass_roots.txt"
    bass_txt.write_text("\n".join(bass_lines), encoding="utf-8")

    n_semi = fmax_midi - fmin_midi + 1
    hop = 256
    pngs: list[str] = []
    detected_guitar_pitches: list[int] = []
    ridge_lines = [
        f"# Pure-Lead Ridges (Full Guitar Range {midi_to_name(fmin_midi)}..{midi_to_name(fmax_midi)})",
        f"# Recommended Lead Channel: {rec_lead_channel} | Key Map: {[(k.start_bar, k.end_bar, k.key_root, k.mode) for k in key_segments]}",
        "# Markers: '*' = strong pick attack, '~' = soft legato/H-P onset, '[!VB]' = vocal bleed warning",
    ]

    def _fund_salience(mat: np.ndarray) -> np.ndarray:
        f = mat.copy()
        for i in range(n_semi):
            if i + 12 < n_semi:
                f[i] += 0.35 * mat[i + 12]
        for i in range(12, n_semi):
            f[i] = np.maximum(0.0, f[i] - 0.50 * mat[i - 12])
        return f

    for b0 in range(1, grid.total_bars + 1, bars_per_image):
        b1 = min(grid.total_bars, b0 + bars_per_image - 1)
        t0 = grid.bars[b0 - 1].start_sec
        t1 = grid.bars[b1 - 1].end_sec
        s0, s1 = max(0, int(t0 * sr)), min(len(yC), int(t1 * sr))
        if s1 - s0 < 2048:
            continue

        CL_36 = _cqt_36bpo_raw(yL[s0:s1], sr, fmin_midi, n_semi, hop)
        CR_36 = _cqt_36bpo_raw(yR[s0:s1], sr, fmin_midi, n_semi, hop)
        CC_36 = _cqt_36bpo_raw(yC[s0:s1], sr, fmin_midi, n_semi, hop)

        CL = CL_36.reshape(n_semi, 3, -1).max(axis=1)
        CR = CR_36.reshape(n_semi, 3, -1).max(axis=1)
        CC = CC_36.reshape(n_semi, 3, -1).max(axis=1)

        C_pure_C = np.maximum(0.0, CC - 0.45 * (0.5 * (CL + CR)))
        C_pure_L = np.maximum(0.0, CL - 0.45 * (0.5 * (CC + CR)))
        C_pure_R = np.maximum(0.0, CR - 0.45 * (0.5 * (CC + CL)))

        # Pure 36-bpo for continuous F0 bend/slide overlay
        C36_pure_C = np.maximum(0.0, CC_36 - 0.45 * (0.5 * (CL_36 + CR_36)))
        C36_pure_L = np.maximum(0.0, CL_36 - 0.45 * (0.5 * (CC_36 + CR_36)))
        C36_pure_R = np.maximum(0.0, CR_36 - 0.45 * (0.5 * (CC_36 + CL_36)))

        F_C = _fund_salience(C_pure_C)
        F_L = _fund_salience(C_pure_L)
        F_R = _fund_salience(C_pure_R)

        times = librosa.frames_to_time(np.arange(C_pure_C.shape[1]), sr=sr, hop_length=hop) + t0
        pmeta = pan_by_start.get(b0, {"dominant": "C", "dual_lr_counterpoint": False})
        use_3panel = (channels == "all") or (channels == "auto" and (pmeta["dual_lr_counterpoint"] or pmeta["dominant"] != "C"))

        f0_C = _extract_continuous_f0_midi(C36_pure_C, fmin_midi)
        f0_L = _extract_continuous_f0_midi(C36_pure_L, fmin_midi)
        f0_R = _extract_continuous_f0_midi(C36_pure_R, fmin_midi)

        kr0, km0 = key_for_bar(b0, key_segments)
        if use_3panel:
            fig, axes = plt.subplots(4, 1, figsize=(18, 15.5), gridspec_kw={"height_ratios": [3.2, 3.2, 3.2, 1.1]}, sharex=True)
            specs = [
                (axes[0], C_pure_L, f0_L, f"Pure HARD-LEFT Guitar ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)}) | Key≈{kr0} {km0}"),
                (axes[1], C_pure_C, f0_C, f"Pure CENTER Guitar ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)})"),
                (axes[2], C_pure_R, f0_R, f"Pure HARD-RIGHT Guitar ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)})"),
            ]
            onset_sig = yL[s0:s1] if pmeta["dominant"] == "L" else (yR[s0:s1] if pmeta["dominant"] == "R" else yC[s0:s1])
            onset_ax = axes[3]
            png_path = out / f"pure_3ch_B{b0:03d}_{b1:03d}.png"
        else:
            fig, axes = plt.subplots(2, 1, figsize=(18, 9.5), gridspec_kw={"height_ratios": [4.2, 1]}, sharex=True)
            specs = [(axes[0], C_pure_C, f0_C, f"Pure-Center Lead Guitar CQT + F0 Contour ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)}): Bars {b0}..{b1} | Key≈{kr0} {km0}")]
            onset_sig = yC[s0:s1]
            onset_ax = axes[1]
            png_path = out / f"pure_lead_B{b0:03d}_{b1:03d}.png"

        for ax, mat, f0_arr, ttl in specs:
            db = librosa.amplitude_to_db(mat + 1e-6, ref=max(float(np.max(mat)), 0.25))
            ax.imshow(
                db, origin="lower", aspect="auto", cmap="inferno", vmin=-28, vmax=0,
                extent=[times[0], times[-1], fmin_midi - 0.5, fmax_midi + 0.5],
            )
            # Overlay continuous sub-semitone F0 contour (highlights bends, slides & vibrato!)
            if len(f0_arr) == len(times):
                ax.plot(times, f0_arr, color="#7df9ff", linewidth=0.95, alpha=0.82)

            # Shade Vocal Bleed Warning bars lightly so Agent never transcribes singing bleed!
            for b in range(b0, b1 + 1):
                if b in bleed_report["flagged_bars"]:
                    bm = grid.bars[b - 1]
                    ax.axvspan(bm.start_sec, bm.end_sec, color="white", alpha=0.09)
                    if ax is axes[0]:
                        ax.text(bm.start_sec + 0.04, fmin_midi + 0.8, "!VB", color="#ffcc66", fontsize=8, fontweight="bold")

            ax.set_yticks(range(fmin_midi, fmax_midi + 1, 1))
            ax.set_yticklabels(
                [f"{midi_to_name(m)} ({m})" if m % 12 in MAJOR_INTERVALS else "" for m in range(fmin_midi, fmax_midi + 1)],
                fontsize=7.2,
            )
            ax.grid(axis="y", color="cyan", alpha=0.20, linewidth=0.45)
            ax.set_title(ttl, fontsize=11, fontweight="bold")

        pflux = _compute_pick_flux_envelope(onset_sig, sr, hop=hop)
        ot = librosa.frames_to_time(np.arange(len(pflux)), sr=sr, hop_length=hop) + t0
        pflux_med = float(np.median(pflux)) + 1e-6
        onset_ax.plot(ot, pflux, color="orange", linewidth=1.1)
        onset_ax.axhline(pflux_med * 1.65, color="#88ccff", linestyle=":", linewidth=0.8, alpha=0.7)
        onset_ax.set_title(f"High-Freq Pick-Attack Flux (Dominant={pmeta['dominant']} | dashed = strong pick vs legato H/P)", fontsize=9.5)
        onset_ax.set_xlabel("Time (sec)")

        for ax in axes:
            for b in range(b0, b1 + 1):
                bm = grid.bars[b - 1]
                ax.axvline(bm.start_sec, color="lime", linewidth=1.3, alpha=0.9)
                if ax is axes[0]:
                    ax.text(bm.start_sec + 0.03, fmax_midi - 1.2, f"B{b}", color="lime", fontsize=10, fontweight="bold")
                for k in range(1, 8):
                    bt = bm.start_sec + k * (bm.end_sec - bm.start_sec) / 8.0
                    ax.axvline(bt, color="white" if k % 2 == 0 else "gray",
                               linewidth=0.55 if k % 2 == 0 else 0.30, linestyle="--", alpha=0.45)

        fig.tight_layout()
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        pngs.append(str(png_path))

        ridge_lines.append(f"\n=== Bars {b0}..{b1} (Dominant={pmeta['dominant']}, DualLR={pmeta['dual_lr_counterpoint']}, Key={kr0} {km0}) ===")
        for b in range(b0, b1 + 1):
            bm = grid.bars[b - 1]
            bd = (bm.end_sec - bm.start_sec) / 8.0
            vb_slots = set(bleed_report["flagged_slots"].get(b, []))
            for ch_lbl, F_mat in ([("L", F_L), ("C", F_C), ("R", F_R)] if use_3panel else [("C", F_C)]):
                cells = []
                for e in range(8):
                    ws, we = bm.start_sec + e * bd, bm.start_sec + (e + 1) * bd
                    idx = np.where((times >= ws) & (times < we))[0]
                    if not len(idx):
                        cells.append(".")
                        continue
                    v = np.mean(F_mat[:, idx], axis=1)
                    mx = float(np.max(v))
                    if mx < 0.25:
                        cells.append(".")
                        continue
                    midi_p = fmin_midi + int(np.argmax(v))
                    detected_guitar_pitches.append(midi_p)
                    # Tag pick hardness (* strong pick vs ~ soft legato) + vocal bleed warning
                    oi = np.where((ot >= ws - 0.025) & (ot <= ws + 0.035))[0]
                    pk_str = "*" if (len(oi) and float(np.max(pflux[oi])) >= pflux_med * 1.65) else "~"
                    vb_tag = "!" if e in vb_slots else ""
                    cells.append(f"{pk_str}{midi_to_name(midi_p)}({mx:.1f}){vb_tag}")
                ridge_lines.append(f"B{b:3d} {ch_lbl}: " + " | ".join(f"{c:10s}" for c in cells))

    ridge_txt = out / "pure_lead_ridges.txt"
    ridge_txt.write_text("\n".join(ridge_lines), encoding="utf-8")

    # Pre-transcription Tuning & Capo recommendation
    tuning_rec = recommend_tuning_and_capo_from_pitches(detected_guitar_pitches, key_segments)
    stem_presence = scan_stem_presence(stems_dir, grid)

    # Optional LRC lyric-to-bar alignment + Vocal CQT spectrogram pack
    lrc_info = None
    lyrics_by_bar: dict[int, list[str]] | None = None
    if lrc_path and Path(lrc_path).exists():
        lrc_info = align_lrc_to_bars(lrc_path, grid, out_txt=out / "lyrics_bars.txt")
        lyrics_by_bar = lrc_info["lyrics_by_bar"]

    vocal_pack = render_vocal_cqt_pack(
        vocals_wav=stems_dir / "vocals.wav",
        grid=grid,
        out_dir=out,
        bars_per_image=max(12, bars_per_image * 2),
        lyrics_by_bar=lyrics_by_bar,
    )

    return {
        "pan_info": {k: str(v) if isinstance(v, Path) else v for k, v in pan_info.items()},
        "recommended_lead_channel": rec_lead_channel,
        "pan_profile": pan_profile,
        "key_map": key_map_dicts,
        "tuning_recommendation": tuning_rec,
        "click_check": click_report,
        "vocal_bleed_bars": bleed_report["flagged_bars"],
        "section_differences": section_diffs,
        "stem_presence": stem_presence,
        "bass_roots_txt": str(bass_txt),
        "pure_lead_ridges_txt": str(ridge_txt),
        "lyrics_bars_txt": lrc_info["lyrics_bars_txt"] if lrc_info else None,
        "vocal_png_count": vocal_pack["vocal_png_count"],
        "vocal_pngs": vocal_pack["vocal_pngs"],
        "png_count": len(pngs),
        "pngs": pngs,
    }


def render_zoom_microscope(
    work_dir: str | Path,
    bar_start: int,
    bar_end: int,
    channel: str = "auto",
    subdiv: int = 16,
    fmin_midi: int = 40,
    fmax_midi: int = 79,
    out_dir: str | Path | None = None,
) -> dict:
    """
    V0.8 On-Demand High-Resolution Zoom Microscope (`band-tab-ai zoom`):
    Renders a 2-4 bar ultra-sharp close-up with 16th-note (or 12-per-bar triplet!) vertical grids,
    36-bpo CQT + 5-cent continuous F0 bend/slide trajectory, high-freq pick-attack flux subplot,
    vocal-bleed shading, and a per-subdivision numeric pitch + cent-drift + pick-hardness table!
    """
    work = Path(work_dir).resolve()
    grid = BeatGrid.model_validate_json((work / "beat_grid.json").read_text(encoding="utf-8"))
    b0 = max(1, int(bar_start))
    b1 = min(grid.total_bars, max(b0, int(bar_end)))
    subdiv = 12 if int(subdiv) == 12 else (8 if int(subdiv) == 8 else 16)

    lead_ch = resolve_lead_channel(explicit=channel, manifest_path=work / "microscope_manifest.json")
    t0 = grid.bars[b0 - 1].start_sec
    t1 = grid.bars[b1 - 1].end_sec

    pan_dir = work / "pan_stems"
    stems_dir = work / "stems"
    hop = 128  # ~2.9ms temporal resolution for crisp 16th/32nd solos & bends!
    n_semi = fmax_midi - fmin_midi + 1
    C_lead, times, target_sig, sr = load_pure_lead_cqt(
        pan_stems_dir=pan_dir,
        lead_channel=lead_ch,
        t0=t0,
        t1=t1,
        fmin_midi=fmin_midi,
        fmax_midi=fmax_midi,
        hop=hop,
        fallback_guitar_wav=stems_dir / "guitar.wav",
    )
    C36 = _cqt_36bpo_raw(target_sig, sr, fmin_midi, n_semi, hop)
    f0_midi = _extract_continuous_f0_midi(C36, fmin_midi, energy_quantile=0.25)
    pflux = _compute_pick_flux_envelope(target_sig, sr, hop=hop)
    ot = librosa.frames_to_time(np.arange(len(pflux)), sr=sr, hop_length=hop) + t0
    pflux_med = float(np.median(pflux)) + 1e-6

    bleed = scan_vocal_bleed_mask(stems_dir, grid)
    out = Path(out_dir or (work / "zoom_pack")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Render ultra-clean close-up PNG
    fig, axes = plt.subplots(2, 1, figsize=(18, 10.5), gridspec_kw={"height_ratios": [4.6, 1.2]}, sharex=True)
    db = librosa.amplitude_to_db(C_lead + 1e-6, ref=max(float(np.max(C_lead)), 0.25))
    axes[0].imshow(
        db, origin="lower", aspect="auto", cmap="inferno", vmin=-30, vmax=0,
        extent=[times[0], times[-1], fmin_midi - 0.5, fmax_midi + 0.5],
    )
    if len(f0_midi) == len(times):
        axes[0].plot(times, f0_midi, color="#7df9ff", linewidth=1.25, alpha=0.92, label="Continuous F0 (bends/slides)")
        axes[0].legend(loc="upper right", fontsize=8.5, facecolor="black", labelcolor="white")

    axes[0].set_yticks(range(fmin_midi, fmax_midi + 1, 1))
    axes[0].set_yticklabels([f"{midi_to_name(m)} ({m})" for m in range(fmin_midi, fmax_midi + 1)], fontsize=7.0)
    axes[0].grid(axis="y", color="cyan", alpha=0.22, linewidth=0.45)
    axes[0].set_title(
        f"ZOOM Microscope (1/{subdiv} grid) | Bars {b0}..{b1} | Channel={lead_ch} | {midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)}",
        fontsize=11.5, fontweight="bold",
    )

    axes[1].plot(ot, pflux, color="orange", linewidth=1.15)
    axes[1].axhline(pflux_med * 1.65, color="#88ccff", linestyle=":", linewidth=0.9)
    axes[1].set_title("High-Freq Pick-Attack Flux (peaks above dashed line = picked; valleys = legato / H-P / sustain)", fontsize=9.5)
    axes[1].set_xlabel("Time (sec)")

    for ax in axes:
        for b in range(b0, b1 + 1):
            bm = grid.bars[b - 1]
            if b in bleed["flagged_bars"] and ax is axes[0]:
                ax.axvspan(bm.start_sec, bm.end_sec, color="white", alpha=0.08)
            ax.axvline(bm.start_sec, color="lime", linewidth=1.6, alpha=0.95)
            if ax is axes[0]:
                ax.text(bm.start_sec + 0.02, fmax_midi - 0.9, f"B{b}", color="lime", fontsize=11, fontweight="bold")
            for k in range(1, subdiv):
                bt = bm.start_sec + k * (bm.end_sec - bm.start_sec) / float(subdiv)
                is_beat = (k % max(1, subdiv // 4) == 0)
                ax.axvline(
                    bt,
                    color="white" if is_beat else "#bbbbbb",
                    linewidth=0.8 if is_beat else 0.35,
                    linestyle="--",
                    alpha=0.55 if is_beat else 0.30,
                )

    png_path = out / f"zoom_B{b0:03d}_{b1:03d}_{lead_ch}_sub{subdiv}.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    # Numeric table per subdivision slot: pitch + cent drift (detects bends/slides) + pick hardness
    rows: list[str] = [
        f"# ZOOM Table: Bars {b0}..{b1} | Channel={lead_ch} | Subdiv=1/{subdiv}",
        "# Format: [Bar.Beat] Pitch(energy) | F0_drift(cents) | Pick(strong/soft) | Bleed",
    ]
    slot_records: list[dict] = []
    for b in range(b0, b1 + 1):
        bm = grid.bars[b - 1]
        sd = (bm.end_sec - bm.start_sec) / float(subdiv)
        beats_per_bar = float(bm.time_sig_num)
        for s_i in range(subdiv):
            ws, we = bm.start_sec + s_i * sd, bm.start_sec + (s_i + 1) * sd
            beat_num = 1.0 + (s_i / float(subdiv)) * beats_per_bar
            idx = np.where((times >= ws) & (times < we))[0]
            if not len(idx):
                continue
            v = np.mean(C_lead[:, idx], axis=1)
            mx = float(np.max(v))
            top_m = fmin_midi + int(np.argmax(v))
            f0_seg = f0_midi[idx]
            f0_valid = f0_seg[~np.isnan(f0_seg)]
            drift_cents = round(float((f0_valid[-1] - f0_valid[0]) * 100.0), 0) if len(f0_valid) >= 3 else 0.0
            oi = np.where((ot >= ws - 0.015) & (ot <= ws + 0.025))[0]
            pick_val = float(np.max(pflux[oi])) if len(oi) else 0.0
            pick_lbl = "PICK" if pick_val >= pflux_med * 1.65 else "soft"
            vb_flag = b in bleed["flagged_bars"]
            if mx >= 0.18:
                rows.append(
                    f"  B{b:3d}.{beat_num:4.2f} | {midi_to_name(top_m):4s}[{top_m}]({mx:4.2f}) | drift={drift_cents:+5.0f}c | {pick_lbl:4s} | {'!VB' if vb_flag else ''}"
                )
                slot_records.append({
                    "bar": b,
                    "beat": round(beat_num, 3),
                    "note": midi_to_name(top_m),
                    "midi": top_m,
                    "energy": round(mx, 3),
                    "f0_drift_cents": drift_cents,
                    "pick": pick_lbl,
                    "vocal_bleed": vb_flag,
                })

    table_path = out / f"zoom_B{b0:03d}_{b1:03d}_{lead_ch}_sub{subdiv}.txt"
    table_path.write_text("\n".join(rows), encoding="utf-8")

    return {
        "bars": f"B{b0}-B{b1}",
        "lead_channel": lead_ch,
        "subdiv": subdiv,
        "zoom_png": str(png_path),
        "zoom_table_txt": str(table_path),
        "active_slots": len(slot_records),
        "slots": slot_records,
    }


def audit_band_score(
    score: BandScore,
    key_root: str = "C",
    mode: str = "major",
    pan_stems_dir: str | Path | None = None,
    overlay_dir: str | Path | None = None,
    overlay_ranges: list[tuple[int, int, str]] | None = None,
    key_map: list[KeySegment] | None = None,
    lead_channel: str = "auto",
) -> dict:
    """
    V0.8 J-Rock Smart Quality Audit on a BandScore:
    1. Dynamic local-key audit (using score.key_map or provided key_map, falling back to key_root/mode)
    2. J-Rock chromatic classifier: separates legitimate passing/borrowed/secondary-dominant/line-cliche
       notes from unexplained non-diatonic errors & +12/+19st distortion harmonic ghost suspects
    3. Lead-vs-Rhythm minor-2nd half-step clash audit
    4. Dynamic-channel Lead-only exact-pitch CQT hit ratio + cyan-box visual overlay PNGs
    """
    eff_key_map = key_map or score.key_map or None
    lead_track = next((t for t in score.tracks if t.role == "lead_guitar"), None)
    rhy_track = next((t for t in score.tracks if t.role == "rhythm_guitar"), None)

    # Smart J-Rock classification (local key aware!)
    jrock_cls = classify_non_diatonic_notes(
        score=score,
        key_map=eff_key_map,
        fallback_root=key_root,
        fallback_mode=mode,
    )

    # Keep backward-compatible flat `non_diatonic_lead` list (all non-diatonic notes against local key)
    all_non_diatonic = sorted(
        jrock_cls["legitimate"] + jrock_cls["unexplained"],
        key=lambda x: (x["bar"], x["beat"]),
    )

    clash_bars: dict[int, list[str]] = {}
    if lead_track and rhy_track:
        rhy_by_bar_evs: dict[int, list[NoteEvent]] = defaultdict(list)
        for n in rhy_track.notes:
            if n.bar:
                rhy_by_bar_evs[n.bar].append(n)
        for ln in lead_track.notes:
            if not ln.bar:
                continue
            l_s0 = ln.start_sec
            l_s1 = max(ln.end_sec, ln.start_sec + 0.08)
            for rn in rhy_by_bar_evs.get(ln.bar, []):
                r_s0 = rn.start_sec
                r_s1 = max(rn.end_sec, rn.start_sec + 0.08)
                # Only flag genuinely SIMULTANEOUS minor-2nd clashes (1 semitone apart in same octave)
                # Avoid false positives on chord changes later in the bar or sweet Maj7 voicings (11st apart!)
                if min(l_s1, r_s1) - max(l_s0, r_s0) > 0.02:
                    if abs(ln.pitch - rn.pitch) == 1:
                        clash_bars.setdefault(ln.bar, []).append(f"{midi_to_name(ln.pitch)} vs {midi_to_name(rn.pitch)}")
        clash_bars = {b: sorted(set(v)) for b, v in sorted(clash_bars.items())}

    resolved_ch = resolve_lead_channel(
        explicit=lead_channel if lead_channel != "auto" else score.lead_channel,
        manifest_path=(Path(pan_stems_dir).parent / "microscope_manifest.json") if pan_stems_dir else None,
    )

    lead_cqt_hits: dict[str, dict] = {}
    if lead_track and pan_stems_dir:
        pdir = Path(pan_stems_dir)
        if (pdir / "guitar_center.wav").exists() or (pdir / "guitar_hard_L.wav").exists():
            ov_dir = Path(overlay_dir) if overlay_dir else None
            if ov_dir:
                ov_dir.mkdir(parents=True, exist_ok=True)

            ranges = overlay_ranges or [(1, min(8, score.grid.total_bars), "Bars_1_8")]
            fmin_m, fmax_m, hop = 40, 76, 256
            n_semi = fmax_m - fmin_m + 1
            for b0, b1, label in ranges:
                if b0 > score.grid.total_bars:
                    continue
                b1 = min(b1, score.grid.total_bars)
                t0 = score.grid.bars[b0 - 1].start_sec
                t1 = score.grid.bars[b1 - 1].end_sec
                C_lead, times, _sig, _sr = load_pure_lead_cqt(
                    pan_stems_dir=pdir,
                    lead_channel=resolved_ch,
                    t0=t0,
                    t1=t1,
                    fmin_midi=fmin_m,
                    fmax_midi=fmax_m,
                    hop=hop,
                )
                C_fund = C_lead.copy()
                for i in range(n_semi):
                    if i + 12 < n_semi:
                        C_fund[i] += 0.35 * C_lead[i + 12]
                for i in range(12, n_semi):
                    C_fund[i] = np.maximum(0.0, C_fund[i] - 0.50 * C_lead[i - 12])

                seg_notes = [n for n in lead_track.notes if b0 <= (n.bar or 0) <= b1]
                hits = []
                for n in seg_notes:
                    idx = np.where((times >= n.start_sec) & (times < max(n.end_sec, n.start_sec + 0.05)))[0]
                    if not len(idx):
                        continue
                    vec = np.mean(C_fund[:, idx], axis=1)
                    mx = float(np.max(vec)) + 1e-6
                    pi = n.pitch - fmin_m
                    if 0 <= pi < n_semi:
                        hits.append(float(vec[pi] / mx))
                ratio_pct = round(float(np.mean(hits)) * 100.0, 1) if hits else 0.0
                png_out = None
                if ov_dir:
                    fig, ax = plt.subplots(1, 1, figsize=(18, 6.5))
                    db = librosa.amplitude_to_db(C_lead + 1e-6, ref=max(float(np.max(C_lead)), 0.25))
                    ax.imshow(db, origin="lower", aspect="auto", cmap="inferno", vmin=-28, vmax=0,
                              extent=[times[0], times[-1], fmin_m - 0.5, fmax_m + 0.5])
                    for n in seg_notes:
                        ax.add_patch(
                            patches.Rectangle(
                                (n.start_sec, n.pitch - 0.42),
                                max(0.08, n.end_sec - n.start_sec),
                                0.84,
                                linewidth=1.6,
                                edgecolor="cyan",
                                facecolor="none",
                                alpha=0.95,
                            )
                        )
                    ax.set_yticks(range(fmin_m, fmax_m + 1, 1))
                    ax.set_yticklabels([midi_to_name(m) if m % 12 in MAJOR_INTERVALS else "" for m in range(fmin_m, fmax_m + 1)], fontsize=7.5)
                    for b in range(b0, b1 + 1):
                        bm = score.grid.bars[b - 1]
                        ax.axvline(bm.start_sec, color="lime", linewidth=1.2, alpha=0.85)
                        ax.text(bm.start_sec + 0.03, fmax_m - 1.2, f"B{b}", color="lime", fontsize=9.5, fontweight="bold")
                    ax.set_title(
                        f"{label} ({resolved_ch}) — Lead Notes (Cyan) on Pure CQT | Exact-Pitch Hit: {ratio_pct:.1f}%",
                        fontsize=12, fontweight="bold",
                    )
                    ax.set_xlabel("Time (sec)")
                    fig.tight_layout()
                    png_out = str(ov_dir / f"overlay_{label}.png")
                    fig.savefig(png_out, dpi=150)
                    plt.close(fig)
                lead_cqt_hits[label] = {"hit_ratio_pct": ratio_pct, "note_count": len(seg_notes), "overlay_png": png_out}

    key_desc = (
        f"{key_root} {mode}"
        if not eff_key_map
        else ", ".join(f"B{k.start_bar}-{k.end_bar}:{k.key_root} {k.mode}" for k in eff_key_map)
    )

    return {
        "key": key_desc,
        "lead_channel": resolved_ch,
        "non_diatonic_lead_count": len(all_non_diatonic),
        "non_diatonic_lead": all_non_diatonic,
        "jrock_harmony_audit": jrock_cls,
        "half_step_clash_bar_count": len(clash_bars),
        "half_step_clash_bars": clash_bars,
        "lead_cqt_hits": lead_cqt_hits,
    }


def validate_gp_file(gp_path: str | Path) -> dict:
    """Validate that a compiled native .gp archive contains well-formed UTF-8 Content/score.gpif XML."""
    p = Path(gp_path).resolve()
    with zipfile.ZipFile(p, "r") as zf:
        names = zf.namelist()
        if "Content/score.gpif" not in names:
            raise ValueError(f"Missing Content/score.gpif in {p}")
        root = ET.fromstring(zf.read("Content/score.gpif"))
    tracks = [t.findtext("Name") or "" for t in root.findall(".//Tracks/Track")]
    return {
        "file": str(p),
        "size_bytes": p.stat().st_size,
        "tracks": tracks,
        "master_bars": len(root.findall(".//MasterBars/MasterBar")),
        "notes": len(root.findall(".//Notes/Note")),
    }
