"""
V5 Pure-Lead Microscope & Dual Closed-Loop Audit Engine:
- Second-stage stereo azimuth pan separation (Hard-Left / Center / Hard-Right)
- Full-guitar-range (E2=40..E5=76) Pure-Center Lead CQT (36 bins/oct) + Pick-Attack Onset Envelope
- Stem instrumentation scan (detecting genuine Piano / Synth Pad presence in piano.wav & other.wav)
- Diatonic key audit + Lead-vs-Rhythm minor-2nd half-step clash audit
- Lead-only exact-pitch CQT hit ratio & cyan-box visual overlay PNG verification
- Native UTF-8 .gp ZIP/GPIF XML structural validation
"""
from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from .schema import BandScore, BeatGrid, NoteEvent, TrackScore, save_json

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
MINOR_INTERVALS = {0, 2, 3, 5, 7, 8, 10}


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def scale_pitch_classes(key_root: str = "C", mode: str = "major") -> set[int]:
    norm = key_root.strip().upper().replace("DB", "C#").replace("EB", "D#").replace("GB", "F#").replace("AB", "G#").replace("BB", "A#")
    root_pc = NOTE_NAMES.index(norm) if norm in NOTE_NAMES else 0
    intervals = MINOR_INTERVALS if mode.lower().startswith("min") else MAJOR_INTERVALS
    return {(root_pc + i) % 12 for i in intervals}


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
    - guitar_hard_L.wav (pan > +0.15, typically Rhythm guitar)
    - guitar_center.wav (|pan| <= 0.15, typically Lead guitar)
    - guitar_hard_R.wav (pan < -0.15, typically Arpeggio / second Rhythm guitar)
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


def scan_guitar_pan_profile(
    yL: np.ndarray,
    yC: np.ndarray,
    yR: np.ndarray,
    sr: int,
    grid: BeatGrid,
    bars_per_window: int = 8,
) -> list[dict]:
    """
    Scan high-frequency (>=300 Hz) energy across Hard-L, Center, and Hard-R per 8-bar window.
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
                    rel = (n.start - bm.start_sec) / max(0.1, bm.end_sec - bm.start_sec)
                    slot = int(round(rel * 16))
                    if slot >= 16:
                        if bar_found < total_bars:
                            bar_found += 1
                            slot = 0
                        else:
                            slot = 15
                    slot = max(0, min(15, slot))
                    beat_q = slot / 4.0
                    break
            if bar_found is None:
                continue
            key = (bar_found, int(round(beat_q * 4)), p)
            if key in seen:
                continue
            seen.add(key)
            bm_ref = bars[bar_found - 1]
            t0 = round(bm_ref.start_sec + beat_q * ((bm_ref.end_sec - bm_ref.start_sec) / 4.0), 4)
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


def render_pure_lead_pack(
    work_dir: str | Path,
    bars_per_image: int = 8,
    fmin_midi: int = 40,  # Full guitar range E2 (40) .. E5 (76) so low pedal tones are never clipped!
    fmax_midi: int = 76,
    channels: str = "auto",  # "auto" (adaptive C vs 3-channel L/C/R), "all" (always 3-panel L/C/R), or "center"
    out_dir: str | Path | None = None,
) -> dict:
    """
    Render full-guitar-range (E2-E5) subtracted Pure-Lead CQT spectrograms + Pick-Attack Onset Envelope
    + synchronized Bass root & per-8th-note Pure-Lead ridge text tables for Agent visual transcription.
    Supports both Center-Lead mixes and Dual L/R Counterpoint mixes automatically!
    """
    work = Path(work_dir).resolve()
    grid = BeatGrid.model_validate_json((work / "beat_grid.json").read_text(encoding="utf-8"))
    stems_dir = work / "stems"
    pan_dir = work / "pan_stems"
    pan_info = pan_subseparate_guitar(stems_dir / "guitar.wav", pan_dir)

    out = Path(out_dir or (work / "microscope_pack")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    yL, sr = sf.read(str(pan_info["hard_L"]))
    yC, _ = sf.read(str(pan_info["center"]))
    yR, _ = sf.read(str(pan_info["hard_R"]))
    yb, srb = sf.read(str(stems_dir / "bass.wav"), always_2d=True)
    yb_mono = np.mean(yb, axis=1).astype(np.float32)

    pan_profile = scan_guitar_pan_profile(yL, yC, yR, sr, grid, bars_per_window=bars_per_image)
    pan_by_start = {p["bar_start"]: p for p in pan_profile}

    # Half-bar Bass root table (E1=28..D#3=51)
    Cb = np.abs(librosa.cqt(yb_mono, sr=srb, hop_length=512, fmin=librosa.midi_to_hz(28), n_bins=24, bins_per_octave=12))
    tb = librosa.frames_to_time(np.arange(Cb.shape[1]), sr=srb, hop_length=512)
    bass_lines = ["# Half-bar Bass Fundamentals (E1..D#3)"]
    for bm in grid.bars:
        mid = 0.5 * (bm.start_sec + bm.end_sec)
        i1 = np.where((tb >= bm.start_sec + 0.04) & (tb < mid - 0.02))[0]
        i2 = np.where((tb >= mid + 0.02) & (tb < bm.end_sec - 0.04))[0]
        v1 = np.mean(Cb[:, i1], axis=1) if len(i1) else np.zeros(24)
        v2 = np.mean(Cb[:, i2], axis=1) if len(i2) else np.zeros(24)
        p1, p2 = 28 + int(np.argmax(v1)), 28 + int(np.argmax(v2))
        bass_lines.append(f"B{bm.bar_num:3d} ({bm.start_sec:6.2f}s): H1={midi_to_name(p1):3s}({np.max(v1):4.1f}) | H2={midi_to_name(p2):3s}({np.max(v2):4.1f})")
    bass_txt = out / "bass_roots.txt"
    bass_txt.write_text("\n".join(bass_lines), encoding="utf-8")

    n_semi = fmax_midi - fmin_midi + 1
    hop = 256
    pngs: list[str] = []
    ridge_lines = [f"# Pure-Lead Ridges (Full Guitar Range {midi_to_name(fmin_midi)}..{midi_to_name(fmax_midi)})"]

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

        CL = _cqt_semitone_36bpo(yL[s0:s1], sr, fmin_midi, n_semi, hop)
        CR = _cqt_semitone_36bpo(yR[s0:s1], sr, fmin_midi, n_semi, hop)
        CC = _cqt_semitone_36bpo(yC[s0:s1], sr, fmin_midi, n_semi, hop)

        C_pure_C = np.maximum(0.0, CC - 0.45 * (0.5 * (CL + CR)))
        C_pure_L = np.maximum(0.0, CL - 0.45 * (0.5 * (CC + CR)))
        C_pure_R = np.maximum(0.0, CR - 0.45 * (0.5 * (CC + CL)))

        F_C = _fund_salience(C_pure_C)
        F_L = _fund_salience(C_pure_L)
        F_R = _fund_salience(C_pure_R)

        times = librosa.frames_to_time(np.arange(C_pure_C.shape[1]), sr=sr, hop_length=hop) + t0
        pmeta = pan_by_start.get(b0, {"dominant": "C", "dual_lr_counterpoint": False})
        use_3panel = (channels == "all") or (channels == "auto" and (pmeta["dual_lr_counterpoint"] or pmeta["dominant"] != "C"))

        if use_3panel:
            fig, axes = plt.subplots(4, 1, figsize=(18, 15.5), gridspec_kw={"height_ratios": [3.2, 3.2, 3.2, 1.1]}, sharex=True)
            specs = [
                (axes[0], C_pure_L, f"Pure HARD-LEFT Guitar ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)})"),
                (axes[1], C_pure_C, f"Pure CENTER Guitar ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)})"),
                (axes[2], C_pure_R, f"Pure HARD-RIGHT Guitar ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)})"),
            ]
            onset_sig = yL[s0:s1] if pmeta["dominant"] == "L" else (yR[s0:s1] if pmeta["dominant"] == "R" else yC[s0:s1])
            onset_ax = axes[3]
            png_path = out / f"pure_3ch_B{b0:03d}_{b1:03d}.png"
        else:
            fig, axes = plt.subplots(2, 1, figsize=(18, 9.5), gridspec_kw={"height_ratios": [4.2, 1]}, sharex=True)
            specs = [(axes[0], C_pure_C, f"Pure-Center Lead Guitar CQT ({midi_to_name(fmin_midi)}–{midi_to_name(fmax_midi)}): Bars {b0}..{b1}")]
            onset_sig = yC[s0:s1]
            onset_ax = axes[1]
            png_path = out / f"pure_lead_B{b0:03d}_{b1:03d}.png"

        for ax, mat, ttl in specs:
            db = librosa.amplitude_to_db(mat + 1e-6, ref=max(float(np.max(mat)), 0.25))
            ax.imshow(
                db, origin="lower", aspect="auto", cmap="inferno", vmin=-28, vmax=0,
                extent=[times[0], times[-1], fmin_midi - 0.5, fmax_midi + 0.5],
            )
            ax.set_yticks(range(fmin_midi, fmax_midi + 1, 1))
            ax.set_yticklabels(
                [f"{midi_to_name(m)} ({m})" if m % 12 in MAJOR_INTERVALS else "" for m in range(fmin_midi, fmax_midi + 1)],
                fontsize=7.2,
            )
            ax.grid(axis="y", color="cyan", alpha=0.20, linewidth=0.45)
            ax.set_title(ttl, fontsize=11, fontweight="bold")

        oenv = librosa.onset.onset_strength(y=onset_sig, sr=sr, hop_length=hop)
        ot = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=hop) + t0
        onset_ax.plot(ot, oenv, color="orange", linewidth=1.1)
        onset_ax.set_title(f"Pick-Attack Onset Envelope (Dominant={pmeta['dominant']})", fontsize=9.5)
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

        ridge_lines.append(f"\n=== Bars {b0}..{b1} (Dominant={pmeta['dominant']}, DualLR={pmeta['dual_lr_counterpoint']}) ===")
        for b in range(b0, b1 + 1):
            bm = grid.bars[b - 1]
            bd = (bm.end_sec - bm.start_sec) / 8.0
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
                    cells.append("." if mx < 0.25 else f"{midi_to_name(fmin_midi + int(np.argmax(v)))}({mx:.1f})")
                ridge_lines.append(f"B{b:3d} {ch_lbl}: " + " | ".join(f"{c:8s}" for c in cells))

    ridge_txt = out / "pure_lead_ridges.txt"
    ridge_txt.write_text("\n".join(ridge_lines), encoding="utf-8")

    stem_presence = scan_stem_presence(stems_dir, grid)
    return {
        "pan_info": {k: str(v) if isinstance(v, Path) else v for k, v in pan_info.items()},
        "pan_profile": pan_profile,
        "stem_presence": stem_presence,
        "bass_roots_txt": str(bass_txt),
        "pure_lead_ridges_txt": str(ridge_txt),
        "png_count": len(pngs),
        "pngs": pngs,
    }


def audit_band_score(
    score: BandScore,
    key_root: str = "C",
    mode: str = "major",
    pan_stems_dir: str | Path | None = None,
    overlay_dir: str | Path | None = None,
    overlay_ranges: list[tuple[int, int, str]] | None = None,
) -> dict:
    """
    Run V5 Hard-Gate Quality Audit on a BandScore:
    1. Diatonic key purity audit (flags non-scale Lead notes by bar/beat)
    2. Lead-vs-Rhythm minor-2nd half-step clash audit
    3. Lead-only exact-pitch CQT hit ratio + cyan-box visual overlay PNGs (if pan_stems_dir provided)
    """
    scale_pcs = scale_pitch_classes(key_root, mode)
    lead_track = next((t for t in score.tracks if t.role == "lead_guitar"), None)
    rhy_track = next((t for t in score.tracks if t.role == "rhythm_guitar"), None)

    non_diatonic_lead = []
    if lead_track:
        for n in lead_track.notes:
            if (n.pitch % 12) not in scale_pcs:
                non_diatonic_lead.append({
                    "bar": n.bar,
                    "beat": round((n.beat_pos or 0.0) + 1.0, 2),
                    "note": midi_to_name(n.pitch),
                })

    clash_bars: dict[int, list[str]] = {}
    if lead_track and rhy_track:
        rhy_by_bar: dict[int, set[int]] = defaultdict(set)
        for n in rhy_track.notes:
            if n.bar:
                rhy_by_bar[n.bar].add(n.pitch % 12)
        for n in lead_track.notes:
            if not n.bar:
                continue
            pc = n.pitch % 12
            for rpc in rhy_by_bar.get(n.bar, set()):
                if (pc - rpc) % 12 in (1, 11):
                    clash_bars.setdefault(n.bar, []).append(f"{midi_to_name(n.pitch)} vs {NOTE_NAMES[rpc]}")
        clash_bars = {b: sorted(set(v)) for b, v in sorted(clash_bars.items())}

    lead_cqt_hits: dict[str, dict] = {}
    if lead_track and pan_stems_dir:
        pdir = Path(pan_stems_dir)
        if (pdir / "guitar_center.wav").exists():
            yL, sr = sf.read(str(pdir / "guitar_hard_L.wav"))
            yC, _ = sf.read(str(pdir / "guitar_center.wav"))
            yR, _ = sf.read(str(pdir / "guitar_hard_R.wav"))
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
                s0, s1 = max(0, int(t0 * sr)), min(len(yC), int(t1 * sr))
                CL = _cqt_semitone_36bpo(yL[s0:s1], sr, fmin_m, n_semi, hop)
                CR = _cqt_semitone_36bpo(yR[s0:s1], sr, fmin_m, n_semi, hop)
                CC = _cqt_semitone_36bpo(yC[s0:s1], sr, fmin_m, n_semi, hop)
                C_lead = np.maximum(0.0, CC - 0.45 * (0.5 * (CL + CR)))
                C_fund = C_lead.copy()
                for i in range(n_semi):
                    if i + 12 < n_semi:
                        C_fund[i] += 0.35 * C_lead[i + 12]
                for i in range(12, n_semi):
                    C_fund[i] = np.maximum(0.0, C_fund[i] - 0.50 * C_lead[i - 12])
                times = librosa.frames_to_time(np.arange(C_lead.shape[1]), sr=sr, hop_length=hop) + t0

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
                    ax.set_title(f"{label} — Lead Notes (Cyan) on Pure-Center CQT | Exact-Pitch Hit: {ratio_pct:.1f}%", fontsize=12, fontweight="bold")
                    ax.set_xlabel("Time (sec)")
                    fig.tight_layout()
                    png_out = str(ov_dir / f"overlay_{label}.png")
                    fig.savefig(png_out, dpi=150)
                    plt.close(fig)
                lead_cqt_hits[label] = {"hit_ratio_pct": ratio_pct, "note_count": len(seg_notes), "overlay_png": png_out}

    return {
        "key": f"{key_root} {mode}",
        "non_diatonic_lead_count": len(non_diatonic_lead),
        "non_diatonic_lead": non_diatonic_lead,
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
