from __future__ import annotations

import json
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from .schema import BeatGrid

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def _compute_semitone_cqt(
    y: np.ndarray,
    sr: int,
    hop_length: int = 256,
    fmin_midi: int = 40,
    n_semitones: int = 48,
    suppress_harmonics: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute 1-bin-per-semitone CQT magnitude (shape: [n_semitones, T]) with optional
    harmonic-overtone suppression so electric guitar distortion harmonics don't masquerade as chords.
    """
    # Use 3 bins per semitone for sharp pitch resolution, then take local max per semitone
    bpo = 36
    C = np.abs(
        librosa.cqt(
            y,
            sr=sr,
            hop_length=hop_length,
            fmin=float(librosa.midi_to_hz(fmin_midi)),
            n_bins=n_semitones * 3,
            bins_per_octave=bpo,
        )
    )
    # Collapse 3 sub-bins -> 1 semitone bin (peak-preserving)
    semi = np.max(C.reshape(n_semitones, 3, -1), axis=1).astype(np.float32)

    if suppress_harmonics:
        # Subtract expected distortion 2nd (+12st) & 3rd (+19st) overtone leakage from stronger fundamentals
        clean = semi.copy()
        for k in range(n_semitones):
            if k >= 12:
                clean[k] = np.maximum(0.0, clean[k] - 0.55 * semi[k - 12])
            if k >= 19:
                clean[k] = np.maximum(0.0, clean[k] - 0.42 * semi[k - 19])
            if k >= 24:
                clean[k] = np.maximum(0.0, clean[k] - 0.30 * semi[k - 24])
        semi = clean

    times = librosa.frames_to_time(np.arange(semi.shape[1]), sr=sr, hop_length=hop_length)
    return semi, times


def render_cqt_inspection_pack(
    work_dir: str | Path,
    bar_start: int,
    bar_end: int,
    bars_per_image: int = 8,
    out_dir: str | Path | None = None,
) -> dict:
    """
    Render bar-aligned semitone CQT spectrograms (Left Guitar + Right Guitar) + synchronized
    per-8th-note Bass root & L/R Guitar fundamental peak tables for direct AGY visual+numeric transcription.
    """
    work = Path(work_dir).resolve()
    grid = BeatGrid.model_validate_json((work / "beat_grid.json").read_text(encoding="utf-8"))
    out = Path(out_dir or (work / f"cqt_inspect_{bar_start}_{bar_end}")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Load guitar stereo & bass mono
    g_audio, sr = sf.read(str(work / "stems" / "guitar.wav"), always_2d=True)
    b_audio, sr_b = sf.read(str(work / "stems" / "bass.wav"), always_2d=True)
    y_l = g_audio[:, 0].astype(np.float32)
    y_r = g_audio[:, 1].astype(np.float32) if g_audio.shape[1] > 1 else y_l.copy()
    y_b = np.mean(b_audio, axis=1).astype(np.float32)

    # Slice full requested bar range (+0.5s padding)
    bars_sel = [b for b in grid.bars if bar_start <= b.bar_num <= bar_end]
    if not bars_sel:
        raise ValueError(f"No bars in range {bar_start}..{bar_end}")

    t_pad0 = max(0.0, bars_sel[0].start_sec - 0.25)
    t_pad1 = min(len(y_l) / sr, bars_sel[-1].end_sec + 0.25)
    s0, s1 = int(t_pad0 * sr), int(t_pad1 * sr)

    fmin_g = 40  # E2
    n_semi_g = 46  # E2..C#6 (40..85)
    hop = 256

    cqt_l, times = _compute_semitone_cqt(y_l[s0:s1], sr, hop, fmin_g, n_semi_g, suppress_harmonics=True)
    cqt_r, _ = _compute_semitone_cqt(y_r[s0:s1], sr, hop, fmin_g, n_semi_g, suppress_harmonics=True)
    times = times + t_pad0

    # Bass CQT (E1=28 .. G3=55)
    sb0, sb1 = int(t_pad0 * sr_b), int(t_pad1 * sr_b)
    cqt_b, times_b = _compute_semitone_cqt(y_b[sb0:sb1], sr_b, hop, fmin_midi=28, n_semitones=28, suppress_harmonics=True)
    times_b = times_b + t_pad0

    # Onset envelopes for Left & Right guitar
    oe_l = librosa.onset.onset_strength(y=y_l[s0:s1], sr=sr, hop_length=hop)
    oe_r = librosa.onset.onset_strength(y=y_r[s0:s1], sr=sr, hop_length=hop)
    oe_l_med = float(np.median(oe_l)) + 1e-6
    oe_r_med = float(np.median(oe_r)) + 1e-6

    # 1. Estimate global key histogram across this segment (from Bass + Guitar)
    pc_energy = np.zeros(12, dtype=np.float64)
    for k in range(n_semi_g):
        pc_energy[(fmin_g + k) % 12] += float(np.sum(cqt_l[k]) + np.sum(cqt_r[k]))
    for k in range(28):
        pc_energy[(28 + k) % 12] += float(np.sum(cqt_b[k])) * 1.5
    pc_norm = pc_energy / (np.max(pc_energy) + 1e-9)
    top_pcs = sorted([(NOTE_NAMES[i], round(float(pc_norm[i]), 2)) for i in range(12)], key=lambda x: x[1], reverse=True)

    # 2. Generate per-8th-note numeric peak table (zero pixel ambiguity!)
    lines: list[str] = [
        f"# CQT Inspection Table: Bars {bar_start}..{bar_end} | BPM={grid.bpm}",
        f"# Pitch-class energy profile: {top_pcs}",
        "# Format per 8th-note slot: [Bar.Beat] Bass=<note> | L=<onset? top pitches(rel)> | R=<onset? top pitches(rel)>",
        "",
    ]

    max_l = float(np.percentile(cqt_l, 99.5)) + 1e-6
    max_r = float(np.percentile(cqt_r, 99.5)) + 1e-6
    max_b = float(np.percentile(cqt_b, 99.5)) + 1e-6

    for bm in bars_sel:
        bt = bm.beat_times if (bm.beat_times and len(bm.beat_times) == bm.time_sig_num) else [
            bm.start_sec + k * ((bm.end_sec - bm.start_sec) / bm.time_sig_num) for k in range(bm.time_sig_num)
        ]
        bt_ext = bt + [bm.end_sec]
        lines.append(f"=== Bar {bm.bar_num} ({bm.start_sec:.2f}s - {bm.end_sec:.2f}s, {bm.time_sig_num}/{bm.time_sig_den}) ===")
        for b_i in range(bm.time_sig_num):
            t_b0 = bt_ext[b_i]
            t_b1 = bt_ext[b_i + 1]
            t_mid = 0.5 * (t_b0 + t_b1)
            for sub_i, (ts0, ts1) in enumerate([(t_b0, t_mid), (t_mid, t_b1)]):
                beat_label = f"{bm.bar_num}.{b_i + 1}{'' if sub_i == 0 else '+'}"
                # Focus slightly after onset (+15ms..end) to capture steady pitch
                m_g = (times >= ts0 + 0.01) & (times < ts1)
                m_b = (times_b >= ts0 + 0.01) & (times_b < ts1)
                m_on = (times >= ts0 - 0.03) & (times <= ts0 + 0.04)

                # Bass top 1
                if np.any(m_b):
                    bv = np.mean(cqt_b[:, m_b], axis=1) / max_b
                    bi = int(np.argmax(bv))
                    bass_str = f"{midi_name(28 + bi)}({bv[bi]:.2f})" if bv[bi] > 0.12 else "-"
                else:
                    bass_str = "-"

                def fmt_guitar(cqt_arr, max_val, oe_arr, oe_med):
                    if not np.any(m_g):
                        return "-"
                    v = np.mean(cqt_arr[:, m_g], axis=1) / max_val
                    # Local peaks in pitch axis (prevents adjacent-semitone leakage)
                    peaks = []
                    for k in range(len(v)):
                        left_v = v[k - 1] if k > 0 else 0.0
                        right_v = v[k + 1] if k + 1 < len(v) else 0.0
                        if v[k] >= left_v and v[k] >= right_v and v[k] >= 0.16:
                            peaks.append((v[k], fmin_g + k))
                    peaks.sort(reverse=True)
                    on_flag = "*" if (np.any(m_on) and float(np.max(oe_arr[m_on])) > oe_med * 1.9) else " "
                    if not peaks:
                        return f"{on_flag}-"
                    p_str = ",".join(f"{midi_name(m)}[{m}]({val:.2f})" for val, m in peaks[:4])
                    return f"{on_flag}{p_str}"

                l_str = fmt_guitar(cqt_l, max_l, oe_l, oe_l_med)
                r_str = fmt_guitar(cqt_r, max_r, oe_r, oe_r_med)
                lines.append(f"  {beat_label:6s} | Bass={bass_str:10s} | L={l_str:42s} | R={r_str}")

    table_path = out / f"peaks_bars_{bar_start}_{bar_end}.txt"
    table_path.write_text("\n".join(lines), encoding="utf-8")

    # 3. Render ultra-clean bar-aligned CQT PNG images (8 bars per image)
    images: list[str] = []
    for chunk_start in range(bar_start, bar_end + 1, bars_per_image):
        chunk_end = min(bar_end, chunk_start + bars_per_image - 1)
        cbars = [b for b in bars_sel if chunk_start <= b.bar_num <= chunk_end]
        if not cbars:
            continue
        ct0, ct1 = cbars[0].start_sec, cbars[-1].end_sec
        mask = (times >= ct0) & (times <= ct1)
        t_sub = times[mask]
        db_l = librosa.amplitude_to_db(cqt_l[:, mask] + 1e-6, ref=max_l)
        db_r = librosa.amplitude_to_db(cqt_r[:, mask] + 1e-6, ref=max_r)

        fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True, dpi=140)
        for ax, db_mat, title_str in [
            (axes[0], db_l, f"LEFT Guitar (Lead side) CQT | Bars {chunk_start}..{chunk_end} | {grid.bpm} BPM"),
            (axes[1], db_r, f"RIGHT Guitar (Rhythm side) CQT | Bars {chunk_start}..{chunk_end}"),
        ]:
            ax.imshow(
                db_mat,
                origin="lower",
                aspect="auto",
                extent=[ct0, ct1, fmin_g - 0.5, fmin_g + n_semi_g - 0.5],
                vmin=-32,
                vmax=0,
                cmap="magma",
            )
            ax.set_title(title_str, fontsize=11, fontweight="bold")
            # Label every 2 semitones + guitar open strings on Y-axis
            yticks = list(range(fmin_g, fmin_g + n_semi_g, 2))
            ax.set_yticks(yticks)
            ax.set_yticklabels([f"{midi_name(m)}({m})" for m in yticks], fontsize=7.5)
            ax.grid(axis="y", color="white", alpha=0.18, linewidth=0.5)

            # Draw bar lines (cyan solid) & beat lines (white dashed)
            for bm in cbars:
                ax.axvline(bm.start_sec, color="#00ffff", linewidth=1.4, alpha=0.85)
                ax.text(
                    bm.start_sec + 0.03,
                    fmin_g + n_semi_g - 1.8,
                    f"B{bm.bar_num}",
                    color="#00ffff",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.55, pad=1, edgecolor="none"),
                )
                for b_idx, bt_sec in enumerate(bm.beat_times):
                    if b_idx > 0:
                        ax.axvline(bt_sec, color="white", linestyle="--", linewidth=0.6, alpha=0.35)
            ax.axvline(cbars[-1].end_sec, color="#00ffff", linewidth=1.4, alpha=0.85)

        axes[1].set_xlabel("Time (seconds)")
        plt.tight_layout()
        img_path = out / f"cqt_bars_{chunk_start}_{chunk_end}.png"
        fig.savefig(str(img_path))
        plt.close(fig)
        images.append(str(img_path))

    return {"table": str(table_path), "images": images, "key_profile": top_pcs}
