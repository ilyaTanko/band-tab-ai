from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np

from .schema import BandScore, EvaluationReport, SectionEvalMetric, TrackScore, save_json


def _synthesize_notes_to_chroma(
    notes_list,
    duration_sec: float,
    sr: int = 22050,
    hop: int = 512,
) -> np.ndarray:
    """
    Build a fast frame-level 12-bin chroma roll directly from NoteEvents (no external synth needed)
    for accurate chroma-cosine comparison against separated audio stems.
    """
    n_frames = max(1, int(np.ceil(duration_sec * sr / hop)))
    roll = np.zeros((12, n_frames), dtype=np.float32)
    for n in notes_list:
        f0 = max(0, int(n.start_sec * sr / hop))
        f1 = min(n_frames, max(f0 + 1, int(n.end_sec * sr / hop)))
        pc = int(n.pitch) % 12
        weight = max(0.2, float(n.velocity) / 127.0)
        roll[pc, f0:f1] += weight
    return roll


def _chroma_cosine(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.shape[1], b.shape[1])
    if n == 0:
        return 0.0
    a_v = a[:, :n]
    b_v = b[:, :n]
    # Sum framewise cosine over active frames
    na = np.linalg.norm(a_v, axis=0)
    nb = np.linalg.norm(b_v, axis=0)
    active = (na > 1e-4) | (nb > 1e-4)
    if not np.any(active):
        return 1.0
    denom = np.maximum(na[active] * nb[active], 1e-8)
    dots = np.sum(a_v[:, active] * b_v[:, active], axis=0)
    return float(np.mean(dots / denom))


def evaluate_self_audio_loop(
    band_score: BandScore,
    guitar_stem_wav: str | Path,
    bars_per_section: int = 8,
    review_threshold: float = 0.58,
) -> EvaluationReport:
    """
    Self-verification loop (works for ANY new song with no reference tab!):
    Compare synthesized guitar tracks chroma against the real separated guitar stem
    every 8 bars, plus compute ergonomic fretboard playability metrics.
    """
    y, sr = librosa.load(str(guitar_stem_wav), sr=22050, mono=True)
    dur = float(len(y) / sr)
    hop = 512
    ref_chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)

    guitar_tracks = [t for t in band_score.tracks if t.role in ("lead_guitar", "rhythm_guitar")]
    all_g_notes = [n for t in guitar_tracks for n in t.notes]
    pred_chroma = _synthesize_notes_to_chroma(all_g_notes, dur, sr=sr, hop=hop)

    overall_cos = _chroma_cosine(ref_chroma, pred_chroma)
    section_metrics: list[SectionEvalMetric] = []
    flagged_bars: list[int] = []

    grid = band_score.grid
    for b0 in range(1, grid.total_bars + 1, bars_per_section):
        b1 = min(grid.total_bars, b0 + bars_per_section - 1)
        t0 = grid.downbeat_times[b0 - 1]
        t1 = min(dur, t0 + (b1 - b0 + 1) * grid.bar_duration_sec)
        f0 = int(t0 * sr / hop)
        f1 = min(ref_chroma.shape[1], int(t1 * sr / hop))
        sec_cos = _chroma_cosine(ref_chroma[:, f0:f1], pred_chroma[:, f0:f1])
        sec_notes = [n for n in all_g_notes if n.bar is not None and b0 <= n.bar <= b1]
        needs_rev = sec_cos < review_threshold and len(sec_notes) > 4
        if needs_rev:
            flagged_bars.extend(range(b0, b1 + 1))
        section_metrics.append(
            SectionEvalMetric(
                bar_start=b0,
                bar_end=b1,
                chroma_cosine=round(sec_cos, 4),
                onset_f1=0.0,
                note_count=len(sec_notes),
                needs_review=needs_rev,
            )
        )

    track_metrics: dict[str, dict[str, float]] = {}
    for t in band_score.tracks:
        m = _fretboard_ergonomics(t)
        m["note_count"] = float(len(t.notes))
        track_metrics[t.name] = m

    return EvaluationReport(
        mode="self_audio_loop",
        bpm_estimated=grid.bpm,
        overall_score=round(overall_cos * 100.0, 2),
        track_metrics=track_metrics,
        section_metrics=section_metrics,
        flagged_bars=flagged_bars,
        notes=[
            f"Overall guitar chroma alignment vs separated stem: {overall_cos*100:.1f}%",
            f"Flagged sections needing review (<{review_threshold*100:.0f}%): {len([s for s in section_metrics if s.needs_review])}/{len(section_metrics)}",
        ],
    )


def _fretboard_ergonomics(track: TrackScore) -> dict[str, float]:
    """Compute guitar/bass tab playability health: average fret span, large jump rate."""
    if track.is_percussion or track.role == "keyboard" or not track.notes:
        return {}
    by_pos: dict[tuple[int, float], list[int]] = defaultdict(list)
    for n in track.notes:
        if n.fret is not None:
            by_pos[(n.bar or 1, n.beat_pos or 0.0)].append(n.fret)

    keys = sorted(by_pos.keys())
    wide_chords = 0
    big_jumps = 0
    max_span_seen = 0
    prev_center = None
    for k in keys:
        fretted = [f for f in by_pos[k] if f > 0]
        if len(fretted) >= 2:
            sp = max(fretted) - min(fretted)
            max_span_seen = max(max_span_seen, sp)
            if sp > 4:
                wide_chords += 1
        center = (sum(fretted) / len(fretted)) if fretted else None
        if center is not None and prev_center is not None and abs(center - prev_center) > 6:
            big_jumps += 1
        if center is not None:
            prev_center = center

    total_events = max(1, len(keys))
    return {
        "events": float(len(keys)),
        "max_span": float(max_span_seen),
        "wide_span_gt4_pct": round(100.0 * wide_chords / total_events, 2),
        "big_jump_gt6_pct": round(100.0 * big_jumps / total_events, 2),
    }


def _parse_gpif_pitches_by_track(gp_path: Path) -> tuple[float, dict[str, list[tuple[int, int]]]]:
    """
    Parse Guitar Pro 7/8 (.gp) `Content/score.gpif` XML to extract reference BPM
    and per-track list of (bar_1based, midi_pitch) for ground-truth benchmarking.
    """
    with zipfile.ZipFile(gp_path, "r") as z:
        root = ET.fromstring(z.read("Content/score.gpif"))

    tempo_node = root.find(".//MasterTrack/Automations/Automation[Type='Tempo']/Value")
    ref_bpm = float(tempo_node.text.split()[0]) if (tempo_node is not None and tempo_node.text) else 120.0

    # Index lookup tables in GPIF
    notes_map: dict[str, int] = {}
    for n in root.findall(".//Notes/Note"):
        nid = n.attrib["id"]
        midi_val = n.findtext(".//Property[@name='Midi']/Number")
        if midi_val is not None:
            notes_map[nid] = int(midi_val)

    beats_map: dict[str, list[int]] = {}
    for b in root.findall(".//Beats/Beat"):
        bid = b.attrib["id"]
        ntext = b.findtext("Notes") or ""
        pitches = [notes_map[x] for x in ntext.split() if x in notes_map]
        beats_map[bid] = pitches

    voices_map: dict[str, list[int]] = {}
    for v in root.findall(".//Voices/Voice"):
        vid = v.attrib["id"]
        btext = v.findtext("Beats") or ""
        pitches = []
        for bid in btext.split():
            pitches.extend(beats_map.get(bid, []))
        voices_map[vid] = pitches

    bars_map: dict[str, list[int]] = {}
    for bar in root.findall(".//Bars/Bar"):
        bar_id = bar.attrib["id"]
        vtext = bar.findtext("Voices") or ""
        pitches = []
        for vid in vtext.split():
            if vid != "-1":
                pitches.extend(voices_map.get(vid, []))
        bars_map[bar_id] = pitches

    track_names = [t.findtext("Name") or f"Track {i}" for i, t in enumerate(root.findall(".//Tracks/Track"))]
    track_bar_pitches: dict[str, list[tuple[int, int]]] = {name: [] for name in track_names}

    for bar_idx, mb in enumerate(root.findall(".//MasterBars/MasterBar"), start=1):
        bar_ids = (mb.findtext("Bars") or "").split()
        for t_i, bar_id in enumerate(bar_ids):
            if t_i < len(track_names):
                for p in bars_map.get(bar_id, []):
                    track_bar_pitches[track_names[t_i]].append((bar_idx, p))

    return ref_bpm, track_bar_pitches


def evaluate_against_reference_gp(
    band_score: BandScore,
    reference_gp: str | Path,
) -> EvaluationReport:
    """
    Benchmark generated BandScore against a real human-made Guitar Pro 7/8 (.gp) score!
    Computes BPM accuracy + bar-aligned chroma F1 (handling constant bar-offset shift automatically).
    """
    ref_bpm, ref_tracks = _parse_gpif_pitches_by_track(Path(reference_gp))

    # Build per-bar 12-dim chroma sets for reference guitars combined vs predicted guitars combined
    ref_g_bars: dict[int, set[int]] = defaultdict(set)
    for tname, items in ref_tracks.items():
        if "guitar" in tname.lower() or "guit" in tname.lower():
            for bar, p in items:
                ref_g_bars[bar].add(p % 12)

    pred_g_bars: dict[int, set[int]] = defaultdict(set)
    for t in band_score.tracks:
        if t.role in ("lead_guitar", "rhythm_guitar"):
            for n in t.notes:
                if n.bar is not None:
                    pred_g_bars[n.bar].add(n.pitch % 12)

    # Find best integer bar offset in [-4 .. +4] (handles count-in / intro silence offset)
    best_offset = 0
    best_f1 = -1.0
    all_ref_bars = sorted(ref_g_bars.keys())

    def compute_bar_chroma_f1(offset: int) -> tuple[float, float, float]:
        tp = fp = fn = 0
        for b in all_ref_bars:
            rset = ref_g_bars.get(b, set())
            pset = pred_g_bars.get(b + offset, set())
            tp += len(rset & pset)
            fp += len(pset - rset)
            fn += len(rset - pset)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    best_stats = (0.0, 0.0, 0.0)
    for off in range(-4, 5):
        pr, rc, f1 = compute_bar_chroma_f1(off)
        if f1 > best_f1:
            best_f1 = f1
            best_offset = off
            best_stats = (pr, rc, f1)

    track_metrics: dict[str, dict[str, float]] = {
        "guitar_vs_reference": {
            "best_bar_offset": float(best_offset),
            "bar_chroma_precision": round(best_stats[0] * 100.0, 2),
            "bar_chroma_recall": round(best_stats[1] * 100.0, 2),
            "bar_chroma_f1": round(best_stats[2] * 100.0, 2),
        }
    }
    for t in band_score.tracks:
        m = _fretboard_ergonomics(t)
        m["note_count"] = float(len(t.notes))
        track_metrics[t.name] = m

    return EvaluationReport(
        mode="reference_gpif",
        bpm_estimated=band_score.grid.bpm,
        bpm_reference=ref_bpm,
        overall_score=round(best_stats[2] * 100.0, 2),
        track_metrics=track_metrics,
        notes=[
            f"BPM: estimated={band_score.grid.bpm} vs reference={ref_bpm} (delta={band_score.grid.bpm - ref_bpm:+.1f})",
            f"Guitar bar-level Pitch-Class F1: {best_stats[2]*100:.1f}% (P={best_stats[0]*100:.1f}%, R={best_stats[1]*100:.1f}%, bar_offset={best_offset:+d})",
        ],
    )
