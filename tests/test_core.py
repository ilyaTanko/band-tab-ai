from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf

from band_tab_ai.audition import run_audition, synthesize_track
from band_tab_ai.fretboard import solve_track_fretboard
from band_tab_ai.gp_writer import write_band_gp
from band_tab_ai.harness_setup import SUPPORTED_HARNESSES, install_harness_pack
from band_tab_ai.microscope import (
    audit_band_score,
    pan_subseparate_guitar,
    scan_guitar_pan_profile,
    validate_gp_file,
)
from band_tab_ai.schema import (
    BandScore,
    BarMeta,
    BeatGrid,
    NoteEvent,
    STANDARD_BASS_TUNING,
    STANDARD_GUITAR_TUNING,
    SectionTechniqueHint,
    TrackScore,
)


def _make_sample_grid(bpm: float = 120.0, total_bars: int = 2) -> BeatGrid:
    bar_dur = 4.0 * (60.0 / bpm)
    bars = []
    for i in range(total_bars):
        t0 = round(i * bar_dur, 4)
        t1 = round((i + 1) * bar_dur, 4)
        bars.append(
            BarMeta(
                bar_num=i + 1,
                start_sec=t0,
                end_sec=t1,
                time_sig_num=4,
                time_sig_den=4,
                bpm=bpm,
                beat_times=[round(t0 + k * (bar_dur / 4.0), 4) for k in range(4)],
            )
        )
    return BeatGrid(
        bpm=bpm,
        time_signature_num=4,
        time_signature_den=4,
        downbeat_times=[b.start_sec for b in bars],
        beat_times=[t for b in bars for t in b.beat_times],
        first_downbeat_sec=0.0,
        total_bars=total_bars,
        bar_duration_sec=bar_dur,
        bars=bars,
        tracker_backend="test",
    )


def test_native_gp_writer_utf8_and_full_band(tmp_path: Path) -> None:
    """Verify native UTF-8 .gp generation with CJK metadata, all track types & expressive FX."""
    grid = _make_sample_grid(bpm=135.0, total_bars=2)
    lead = TrackScore(
        name="主音吉他 Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.22, pitch=64, velocity=96, bar=1, beat_pos=0.0, duration_beats=0.5, string=2, fret=5, vibrato=True),
            NoteEvent(start_sec=0.22, end_sec=0.44, pitch=65, velocity=96, bar=1, beat_pos=0.5, duration_beats=0.5, string=2, fret=6, slide=True, slide_type="shift"),
            NoteEvent(start_sec=0.44, end_sec=0.66, pitch=67, velocity=98, bar=1, beat_pos=1.0, duration_beats=0.5, string=2, fret=8, bend=True, bend_semitones=1.0),
            NoteEvent(start_sec=0.66, end_sec=1.10, pitch=72, velocity=100, bar=1, beat_pos=1.5, duration_beats=1.0, string=1, fret=8),
        ],
    )
    rhythm = TrackScore(
        name="节奏吉他 Rhythm",
        role="rhythm_guitar",
        midi_program=30,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.44, pitch=48, velocity=90, bar=1, beat_pos=0.0, duration_beats=1.0, string=5, fret=3, palm_mute=True, brush_dir="down"),
            NoteEvent(start_sec=0.0, end_sec=0.44, pitch=55, velocity=90, bar=1, beat_pos=0.0, duration_beats=1.0, string=4, fret=5, palm_mute=True, brush_dir="down"),
        ],
    )
    bass = TrackScore(
        name="电贝斯 Bass",
        role="bass",
        midi_program=33,
        tuning=list(STANDARD_BASS_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.44, pitch=36, velocity=94, bar=1, beat_pos=0.0, duration_beats=1.0, string=3, fret=3),
        ],
    )
    drums = TrackScore(
        name="鼓组 Drums",
        role="drums",
        midi_program=0,
        is_percussion=True,
        tuning=[],
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.2, pitch=36, velocity=100, bar=1, beat_pos=0.0, duration_beats=0.5),
            NoteEvent(start_sec=0.44, end_sec=0.64, pitch=38, velocity=100, bar=1, beat_pos=1.0, duration_beats=0.5),
        ],
    )
    pad = TrackScore(
        name="合成器 Pad",
        role="keyboard",
        midi_program=48,
        tuning=[],
        notes=[
            NoteEvent(start_sec=0.0, end_sec=1.77, pitch=60, velocity=64, bar=1, beat_pos=0.0, duration_beats=4.0),
            NoteEvent(start_sec=0.0, end_sec=1.77, pitch=67, velocity=64, bar=1, beat_pos=0.0, duration_beats=4.0),
        ],
    )

    score = BandScore(
        title="テスト曲 测试乐谱",
        artist="Test Band",
        source_audio="synthetic.wav",
        grid=grid,
        sections=[SectionTechniqueHint(label="前奏 Intro", start_bar=1, end_bar=2, notes_summary="测试段落")],
        tracks=[lead, rhythm, bass, drums, pad],
    )

    gp_out = tmp_path / "test_band.gp"
    write_band_gp(score, gp_out)
    info = validate_gp_file(gp_out)
    assert info["master_bars"] == 2
    assert len(info["tracks"]) == 5
    assert info["tracks"][0] == "主音吉他 Lead"
    assert info["notes"] >= 10


def test_fretboard_hard_playability_guard_rejects_impossible_stretches() -> None:
    """Verify fretboard solver enforces max_span <= 4f even when fed an impossible chord (e.g. F2 + B5)."""
    impossible_chord = TrackScore(
        name="Rhythm",
        role="rhythm_guitar",
        midi_program=30,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=41, velocity=95, bar=1, beat_pos=0.0, duration_beats=1.0),  # F2 (fret 1)
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=48, velocity=95, bar=1, beat_pos=0.0, duration_beats=1.0),  # C3 (fret 3)
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=83, velocity=70, bar=1, beat_pos=0.0, duration_beats=1.0),  # B5 (fret 19!)
        ],
    )
    solved = solve_track_fretboard(impossible_chord, sections=[])
    frets = [n.fret for n in solved.notes if n.fret is not None and n.fret > 0]
    assert len(frets) >= 2
    assert (max(frets) - min(frets)) <= 4


def test_diatonic_and_half_step_clash_audit() -> None:
    """Verify V5 audit accurately flags out-of-key Lead notes and Rhythm-vs-Lead minor-2nd clashes."""
    grid = _make_sample_grid()
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=66, velocity=90, bar=1, beat_pos=0.0, duration_beats=1.0, string=2, fret=7),  # F#4 (non-diatonic!)
            NoteEvent(start_sec=0.5, end_sec=1.0, pitch=60, velocity=90, bar=1, beat_pos=1.0, duration_beats=1.0, string=3, fret=5),  # C4 (clashes with B3!)
        ],
    )
    rhythm = TrackScore(
        name="Rhythm",
        role="rhythm_guitar",
        midi_program=30,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=1.0, pitch=59, velocity=85, bar=1, beat_pos=0.0, duration_beats=2.0, string=3, fret=4),  # B3
        ],
    )
    score = BandScore(title="Audit Test", artist="Test", source_audio="x.wav", grid=grid, sections=[], tracks=[lead, rhythm])
    report = audit_band_score(score, key_root="C", mode="major")
    assert report["non_diatonic_lead_count"] == 1
    assert report["non_diatonic_lead"][0]["note"] == "F#4"
    assert report["half_step_clash_bar_count"] == 1
    assert 1 in report["half_step_clash_bars"]


def test_pan_subseparate_guitar_synthetic_stereo(tmp_path: Path) -> None:
    """Verify stereo azimuth sub-separation isolates Left, Center, and Right sources cleanly."""
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sig_L = 0.5 * np.sin(2 * np.pi * 220.0 * t)   # Hard-left 220 Hz
    sig_C = 0.5 * np.sin(2 * np.pi * 440.0 * t)   # Center 440 Hz
    sig_R = 0.5 * np.sin(2 * np.pi * 880.0 * t)   # Hard-right 880 Hz
    stereo = np.stack([sig_L + sig_C, sig_R + sig_C], axis=1)

    wav_in = tmp_path / "guitar_synth.wav"
    sf.write(str(wav_in), stereo, sr)
    res = pan_subseparate_guitar(wav_in, tmp_path / "pan")
    assert Path(res["hard_L"]).exists()
    assert Path(res["center"]).exists()
    assert Path(res["hard_R"]).exists()
    assert float(res["rms_L"]) > 0.1
    assert float(res["rms_C"]) > 0.1
    assert float(res["rms_R"]) > 0.1


def test_3ch_pan_profile_detects_dual_lr_counterpoint() -> None:
    """Verify 3-channel pan profiler distinguishes Dual L/R Counterpoint from Center Lead."""
    sr = 22050
    grid = _make_sample_grid(bpm=120.0, total_bars=2)
    n = int(grid.bars[-1].end_sec * sr)
    t = np.linspace(0, grid.bars[-1].end_sec, n, endpoint=False, dtype=np.float32)
    yL = 0.5 * np.sin(2 * np.pi * 523.25 * t)  # Loud C5 on Hard-Left
    yR = 0.45 * np.sin(2 * np.pi * 659.25 * t)  # Loud E5 on Hard-Right
    yC = 0.05 * np.sin(2 * np.pi * 440.0 * t)   # Quiet Center
    prof = scan_guitar_pan_profile(yL, yC, yR, sr, grid, bars_per_window=2)
    assert len(prof) == 1
    assert prof[0]["dual_lr_counterpoint"] is True
    assert prof[0]["dominant"] == "L"


def test_audition_synthesis_and_residual_ab_export(tmp_path: Path) -> None:
    """Verify zero-dependency synthesizer & bar-level residual A/B exporter end-to-end."""
    grid = _make_sample_grid(bpm=120.0, total_bars=2)
    lead = TrackScore(
        name="Lead",
        role="lead_guitar",
        midi_program=29,
        tuning=list(STANDARD_GUITAR_TUNING),
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.5, pitch=64, velocity=96, bar=1, beat_pos=0.0, duration_beats=1.0, string=2, fret=5, vibrato=True),
            NoteEvent(start_sec=0.5, end_sec=1.0, pitch=67, velocity=96, bar=1, beat_pos=1.0, duration_beats=1.0, string=2, fret=8),
            NoteEvent(start_sec=2.0, end_sec=3.0, pitch=72, velocity=96, bar=2, beat_pos=0.0, duration_beats=2.0, string=1, fret=8),
        ],
    )
    drums = TrackScore(
        name="Drums",
        role="drums",
        midi_program=0,
        is_percussion=True,
        tuning=[],
        notes=[
            NoteEvent(start_sec=0.0, end_sec=0.2, pitch=36, velocity=100, bar=1, beat_pos=0.0, duration_beats=0.5),
            NoteEvent(start_sec=0.5, end_sec=0.7, pitch=38, velocity=100, bar=1, beat_pos=1.0, duration_beats=0.5),
        ],
    )
    score = BandScore(title="Audition Test", artist="Test", source_audio="x.wav", grid=grid, sections=[], tracks=[lead, drums])

    # Create synthetic "original" center stem matching Bar 1 (E4, G4) but differing on Bar 2 (D4 instead of C5)
    sr = 22050
    wdir = tmp_path / "work"
    (wdir / "pan_stems").mkdir(parents=True)
    (wdir / "stems").mkdir(parents=True)
    ref_lead = synthesize_track(lead, total_sec=4.0, sr=sr)
    # Perturb bar 2 so Bar 2 clearly has higher residual than Bar 1!
    t2 = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    ref_lead[2 * sr : 4 * sr] = 0.25 * np.sin(2 * np.pi * 293.66 * t2)  # D4 instead of C5
    sf.write(str(wdir / "pan_stems" / "guitar_center.wav"), ref_lead, sr)
    sf.write(str(wdir / "stems" / "guitar.wav"), np.stack([ref_lead, ref_lead], axis=1), sr)

    rep = run_audition(score, work_dir=wdir, top_k_windows=1, window_bars=1, sr=sr)
    assert Path(rep["synth_files"]["lead"]).exists()
    assert Path(rep["synth_files"]["full_band"]).exists()
    assert rep["residual_overview_png"] and Path(rep["residual_overview_png"]).exists()
    assert len(rep["top_mismatch_windows"]) == 1
    # Bar 2 (perturbed) MUST rank as the highest-residual bar!
    assert rep["top_mismatch_windows"][0]["bar_start"] == 2
    assert len(rep["ab_clips"]) == 1
    assert Path(rep["ab_clips"][0]["ab_stereo"]).exists()
    assert Path(rep["ab_clips"][0]["sequential_for_llm"]).exists()
    # Verify structured Missing/Extra per-beat diagnostics catch D4 missing & C5 wrong on Bar 2!
    diag_b2 = rep["bar_diagnostics"]["B002_002"]
    assert any(x["note"] == "D4" for x in diag_b2["missing_in_score"])
    assert any(x["note"] == "C5" for x in diag_b2["extra_or_wrong_in_score"])


def test_init_harness_installs_all_profiles(tmp_path: Path) -> None:
    """Verify all 4 Harness adapter packs install cleanly with expected entry files."""
    for h in SUPPORTED_HARNESSES:
        out_files = install_harness_pack(h, tmp_path / h)
        assert len(out_files) >= 1
        assert all(p.exists() and p.stat().st_size > 100 for p in out_files)
