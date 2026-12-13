from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


STANDARD_GUITAR_TUNING = [64, 59, 55, 50, 45, 40]  # High E4 -> Low E2 (PyGuitarPro string 1..6)
HALF_STEP_DOWN_TUNING = [63, 58, 54, 49, 44, 39]   # Eb4 -> Eb2 (very common in J-Rock!)
DROP_D_TUNING = [64, 59, 55, 50, 45, 38]           # High E4 -> Low D2
DROP_DB_TUNING = [63, 58, 54, 49, 44, 37]          # Eb4 -> Db2
STANDARD_BASS_TUNING = [43, 38, 33, 28]            # G2 -> E1 (string 1..4)

NAMED_GUITAR_TUNINGS: dict[str, list[int]] = {
    "standard": STANDARD_GUITAR_TUNING,
    "half_step_down": HALF_STEP_DOWN_TUNING,
    "drop_d": DROP_D_TUNING,
    "drop_db": DROP_DB_TUNING,
}


class StereoGuitarAnalysis(BaseModel):
    """Diagnostics for how two guitars are panned in the separated guitar stem."""

    dual_guitar_detected: bool
    pan_spread_score: float = Field(description="0=pure mono, 1=strongly split L/R")
    left_rms: float
    right_rms: float
    mid_rms: float
    side_rms: float
    side_to_mid_ratio: float
    guitar_full_path: str
    guitar_left_path: str | None = None
    guitar_right_path: str | None = None
    recommended_lead_stem: Literal["left", "right", "full"] = "full"
    recommended_rhythm_stem: Literal["left", "right", "full"] = "full"


class SeparationResult(BaseModel):
    input_audio: str
    model_name: str
    sample_rate: int
    duration_sec: float
    stems: dict[str, str]
    guitar_stereo: StereoGuitarAnalysis


class BarMeta(BaseModel):
    """Per-bar timing, time signature, and tempo for variable-meter / variable-tempo GP5."""

    bar_num: int  # 1-indexed
    start_sec: float
    end_sec: float
    time_sig_num: int = 4
    time_sig_den: int = 4
    bpm: float = 120.0
    beat_times: list[float] = Field(default_factory=list)


class BeatGrid(BaseModel):
    bpm: float
    time_signature_num: int = 4
    time_signature_den: int = 4
    downbeat_times: list[float]
    beat_times: list[float]
    first_downbeat_sec: float
    total_bars: int
    bar_duration_sec: float
    bars: list[BarMeta] = Field(default_factory=list)
    tracker_backend: str = "beat_this"


class KeySegment(BaseModel):
    """Per-section musical key (supports J-Rock modulations like +1st/+2st chorus lifts)."""

    start_bar: int
    end_bar: int
    key_root: str = "C"
    mode: Literal["major", "minor"] = "major"
    confidence: float = 1.0


class NoteEvent(BaseModel):
    start_sec: float
    end_sec: float
    pitch: int
    velocity: int = 90
    bar: int | None = None
    beat_pos: float | None = None
    duration_beats: float | None = None
    # Guitar/Bass fretboard assignment
    string: int | None = None
    fret: int | None = None
    # Expressive guitar techniques
    palm_mute: bool = False
    let_ring: bool = False
    dead_note: bool = False
    bend: bool = False
    bend_semitones: float = 0.0       # e.g. 0.5 (half-step), 1.0 (full-step)
    bend_release: bool = False        # bend up then release back down
    bend_pre: bool = False            # pre-bend at onset (optionally release)
    slide: bool = False
    slide_type: str | None = None     # "shift", "legato", "into_below", "into_above", "out_down", "out_up"
    vibrato: bool = False
    hammer_pull: bool = False
    harmonic: str | None = None       # "natural", "pinch", "artificial"
    brush_dir: str | None = None      # "down", "up" (strumming / pick direction)
    # Rhythm & audit metadata (v0.8)
    tuplet: int | None = None         # e.g. 3 (triplet), 6 (sextuplet)
    tie_to_next: bool = False         # explicit tie across barline or beat
    annotation: str | None = None     # optional audit whitelist note (e.g. "borrowed bVII", "passing tone")


class SectionTechniqueHint(BaseModel):
    start_bar: int
    end_bar: int
    label: str = "Section"
    lead_style: str = "melody"
    rhythm_style: str = "chord_strum"
    suggested_capo: int = 0
    tuning_hint: str = "standard"
    has_palm_mute: bool = False
    has_octave_riff: bool = False
    has_bend_or_slide: bool = False
    notes_summary: str = ""


class TrackScore(BaseModel):
    name: str
    role: Literal["lead_guitar", "rhythm_guitar", "bass", "drums", "keyboard", "vocal"]
    midi_program: int
    is_percussion: bool = False
    tuning: list[int] = Field(default_factory=lambda: list(STANDARD_GUITAR_TUNING))
    tuning_name: str = "standard"
    capo: int = 0
    pan: int = 8
    notes: list[NoteEvent] = Field(default_factory=list)


class BandScore(BaseModel):
    title: str
    artist: str = "Unknown"
    source_audio: str
    grid: BeatGrid
    sections: list[SectionTechniqueHint] = Field(default_factory=list)
    tracks: list[TrackScore] = Field(default_factory=list)
    key_map: list[KeySegment] = Field(default_factory=list)
    lead_channel: Literal["auto", "center", "hard_l", "hard_r", "mixed"] = "auto"


class SectionEvalMetric(BaseModel):
    bar_start: int
    bar_end: int
    chroma_cosine: float
    onset_f1: float
    note_count: int
    needs_review: bool


class EvaluationReport(BaseModel):
    mode: Literal["reference_gpif", "self_audio_loop"]
    bpm_estimated: float
    bpm_reference: float | None = None
    overall_score: float
    track_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    section_metrics: list[SectionEvalMetric] = Field(default_factory=list)
    flagged_bars: list[int] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def save_json(model: BaseModel, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    return p
