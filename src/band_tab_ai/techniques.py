from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import soundfile as sf

from .schema import BeatGrid, SectionTechniqueHint, SeparationResult, save_json

logger = logging.getLogger(__name__)


def _resolve_gemini_cli() -> str | None:
    env_cli = os.environ.get("GEMINI_API_CLI")
    if env_cli and Path(env_cli).exists():
        return env_cli
    return shutil.which("gemini-api")


def _build_default_sections(grid: BeatGrid, bars_per_chunk: int = 16) -> list[SectionTechniqueHint]:
    """Deterministic fallback sectioning when Gemini audio analysis is skipped or unavailable."""
    sections: list[SectionTechniqueHint] = []
    idx = 1
    for start in range(1, grid.total_bars + 1, bars_per_chunk):
        end = min(grid.total_bars, start + bars_per_chunk - 1)
        sections.append(
            SectionTechniqueHint(
                start_bar=start,
                end_bar=end,
                label=f"Part {idx}",
                lead_style="melody",
                rhythm_style="chord_strum",
            )
        )
        idx += 1
    return sections


def _slice_audio_mp3(src_wav: Path, start_sec: float, duration_sec: float, out_mp3: Path) -> Path:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(src_wav),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-b:a",
        "96k",
        str(out_mp3),
    ]
    subprocess.run(cmd, check=True, timeout=30)
    return out_mp3


def analyze_guitar_techniques_with_gemini(
    sep: SeparationResult,
    grid: BeatGrid,
    work_dir: str | Path,
    bars_per_chunk: int = 16,
    max_chunks: int = 10,
    model: str = "gemini-4-hydrogen",
    force: bool = False,
) -> list[SectionTechniqueHint]:
    """
    Use local `gemini-api` CLI native audio understanding on the isolated guitar stem
    to detect J-Rock/J-Pop playing styles, palm muting, octave riffs, capo/tuning hints,
    and musical section labels (Intro/Verse/Chorus/Solo).

    We deliberately do NOT ask Gemini to guess exact raw MIDI note timings; instead we use
    its musical ear for high-level playing texture & guitar idioms to steer our DP fretboard solver.
    """
    work_path = Path(work_dir).resolve()
    out_json = work_path / "techniques.json"
    if out_json.exists() and not force:
        raw = json.loads(out_json.read_text(encoding="utf-8"))
        return [SectionTechniqueHint.model_validate(x) for x in raw]

    exe = _resolve_gemini_cli()
    if not exe:
        logger.warning("Optional gemini-api CLI not found on PATH (or GEMINI_API_CLI); falling back to default sectioning.")
        sections = _build_default_sections(grid, bars_per_chunk)
        out_json.write_text(json.dumps([s.model_dump() for s in sections], indent=2, ensure_ascii=False), encoding="utf-8")
        return sections

    guitar_wav = Path(sep.guitar_stereo.guitar_full_path)
    slice_dir = work_path / "tech_slices"

    # Build a compact multi-section prompt by sending the whole isolated guitar stem as a single
    # compressed mono MP3 (very cheap in tokens, ~3-4 min -> ~1.5 MB) so Gemini hears full song context!
    full_mp3 = slice_dir / "guitar_stem_mono.mp3"
    info = sf.info(str(guitar_wav))
    _slice_audio_mp3(guitar_wav, 0.0, float(info.duration), full_mp3)

    # Prepare bar ranges table for Gemini to annotate
    ranges = []
    for start in range(1, grid.total_bars + 1, bars_per_chunk):
        end = min(grid.total_bars, start + bars_per_chunk - 1)
        t0 = grid.downbeat_times[start - 1]
        t1 = min(float(info.duration), t0 + (end - start + 1) * grid.bar_duration_sec)
        ranges.append({"start_bar": start, "end_bar": end, "start_sec": round(t0, 1), "end_sec": round(t1, 1)})

    prompt = f"""You are a veteran J-Rock / J-Pop session guitarist analyzing an isolated guitar stem.
Song BPM: {grid.bpm}, Total bars: {grid.total_bars}.
Listen carefully to the attached isolated guitar track and classify each bar range below.

Bar ranges to annotate:
{json.dumps(ranges, ensure_ascii=False)}

Return ONLY a valid JSON array (no markdown fences, no commentary) where each object has:
- "start_bar": int
- "end_bar": int
- "label": short musical section name ("Intro", "Verse A", "Pre-Chorus", "Chorus", "Interlude", "Guitar Solo", "Bridge", "Outro")
- "lead_style": one of ["melody", "solo", "arpeggio", "octave_riff", "power_chord", "clean_chord", "silent"]
- "rhythm_style": one of ["palm_mute", "power_chord", "chord_strum", "arpeggio", "octave_riff", "clean_chord", "silent"]
- "suggested_capo": int (0 if electric/standard without capo, or 1..7 if clearly acoustic/clean capo)
- "tuning_hint": one of ["standard", "half_step_down", "drop_d"]
- "has_palm_mute": bool
- "has_octave_riff": bool
- "has_bend_or_slide": bool
- "notes_summary": concise Chinese description (<= 25 chars) of the guitar playing texture in this segment.
"""

    try:
        cmd = [
            exe,
            "analyze",
            "-m",
            model,
            "-i",
            str(full_mp3),
            "--stdin",
            "--no-interactive",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=150,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"gemini-api failed ({proc.returncode}): {proc.stderr[:400]}")

        text = proc.stdout.strip()
        # Strip accidental markdown code fences
        if "```" in text:
            parts = text.split("```")
            for p in parts:
                s = p.strip()
                if s.startswith("json"):
                    s = s[4:].strip()
                if s.startswith("["):
                    text = s
                    break
        # Find JSON array bounds
        l_idx = text.find("[")
        r_idx = text.rfind("]")
        if l_idx == -1 or r_idx == -1:
            raise ValueError(f"No JSON array found in gemini-api response: {text[:300]}")
        parsed = json.loads(text[l_idx : r_idx + 1])
        sections = [SectionTechniqueHint.model_validate(item) for item in parsed]
        if not sections:
            sections = _build_default_sections(grid, bars_per_chunk)
    except Exception as e:
        logger.warning("Gemini technique analysis fallback (%s); using default sections.", e)
        sections = _build_default_sections(grid, bars_per_chunk)

    out_json.write_text(
        json.dumps([s.model_dump() for s in sections], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return sections
