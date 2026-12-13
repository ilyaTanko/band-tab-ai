from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .paths import get_roformer_dir
from .schema import SeparationResult, StereoGuitarAnalysis, save_json

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = get_roformer_dir()
DEFAULT_ROFORMER_MODEL = "BS-Roformer-SW.ckpt"


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + 1e-12))


def split_stereo_guitar(
    guitar_wav: Path,
    out_dir: Path,
    soft_mask_power: float = 1.6,
) -> StereoGuitarAnalysis:
    """
    Analyze stereo panning of the separated guitar stem and produce clean Left / Right
    isolated guitar tracks using STFT directional masking (soft pan masking).

    In J-Rock / J-Pop mixes, Lead and Rhythm guitars are frequently panned to opposite
    sides (e.g., L40-80% vs R40-80%) while acoustic/center guitar sits in Mid.
    Soft spectral pan masking separates L-dominant vs R-dominant energy far more cleanly
    than naive channel slicing (which leaks center signals equally into both sides).
    """
    audio, sr = sf.read(str(guitar_wav), always_2d=True)
    if audio.shape[1] == 1:
        mono = audio[:, 0]
        return StereoGuitarAnalysis(
            dual_guitar_detected=False,
            pan_spread_score=0.0,
            left_rms=_rms(mono),
            right_rms=_rms(mono),
            mid_rms=_rms(mono),
            side_rms=0.0,
            side_to_mid_ratio=0.0,
            guitar_full_path=str(guitar_wav),
        )

    left = audio[:, 0].astype(np.float32)
    right = audio[:, 1].astype(np.float32)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    left_rms = _rms(left)
    right_rms = _rms(right)
    mid_rms = _rms(mid)
    side_rms = _rms(side)
    side_to_mid = side_rms / max(mid_rms, 1e-8)

    # STFT-based pan index per time-frequency bin:
    # pan_bin in [-1 (pure Left), +1 (pure Right)]
    n_fft = 2048
    hop = 512
    S_l = librosa.stft(left, n_fft=n_fft, hop_length=hop)
    S_r = librosa.stft(right, n_fft=n_fft, hop_length=hop)
    mag_l = np.abs(S_l)
    mag_r = np.abs(S_r)
    energy = mag_l + mag_r + 1e-9

    # Directional masks:
    # Emphasize bins where L > R for left guitar, and R > L for right guitar.
    # Center-panned bins (mag_l == mag_r) are attenuated softly by 0.5^p so they don't
    # double-trigger identically in both tracks unless one track is truly center-only.
    ratio_l = np.clip(mag_l / energy, 0.0, 1.0)
    ratio_r = np.clip(mag_r / energy, 0.0, 1.0)

    # Energy-weighted pan spread score
    pan_abs = np.abs(ratio_l - ratio_r)
    weights = energy ** 2
    pan_spread = float(np.sum(pan_abs * weights) / (np.sum(weights) + 1e-9))

    # Build directional separated waveforms
    # Keep slight center bleed (0.25) so solo passages centered in chorus aren't lost
    mask_l = np.where(ratio_l >= 0.5, ratio_l ** soft_mask_power, (ratio_l ** (soft_mask_power + 1.2)) * 0.6)
    mask_r = np.where(ratio_r >= 0.5, ratio_r ** soft_mask_power, (ratio_r ** (soft_mask_power + 1.2)) * 0.6)
    # Normalize masks softly to preserve gain
    norm = np.maximum(mask_l + mask_r, 1e-6)
    # Don't boost pure silence
    gain_l = mask_l / np.maximum(norm, 1.0)
    gain_r = mask_r / np.maximum(norm, 1.0)

    y_left = librosa.istft(S_l * gain_l, hop_length=hop, length=len(left))
    y_right = librosa.istft(S_r * gain_r, hop_length=hop, length=len(right))

    # Normalize gently to preserve relative loudness while avoiding clipping
    peak = max(float(np.max(np.abs(y_left))), float(np.max(np.abs(y_right))), 1e-6)
    if peak > 0.98:
        y_left = y_left * (0.98 / peak)
        y_right = y_right * (0.98 / peak)

    out_dir.mkdir(parents=True, exist_ok=True)
    left_path = out_dir / "guitar_left.wav"
    right_path = out_dir / "guitar_right.wav"
    sf.write(str(left_path), y_left.astype(np.float32), sr)
    sf.write(str(right_path), y_right.astype(np.float32), sr)

    dual_detected = bool(side_to_mid >= 0.22 or pan_spread >= 0.16)

    # Heuristic for which side is more likely Lead vs Rhythm:
    # Lead guitar typically has higher spectral centroid (brighter / higher notes)
    # and higher onset sparseness / variance compared to steady rhythm strumming.
    cent_l = float(np.mean(librosa.feature.spectral_centroid(y=y_left, sr=sr)))
    cent_r = float(np.mean(librosa.feature.spectral_centroid(y=y_right, sr=sr)))
    if dual_detected:
        if cent_l >= cent_r:
            rec_lead, rec_rhythm = "left", "right"
        else:
            rec_lead, rec_rhythm = "right", "left"
    else:
        rec_lead, rec_rhythm = "full", "full"

    return StereoGuitarAnalysis(
        dual_guitar_detected=dual_detected,
        pan_spread_score=round(pan_spread, 4),
        left_rms=round(left_rms, 5),
        right_rms=round(right_rms, 5),
        mid_rms=round(mid_rms, 5),
        side_rms=round(side_rms, 5),
        side_to_mid_ratio=round(side_to_mid, 4),
        guitar_full_path=str(guitar_wav),
        guitar_left_path=str(left_path),
        guitar_right_path=str(right_path),
        recommended_lead_stem=rec_lead,
        recommended_rhythm_stem=rec_rhythm,
    )


def _normalize_stem_name(filepath: Path) -> str:
    low = filepath.stem.lower()
    for key in ("vocals", "drums", "bass", "guitar", "piano", "other"):
        if f"({key})" in low or low.endswith(f"_{key}") or low == key:
            return key
    return low


def separate_song(
    input_audio: str | Path,
    work_dir: str | Path,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    model_name: str = DEFAULT_ROFORMER_MODEL,
    force: bool = False,
) -> SeparationResult:
    """Run 6-stem BS-RoFormer separation + J-Rock stereo guitar split."""
    input_path = Path(input_audio).resolve()
    work_path = Path(work_dir).resolve()
    stems_dir = work_path / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_path / "separation.json"

    if meta_path.exists() and not force:
        cached = SeparationResult.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if all(Path(p).exists() for p in cached.stems.values()):
            logger.info("Reusing cached separation from %s", meta_path)
            return cached

    from audio_separator.separator import Separator

    sep = Separator(
        log_level=logging.INFO,
        model_file_dir=str(model_dir),
        output_dir=str(stems_dir),
        output_format="WAV",
        normalization_threshold=0.95,
    )
    sep.load_model(model_filename=model_name)
    raw_outputs = sep.separate(str(input_path))

    stems: dict[str, str] = {}
    for out_file in raw_outputs:
        p = Path(out_file)
        if not p.is_absolute():
            p = stems_dir / p
        stem_key = _normalize_stem_name(p)
        clean_target = stems_dir / f"{stem_key}.wav"
        if p.resolve() != clean_target.resolve():
            if clean_target.exists():
                clean_target.unlink()
            p.rename(clean_target)
        stems[stem_key] = str(clean_target)

    if "guitar" not in stems:
        raise RuntimeError(f"Expected 'guitar' stem from {model_name}, got: {list(stems.keys())}")

    info = sf.info(stems["guitar"])
    guitar_stereo = split_stereo_guitar(Path(stems["guitar"]), stems_dir)

    result = SeparationResult(
        input_audio=str(input_path),
        model_name=model_name,
        sample_rate=info.samplerate,
        duration_sec=round(float(info.duration), 3),
        stems=stems,
        guitar_stereo=guitar_stereo,
    )
    save_json(result, meta_path)
    return result
