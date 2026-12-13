from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .articulation import detect_lead_expressive_techniques, rearticulate_rhythm_strums
from .audition import run_audition
from .evaluator import evaluate_against_reference_gp, evaluate_self_audio_loop
from .fretboard import detect_best_guitar_tuning, solve_track_fretboard, suggest_best_capo
from .gp5_writer import write_band_gp5
from .gp_writer import write_band_gp
from .harness_setup import SUPPORTED_HARNESSES, install_harness_pack
from .microscope import (
    audit_band_score,
    ensure_44k_wav,
    extract_clean_drums_track,
    render_pure_lead_pack,
    validate_gp_file,
)
from .models_setup import download_all_models
from .paths import (
    get_beat_this_ckpt,
    get_default_work_dir,
    get_models_dir,
    get_roformer_dir,
    get_yourmt3_ckpt,
)
from .schema import BandScore, NAMED_GUITAR_TUNINGS, save_json
from .separate import DEFAULT_ROFORMER_MODEL, separate_song
from .techniques import analyze_guitar_techniques_with_gemini
from .transcribe import estimate_beat_grid, transcribe_all_stems

app = typer.Typer(
    help="band-tab-ai v0.6: Agent-Native J-Pop / J-Rock Band Score Transcriber (.gp) with 3-Channel Microscope & Self-Audition Residual Loop"
)
console = Console()


def _write_score_file(band_score: BandScore, out_path: Path) -> Path:
    if out_path.suffix.lower() == ".gp5":
        return write_band_gp5(band_score, out_path)
    return write_band_gp(band_score, out_path)


@app.command("setup")
def setup_models(
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", help="Custom directory to store model weights (~1.34 GB)"),
    force: bool = typer.Option(False, "--force", help="Re-download existing checkpoints"),
) -> None:
    """Download required open-source checkpoints (BS-RoFormer-SW, beat_this, YourMT3+)."""
    root = download_all_models(models_dir=models_dir, force=force)
    console.print(f"[bold green]All models ready in:[/bold green] {root}")


@app.command("inspect")
def inspect_song(
    audio: Path = typer.Argument(..., exists=True, help="Input song audio (.flac/.wav/.mp3/.ogg)"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Output workspace for stems, beat grid & pure-lead CQT pack"),
    bars_per_image: int = typer.Option(8, "--bars-per-image", help="Bars rendered per pure-lead CQT PNG"),
    channels: str = typer.Option("auto", "--channels", help="Microscope channels: auto (adaptive Center vs 3-ch L/C/R), all, or center"),
    extract_drums: bool = typer.Option(True, "--drums/--no-drums", help="Auto-extract clean quantized GP7 Drums track (drums_clean.json) from isolated drums.wav"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Optional fixed BPM override"),
    force: bool = typer.Option(False, "--force", help="Force rerun cached separation & beat grid"),
) -> None:
    """
    Agent Mode Step 1-2: Two-stage separation (6-stem BS-RoFormer + stereo guitar azimuth split),
    beat_this grid, stem presence scan, 3-channel full-range (E2-E5) CQT microscope & clean Drums track.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    work = (work_dir or get_default_work_dir(audio.stem)).resolve()
    work.mkdir(parents=True, exist_ok=True)

    console.rule("[bold cyan]1/4 Audio Normalization (44.1 kHz 24-bit WAV) & 6-Stem BS-RoFormer[/bold cyan]")
    wav_44k = ensure_44k_wav(audio, work / f"{audio.stem}_44k.wav")
    sep = separate_song(
        input_audio=wav_44k,
        work_dir=work,
        model_dir=get_roformer_dir(),
        model_name=DEFAULT_ROFORMER_MODEL,
        force=force,
    )
    console.print(
        f"Duration: [green]{sep.duration_sec}s[/green] | Side/Mid: [cyan]{sep.guitar_stereo.side_to_mid_ratio}[/cyan] | "
        f"Dual Guitar: [bold]{sep.guitar_stereo.dual_guitar_detected}[/bold]"
    )

    console.rule("[bold cyan]2/4 Variable-Meter Beat Grid (beat_this)[/bold cyan]")
    grid_path = work / "beat_grid.json"
    if grid_path.exists() and not force:
        from .schema import BeatGrid
        grid = BeatGrid.model_validate_json(grid_path.read_text(encoding="utf-8"))
    else:
        grid = estimate_beat_grid(
            drums_wav=Path(sep.stems["drums"]),
            full_audio_wav=wav_44k,
            bpm_override=bpm,
            checkpoint_path=get_beat_this_ckpt(),
        )
        save_json(grid, grid_path)
    console.print(f"Grid: [bold green]{grid.bpm} BPM[/bold green] | {grid.total_bars} bars | first_db={grid.first_downbeat_sec}s")

    console.rule("[bold cyan]3/4 Second-Stage Guitar Pan Split & 3-Channel Full-Range (E2-E5) Microscope[/bold cyan]")
    pack = render_pure_lead_pack(work_dir=work, bars_per_image=bars_per_image, channels=channels)
    (work / "microscope_manifest.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")

    console.print(f"  • Pan RMS (L / C / R): [cyan]{pack['pan_info']['rms_L']} / {pack['pan_info']['rms_C']} / {pack['pan_info']['rms_R']}[/cyan]")
    for sname, sinfo in pack["stem_presence"].items():
        console.print(f"  • Stem scan [{sname}]: full_rms={sinfo['full_rms']} | active={sinfo['active_windows'] or 'none'}")
    console.print(f"  • Pure-Lead CQT PNGs ({pack['png_count']}): [green]{work / 'microscope_pack'}[/green]")
    console.print(f"  • Bass Roots Table: [green]{pack['bass_roots_txt']}[/green]")
    console.print(f"  • Pure-Lead Ridges: [green]{pack['pure_lead_ridges_txt']}[/green]")

    console.rule("[bold cyan]4/4 Isolated Drums Clean Track Extraction[/bold cyan]")
    yourmt3_ckpt = get_yourmt3_ckpt()
    if extract_drums and yourmt3_ckpt.exists():
        drums_track = extract_clean_drums_track(
            drums_wav=Path(sep.stems["drums"]),
            grid=grid,
            out_json=work / "drums_clean.json",
            checkpoint_path=yourmt3_ckpt,
            force=force,
        )
        console.print(f"  • Ready-to-import Drums track: [bold green]{work / 'drums_clean.json'}[/bold green] ({len(drums_track.notes)} clean hits)")
    else:
        console.print("  • Skipped isolated drums extraction (use --drums with YourMT3+ checkpoint installed).")


@app.command("init-harness")
def init_harness(
    harness: str = typer.Argument(..., help=f"Target AI Harness: {', '.join(SUPPORTED_HARNESSES)}"),
    target_dir: Path = typer.Option(Path("."), "--target", "-t", help="Project or workspace directory to write harness skill/instructions into"),
) -> None:
    """Install a tailored Agent Skill & instruction pack for Antigravity, Claude Code, Codex, or DeepSeek Harness."""
    if harness.strip().lower() not in SUPPORTED_HARNESSES:
        console.print(f"[bold red]Unsupported harness:[/bold red] {harness}. Choose one of: {', '.join(SUPPORTED_HARNESSES)}")
        raise typer.Exit(code=1)
    written = install_harness_pack(harness, target_dir)
    console.print(f"[bold green]Installed '{harness}' harness pack:[/bold green]")
    for p in written:
        console.print(f"  • {p}")


@app.command("audition")
def audition_score(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to structured band_score.json"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Workspace containing stems/ and pan_stems/"),
    top_k: int = typer.Option(4, "--top-k", help="Number of highest-residual windows to export for A/B review"),
    window_bars: int = typer.Option(4, "--window-bars", help="Window size in bars for residual ranking"),
    bars: Optional[str] = typer.Option(None, "--bars", help="Optional explicit bar range to export A/B clip, e.g. '2-9'"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON report (including Missing/Extra per-beat diagnostics)"),
) -> None:
    """
    Agent Self-Audition & Residual Critique: synthesize BandScore (zero external dependencies),
    rank Top-K highest-mismatch bars, output per-beat Missing/Extra note diagnostics, render
    residual_overview.png, and export Stereo A/B (L=Original, R=Synth) + Sequential clips.
    """
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    wdir = (work_dir or band_score_json.parent).resolve()

    explicit_range = None
    if bars and "-" in bars:
        parts = bars.split("-", 1)
        explicit_range = (int(parts[0].strip()), int(parts[1].strip()))

    report = run_audition(
        score=bs,
        work_dir=wdir,
        top_k_windows=top_k,
        window_bars=window_bars,
        explicit_range=explicit_range,
    )
    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    console.rule("[bold cyan]Agent Self-Audition & Spectral Residual Report[/bold cyan]")
    if report["mean_lead_exact_cqt_pct"] is not None:
        console.print(f"  • Mean Lead Synth vs Center Stem (Exact-Pitch CQT): [bold green]{report['mean_lead_exact_cqt_pct']}%[/bold green]")
    if report["mean_guitars_exact_cqt_pct"] is not None:
        console.print(f"  • Mean Guitars Synth vs Guitar Stem (Exact-Pitch CQT): [cyan]{report['mean_guitars_exact_cqt_pct']}%[/cyan]")
    console.print(f"  • Synthesized WAVs: [green]{wdir / 'audition'}[/green]")
    if report["residual_overview_png"]:
        console.print(f"  • Residual Overview PNG: [green]{report['residual_overview_png']}[/green]")
    if report["ab_clips"]:
        table = Table(title="Top Mismatch Windows (Exported A/B Clips & Missing/Extra Counts)")
        table.add_column("Bars")
        table.add_column("Residual", justify="right")
        table.add_column("Missing / Extra", justify="right")
        table.add_column("Stereo A/B (L=Orig, R=Synth)")
        for c in report["ab_clips"]:
            diag = report.get("bar_diagnostics", {}).get(c["bars"], {})
            miss_n = len(diag.get("missing_in_score", []))
            ext_n = len(diag.get("extra_or_wrong_in_score", []))
            table.add_row(c["bars"], f"{c['mean_residual']:.3f}", f"{miss_n} / {ext_n}", Path(c["ab_stereo"]).name)
        console.print(table)


@app.command("audit")
def audit_score(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to structured band_score.json"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Workspace containing stems/ and pan_stems/"),
    key_root: str = typer.Option("C", "--key", help="Expected musical key root (e.g. C, G, D, Eb)"),
    mode: str = typer.Option("major", "--mode", help="Scale mode: major or minor"),
    gp_file: Optional[Path] = typer.Option(None, "--gp", help="Optional .gp file to validate XML/ZIP integrity"),
) -> None:
    """
    V5 Hard-Gate Quality Audit: diatonic key purity, Lead-vs-Rhythm half-step clash audit,
    Lead-only exact-pitch CQT hit ratio + cyan-box overlay PNGs, and .gp XML integrity check.
    """
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    wdir = (work_dir or band_score_json.parent).resolve()
    pan_dir = wdir / "pan_stems"
    ov_dir = wdir / "audit_overlays"

    ranges = [
        (1, min(8, bs.grid.total_bars), "Intro_B1_8"),
    ]
    if bs.grid.total_bars >= 48:
        ranges.append((41, min(48, bs.grid.total_bars), "Mid_B41_48"))

    report = audit_band_score(
        score=bs,
        key_root=key_root,
        mode=mode,
        pan_stems_dir=pan_dir if pan_dir.exists() else None,
        overlay_dir=ov_dir if pan_dir.exists() else None,
        overlay_ranges=ranges,
    )
    (wdir / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    console.rule(f"[bold cyan]V5 Quality Audit ({report['key']})[/bold cyan]")
    console.print(f"  • Non-diatonic Lead notes: [yellow]{report['non_diatonic_lead_count']}[/yellow]")
    if report["non_diatonic_lead"]:
        console.print(f"    {report['non_diatonic_lead'][:15]}")
    console.print(f"  • Lead-vs-Rhythm half-step clash bars: [yellow]{report['half_step_clash_bar_count']}[/yellow]")
    for lbl, info in report["lead_cqt_hits"].items():
        console.print(f"  • Lead-Only Exact-Pitch CQT [{lbl}]: [bold green]{info['hit_ratio_pct']}%[/bold green] ({info['note_count']} notes) -> {info['overlay_png']}")

    guitar_wav = wdir / "stems" / "guitar.wav"
    if guitar_wav.exists():
        ev = evaluate_self_audio_loop(bs, guitar_wav)
        console.print(f"  • Full Guitar Chroma Alignment: [cyan]{ev.overall_score:.1f}%[/cyan]")

    if gp_file and gp_file.exists():
        v = validate_gp_file(gp_file)
        console.print(f"  • [bold green]GP XML Validated:[/bold green] {v['tracks']} | {v['master_bars']} bars | {v['notes']} notes ({v['size_bytes']:,} bytes)")


@app.command("compile")
def compile_from_json(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to band_score.json"),
    out_file: Path = typer.Option(..., "--out", "-o", help="Output .gp (recommended) or .gp5 file path"),
    re_solve_fretboard: bool = typer.Option(False, "--solve/--no-solve", help="Re-run DP fretboard solver (default False preserves handcrafted fingerings)"),
) -> None:
    """Fast (<1s) compile of structured band_score.json into native UTF-8 .gp or .gp5."""
    bs = BandScore.model_validate_json(band_score_json.read_text(encoding="utf-8"))
    if re_solve_fretboard:
        bs.tracks = [solve_track_fretboard(t, bs.sections) for t in bs.tracks]
        save_json(bs, band_score_json)
    out = _write_score_file(bs, out_file.resolve())
    if out.suffix.lower() == ".gp":
        v = validate_gp_file(out)
        console.print(f"[bold green]Compiled & validated native .gp:[/bold green] {out} ({v['master_bars']} bars, {v['notes']} notes)")
    else:
        console.print(f"[bold green]Compiled .gp5:[/bold green] {out}")


@app.command("recompile")
def recompile_from_json(
    band_score_json: Path = typer.Argument(..., exists=True, help="Path to band_score.json"),
    out_file: Path = typer.Option(..., "--out", "-o", help="Output .gp or .gp5 file path"),
    re_solve_fretboard: bool = typer.Option(True, "--solve/--no-solve", help="Re-run DP fretboard solver before compiling"),
) -> None:
    """Alias for `compile --solve` (re-solves fretboard ergonomics before compiling)."""
    compile_from_json(band_score_json=band_score_json, out_file=out_file, re_solve_fretboard=re_solve_fretboard)


@app.command("run")
def run_pipeline(
    audio: Path = typer.Argument(..., exists=True, help="Input song audio (.mp3/.wav/.flac/.ogg)"),
    out_file: Optional[Path] = typer.Option(None, "--out", "-o", help="Output .gp (recommended) or .gp5 file path"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir", "-w", help="Intermediate workspace directory"),
    title: Optional[str] = typer.Option(None, "--title", help="Song title in score metadata"),
    artist: str = typer.Option("Band Tab AI", "--artist", help="Artist name in score metadata"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Override detected BPM"),
    subdiv: str = typer.Option("auto", "--subdiv", help="Quantization grid: auto (8th for >=130 BPM), 8th, or 16th"),
    tuning: str = typer.Option("auto", "--tuning", help="Guitar tuning: auto, standard, half_step_down, drop_d, drop_db"),
    auto_capo: bool = typer.Option(False, "--auto-capo", help="Auto-detect capo for Rhythm guitar"),
    use_gemini: bool = typer.Option(False, "--gemini/--no-gemini", help="Use optional gemini-api CLI for section hints"),
    use_articulation: bool = typer.Option(True, "--articulation/--no-articulation", help="Enable strum re-articulation & Lead F0 bend/slide/vibrato"),
    include_keyboard: bool = typer.Option(True, "--keyboard/--no-keyboard", help="Include Keyboard/Piano track if genuinely present"),
    reference_gp: Optional[Path] = typer.Option(None, "--ref-gp", help="Optional reference .gp file for accuracy benchmark"),
    force: bool = typer.Option(False, "--force", help="Force rerun all cached stages"),
) -> None:
    """Optional automated draft baseline (for quick Drums/Bass/rough reference; Agent Mode `inspect` + `audition` + `audit` is strongly recommended for playable Guitar tabs)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    song_stem = audio.stem
    work = (work_dir or get_default_work_dir(song_stem)).resolve()
    work.mkdir(parents=True, exist_ok=True)
    target_path = (out_file or (work / f"{song_stem}.gp")).resolve()

    subdiv_val = None if subdiv == "auto" else (2 if subdiv == "8th" else 4)

    console.rule("[bold cyan]1/6 BS-RoFormer 6-Stem Separation & Dual Guitar Stereo Scan[/bold cyan]")
    wav_44k = ensure_44k_wav(audio, work / f"{song_stem}_44k.wav")
    sep = separate_song(
        input_audio=wav_44k,
        work_dir=work,
        model_dir=get_roformer_dir(),
        model_name=DEFAULT_ROFORMER_MODEL,
        force=force,
    )
    console.print(
        f"Duration: [green]{sep.duration_sec}s[/green] | Dual Guitar Detected: "
        f"[bold]{sep.guitar_stereo.dual_guitar_detected}[/bold] "
        f"(pan_spread={sep.guitar_stereo.pan_spread_score}, side/mid={sep.guitar_stereo.side_to_mid_ratio})"
    )

    console.rule("[bold cyan]2/6 beat_this Variable-Meter Grid & YourMT3+ Hybrid Transcription[/bold cyan]")
    grid, tracks = transcribe_all_stems(
        sep=sep,
        work_dir=work,
        checkpoint_path=get_yourmt3_ckpt(),
        bpm_override=bpm,
        include_keyboard=include_keyboard,
        subdivision=subdiv_val,
        force=force,
    )
    ts_counts = Counter(b.time_sig_num for b in grid.bars) if grid.bars else {grid.time_signature_num: grid.total_bars}
    console.print(
        f"Grid ([magenta]{grid.tracker_backend}[/magenta]): [bold green]{grid.bpm} BPM[/bold green] | "
        f"{grid.total_bars} bars | meters={dict(ts_counts)} | first_db={grid.first_downbeat_sec}s"
    )

    console.rule("[bold cyan]3/6 Musical Sectioning & Guitar Texture Hints[/bold cyan]")
    if use_gemini:
        sections = analyze_guitar_techniques_with_gemini(sep, grid, work, force=force)
    else:
        from .techniques import _build_default_sections
        sections = _build_default_sections(grid)
    console.print(f"Annotated [green]{len(sections)}[/green] musical sections.")

    console.rule("[bold cyan]4/6 Rhythm Strum Re-articulation & Lead F0 Bend/Slide/Vibrato[/bold cyan]")
    guitar_wav = Path(sep.guitar_stereo.guitar_full_path)
    if use_articulation:
        for t in tracks:
            if t.role == "rhythm_guitar":
                before = len(t.notes)
                t.notes = rearticulate_rhythm_strums(
                    t.notes,
                    guitar_wav=guitar_wav,
                    grid=grid,
                    rhythm_side=sep.guitar_stereo.recommended_rhythm_stem,
                    sections=sections,
                )
                brushes = sum(1 for n in t.notes if n.brush_dir)
                console.print(f"  Rhythm strums: {before} -> [bold green]{len(t.notes)}[/bold green] notes ({brushes} brush dir tagged)")
            elif t.role == "lead_guitar":
                t.notes = detect_lead_expressive_techniques(
                    t.notes,
                    guitar_wav=guitar_wav,
                    lead_side=sep.guitar_stereo.recommended_lead_stem,
                )
                nb = sum(1 for n in t.notes if n.bend)
                ns = sum(1 for n in t.notes if n.slide)
                nv = sum(1 for n in t.notes if n.vibrato)
                console.print(f"  Lead F0 FX: [yellow]{nb} bends[/yellow] | [cyan]{ns} slides[/cyan] | [magenta]{nv} vibratos[/magenta]")

    console.rule("[bold cyan]5/6 Auto-Tuning, Human-Playable Fretboard Solver & Score Compilation[/bold cyan]")
    all_g_notes = [n for t in tracks if t.role in ("lead_guitar", "rhythm_guitar") for n in t.notes]
    gem_hints = [s.tuning_hint for s in sections if s.tuning_hint in NAMED_GUITAR_TUNINGS]
    gem_top_hint = Counter(gem_hints).most_common(1)[0][0] if gem_hints else None

    if tuning == "auto":
        chosen_tuning_name, chosen_tuning = detect_best_guitar_tuning(all_g_notes, gemini_tuning_hint=gem_top_hint)
    else:
        chosen_tuning_name = tuning if tuning in NAMED_GUITAR_TUNINGS else "standard"
        chosen_tuning = list(NAMED_GUITAR_TUNINGS[chosen_tuning_name])
    console.print(f"Guitar Tuning: [bold yellow]{chosen_tuning_name}[/bold yellow] ({chosen_tuning})")

    solved_tracks = []
    for t in tracks:
        if t.role in ("lead_guitar", "rhythm_guitar"):
            t.tuning = list(chosen_tuning)
            t.tuning_name = chosen_tuning_name
            if t.role == "rhythm_guitar" and auto_capo:
                c = suggest_best_capo(t.notes, t.tuning)
                if c > 0:
                    t.capo = c
                    console.print(f"Auto-Capo suggested for {t.name}: [yellow]Capo {c}[/yellow]")
        solved_tracks.append(solve_track_fretboard(t, sections))

    band_score = BandScore(
        title=title or song_stem,
        artist=artist,
        source_audio=str(audio.resolve()),
        grid=grid,
        sections=sections,
        tracks=solved_tracks,
    )
    save_json(band_score, work / "band_score.json")
    _write_score_file(band_score, target_path)
    console.print(f"[bold green]Saved Guitar Pro score:[/bold green] {target_path}")

    console.rule("[bold cyan]6/6 Closed-Loop Verification & Playability Audit[/bold cyan]")
    self_eval = evaluate_self_audio_loop(band_score, sep.guitar_stereo.guitar_full_path)
    save_json(self_eval, work / "eval_self.json")
    for line in self_eval.notes:
        console.print(f"  [cyan]•[/cyan] {line}")

    if reference_gp and reference_gp.exists():
        ref_eval = evaluate_against_reference_gp(band_score, reference_gp)
        save_json(ref_eval, work / "eval_ref.json")
        for line in ref_eval.notes:
            console.print(f"  [yellow]★[/yellow] {line}")

    table = Table(title="Track Summary & Hard Playability Audit")
    table.add_column("Track")
    table.add_column("Role")
    table.add_column("Notes", justify="right")
    table.add_column("FX (B/S/V/PM)", justify="right")
    table.add_column("MaxSpan", justify="right")
    table.add_column("Wide(>4f)%", justify="right")
    table.add_column("Jump(>6f)%", justify="right")
    for t in solved_tracks:
        m = self_eval.track_metrics.get(t.name, {})
        if not t.is_percussion and t.role != "keyboard":
            fx_str = f"{sum(1 for n in t.notes if n.bend)}/{sum(1 for n in t.notes if n.slide)}/{sum(1 for n in t.notes if n.vibrato)}/{sum(1 for n in t.notes if n.palm_mute)}"
            max_sp = f"{int(m.get('max_span', 0))}f"
        else:
            fx_str = "-"
            max_sp = "-"
        table.add_row(
            t.name,
            t.role,
            str(len(t.notes)),
            fx_str,
            max_sp,
            f"{m.get('wide_span_gt4_pct', 0.0):.1f}%" if not t.is_percussion else "-",
            f"{m.get('big_jump_gt6_pct', 0.0):.1f}%" if not t.is_percussion else "-",
        )
    console.print(table)


if __name__ == "__main__":
    app()
