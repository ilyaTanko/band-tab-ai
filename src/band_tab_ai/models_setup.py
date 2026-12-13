from __future__ import annotations

import os
import urllib.request
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from .paths import get_models_dir

console = Console()


def _hf_base() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def get_model_manifest() -> list[dict[str, str]]:
    hf = _hf_base()
    return [
        {
            "name": "BS-RoFormer-SW (6-stem separator checkpoint, ~699 MB)",
            "rel_path": "roformer/BS-Roformer-SW.ckpt",
            "url": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/BS-Roformer-SW.ckpt",
        },
        {
            "name": "BS-RoFormer-SW YAML config",
            "rel_path": "roformer/BS-Roformer-SW.yaml",
            "url": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/BS-Roformer-SW.yaml",
        },
        {
            "name": "beat_this final0 checkpoint (variable-meter downbeat tracker, ~81 MB)",
            "rel_path": "beat_this/final0.ckpt",
            "url": f"{hf}/CPJKU/beat_this/resolve/main/final0.ckpt",
        },
        {
            "name": "YourMT3+ YPTF.MoE+Multi checkpoint (~561 MB)",
            "rel_path": "mt3/yourmt3/last.ckpt",
            "url": f"{hf}/mimbres/YourMT3/resolve/main/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/checkpoints/model.ckpt",
        },
    ]


def _download_file(url: str, dest: Path, desc: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "band-tab-ai/0.5"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        with Progress(
            TextColumn("[cyan]{task.description}[/cyan]"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(desc, total=total or None)
            with tmp.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))
    tmp.replace(dest)


def download_all_models(models_dir: Path | None = None, force: bool = False) -> Path:
    root = (models_dir or get_models_dir()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    console.print(f"[bold]Model cache directory:[/bold] {root}")
    for item in get_model_manifest():
        dest = root / item["rel_path"]
        if dest.exists() and dest.stat().st_size > 1024 and not force:
            console.print(f"  [green]✓ Already present:[/green] {item['rel_path']} ({dest.stat().st_size:,} bytes)")
            continue
        console.print(f"  [yellow]↓ Downloading:[/yellow] {item['name']}")
        _download_file(item["url"], dest, item["rel_path"])
        console.print(f"  [green]✓ Saved:[/green] {dest} ({dest.stat().st_size:,} bytes)")
    return root
