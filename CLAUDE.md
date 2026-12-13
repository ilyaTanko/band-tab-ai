# CLAUDE.md — band-tab-ai

For music / guitar tab transcription tasks in this repo, follow [skills/band-tab-ai/SKILL.md](skills/band-tab-ai/SKILL.md) (or the Claude Code profile in [harnesses/claude-code/](harnesses/claude-code/)).

Core Agent-Native loop:
1. `band-tab-ai inspect "<song>" --work-dir "./work/<song>"`
2. Inspect `microscope_pack/*.png` (`E2–E5` CQT + onsets) + `bass_roots.txt` + `drums_clean.json` and author `band_score.json`.
3. `band-tab-ai audition "./work/<song>/band_score.json" --work-dir "./work/<song>" --json` — resolve `bar_diagnostics.missing_in_score` & `extra_or_wrong_in_score`.
4. `band-tab-ai compile` & `band-tab-ai audit` (diatonic purity, clash audit, cyan-box CQT visual overlays, `.gp` XML check).
