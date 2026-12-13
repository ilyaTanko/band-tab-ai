# AGENTS.md — band-tab-ai

This repository is an **Agent-Native J-Pop / J-Rock band score transcriber** outputting playable native UTF-8 Guitar Pro (`.gp`) files.

- For the full transcription workflow, read [skills/band-tab-ai/SKILL.md](skills/band-tab-ai/SKILL.md).
- For Harness-specific profiles (Antigravity, Claude Code, Codex, DeepSeek), see `harnesses/` or run `band-tab-ai init-harness <harness>`.
- Always follow the 4-step Agent loop: `band-tab-ai inspect` → visual E2–E5 CQT transcription → `band-tab-ai audition --json` (fix `missing_in_score` & `extra_or_wrong_in_score`) → `band-tab-ai audit` & `band-tab-ai compile`.
