# band-tab-ai (Claude Code Instructions)

When asked to transcribe a song into Guitar Pro (`.gp`) tabs, follow `.claude/skills/band-tab-ai/SKILL.md`.
Always use the Agent-Native 4-step loop:
`band-tab-ai inspect` -> inspect E2-E5 CQT PNGs & author `band_score.json` -> `band-tab-ai audition --json` (fix `missing_in_score` / `extra_or_wrong_in_score`) -> `band-tab-ai audit` & `band-tab-ai compile`.
