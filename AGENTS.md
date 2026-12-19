# Agent instructions

- Reply to the user in English by default; switch language if the user asks.
- Always commit completed changes to git before finishing a task.
- Prefer `rg` (ripgrep) over plain `grep` for searching files.
- Run relevant lint/format/tests before committing.
- Prefer Simplified Chinese for code comments and docstrings, since this project is mainly for Chinese learners.
- Prefer the labeler's Train web UI for long-running training/experiments when available so progress and logs are visible there; keep CLI commands for headless automation or custom runs.
- When waiting for a long-running training job, use a single watch-to-finish watcher (poll `/api/train/status` until `running` is false) with no artificial short deadline or explicit timeout. Only report the job as finished when `running` is actually false; avoid timeout-based watcher exits that generate distracting false "finished" notifications.
