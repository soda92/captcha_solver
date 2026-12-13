# labeler modules

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Paths (`~/.config/vpngui/...`), profile lookup, fetch state, calibration path, image suffix sniffing |
| `store.py` | Label formatting, `index.jsonl` read/rewrite, saving samples into the vpngui store layout |
| `fetch.py` | Anonymous `authConfig` + `checkCode` fetcher: 10 s floor, jitter, daily cap, session refresh/re-auth, failure backoff |
| `evaluation.py` | Point comparison, dataset export, `click.evaluate` subprocess, threshold calibration |
| `web.py` | Flask app factory: JSON APIs and SPA static serving |
| `cli.py` | `python -m clickcaptcha.labeler` argument parsing and server start |

The Svelte UI lives in `../webui` and talks to the JSON endpoints in `web.py`.
`__init__.py` re-exports the helpers that tests and scripts use.
