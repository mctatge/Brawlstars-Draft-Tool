# CLAUDE.md

`~/Second Brain/Projects/Brawl Draft/Brawl Draft Hub.md` → canonical project status, decisions and history → read before project work; append to its Log after meaningful work.

AI ranked-draft assistant for Brawl Stars: a Python win-probability model + draft engine (`backend/`, package `bsdraft`) behind a FastAPI API, with a Next.js draft board (`frontend/`). Deployed as a live site; the Supercell data key is IP-locked to a home machine, which shapes most of the deployment design.

## Universal rules

- Everything backend needs `PYTHONPATH=backend` (the `bsdraft` package lives under `backend/`; scripts run from the repo root).
- The deployed API installs `requirements-serve.txt` only — **no torch/sklearn/pandas** in any serve-path module, or the deploy build breaks (512 MB Render free tier).
- The model has two implementations that must stay in sync: torch training (`models/winprob.py`) and pure-NumPy serving (`models/serve.py`). Change one → change both.
- `backend/bsdraft/constants.py` and `data/reference.py` stay pure stdlib — no third-party imports.
- Frontend `npm run dev` hits the **deployed** API by default — see [docs/dev-commands.md](docs/dev-commands.md).

## Session protocol

Mitch directs and approves; agents run git and never hand him commands. How-to, the home services and a plain-words PR explanation: [.claude/docs/session-protocol.md](.claude/docs/session-protocol.md).

- **Start:** work on your own branch in your own worktree from fresh `origin/main`, never in `~/Projects/Brawl Draft`: the roster API, crawler and watchdog run from there. If another session covers the same files, say so before editing.
- **During:** commit as you go, staging only files you changed.
- **Merging deploys brawldraft.com:** one go-ahead from Mitch per merge. You open the PR and merge it once the `backend` and `frontend` checks pass. Never merge while a review or the tests are running, or through failing tests. For a change players can see, try it in the PR preview first, name the one thing you could not check, and offer no merge until he has tried it. When a PR comes up, explain it in plain words.
- **After merging:** check the live site and say whether a home service needs a restart to pick up the change.
- **Before stopping:** push your branch. End with what is live, what is pushed but not merged, and what is left.

## Where things live

| Doc | What it covers | When to read it |
| --- | --- | --- |
| [.claude/docs/session-protocol.md](.claude/docs/session-protocol.md) | Worktrees, PRs, previews, merging, live checks, home-service restarts, the end-of-session report | Before your first edit, before any merge, and before stopping |
| [docs/dev-commands.md](docs/dev-commands.md) | Every command: setup, run the API, collect→train→export pipeline, tests, frontend dev/build | Before running, training, or testing anything |
| [docs/backend-architecture.md](docs/backend-architecture.md) | Backend layers, data flow, the four cross-cutting design constraints, the two recommend endpoints, the one-brawler game plan | Before changing anything under `backend/bsdraft/`, or when a new brawler needs a row in `engine/brawler_kits.py` |
| [docs/deployment-topology.md](docs/deployment-topology.md) | Home crawler → GitHub Release artifacts → Render hot-swap; keepwarm/drift Actions; roster tunnel | Before touching `deploy/`, `data/sync.py`, `render.yaml`, `.github/workflows/`, artifact export scripts, or any `*_URL` env var — and when debugging the live site |
| [data/reference/balance_eras.json](data/reference/balance_eras.json) + [docs/dev-commands.md](docs/dev-commands.md) | Active balance-era cutoff for live stats/model artifacts; raw-history research override. `patch_changes.json` beside it lets the previous era's model serve with patch offsets until a retrain ([deployment-topology.md](docs/deployment-topology.md#patch-adjusted-model-across-an-era-bump)) | Before changing the live analysis window, adding a balance patch, or running a full-history backtest |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | The win-probability model: math, training data, calibration, limitations | Before changing model architecture, features, or training |
| [docs/model-evaluation.md](docs/model-evaluation.md) | Held-out ablations behind `DEFAULT_WEIGHTS`; why signal weights are global, not per-map | Before changing `engine/scoring.py` weights or adding/removing a scoring signal |
| [docs/spatial-world-model.md](docs/spatial-world-model.md) | Static mechanics + semantic-map world model: scope, schema, resource bounds, validation, and rollout gate | Before changing `backend/bsdraft/world/`, its geometry bootstrap/artifact, or adding a mechanics signal to scoring |
| [docs/item-winrate.md](docs/item-winrate.md) | Data-driven `/api/loadout` picks: single-item-owner inference (estimator, gate, biases) and the profiles→build→publish→serve pipeline | Before changing `engine/loadout.py`, `data/itemstats_build.py`, `engine/itemstats.py`, `collect/profiles.py`, the `itemstats.json` artifact, or `data/reference/loadout_usage.json` (players'-choice picks), `data/reference/pro_loadouts.json` (tournament picks), `engine/gadget_*.py` (map and matchup rules) |
| [docs/readiness.md](docs/readiness.md) | What an under-leveled brawler or a missing Buffy costs: the power-deficit and Buffy estimators, their placebo gates, the daily Buffy panel, and the conservative shipping rule behind `readiness.json` | Before changing `data/readiness_build.py`, `data/buffy_*.py`, `collect/buffy_panel.py`, `scripts/export_readiness.py`, `scripts/export_buffy.py`, `data/reference/readiness.json`, or anything that prices power or Buffies into a score |
| [docs/purchase-advisor.md](docs/purchase-advisor.md) | The `/purchases` "what to upgrade next" page: data reality, scoring, the curated `economy.json` table, and the `/api/purchases` endpoint | Before changing `engine/purchases.py`, `data/reference/economy.json`, the `/api/purchases` endpoint, or `frontend/components/PurchaseAdvisor.tsx` |
| [docs/adsense-go-live.md](docs/adsense-go-live.md) | Enabling the env-gated ad slots without halting ad serving | Before touching `AdSlot.tsx`, `ads.txt`, or enabling AdSense |
| [deploy/roster-tunnel.md](deploy/roster-tunnel.md) | Cloudflare Tunnel setup for per-visitor roster (`roster.brawldraft.com`) | When touching roster personalization or tunnel/launchd config |
| [PLAN.md](PLAN.md) | Goals, competitive landscape, phased roadmap | For scope/why questions or when planning new features |
| [README.md](README.md) | Public-facing overview, feature summary, quickstart | For the product pitch or user-visible behavior |
| [CHANGELOG.md](CHANGELOG.md) | Dated log of notable user-visible changes | After shipping one — add an entry; or when summarizing what shipped |

`Notes/` holds personal planning scratch notes — not maintained documentation.
