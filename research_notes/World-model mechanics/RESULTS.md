# World-model mechanics: does literal brawler data add anything the model lacks? (2026-12-08)

Exploratory, **not pre-registered**. Read the numbers as a go/no-go signal for more world-model
investment, not as grounds to ship. Code: `backend/scripts/world_mechanics_coldstart.py` (both
tests). Mechanics: `data/world/drafts/mechanics_all_brawlers.json` (109/109 released brawlers,
machine-extracted from the fandom wiki by `backend/scripts/extract_wiki_mechanics.py`; its
infobox values match the hand-sourced 10-brawler draft exactly). Raw output:
[coldstart_results.json](coldstart_results.json), [residual_results.json](residual_results.json).

## Data

The published model `winprob.npz` (archive model, era 2026-11-11, trained through
2026-11-26 04:55Z, 11.48M games). Scored on **380,776 games played after that**
(2026-11-26 05:02Z → 2026-12-08 13:54Z) on the 26 maps the model pins, so no scored game was in
training. A replica of the served forward pass matches `WinProbModel.prob` to 4e-8.

## Test 1 — new-brawler stand-in

For each of the 109 brawlers, its three learned rows (embedding, counter P, counter Q) are
replaced and its games re-scored (2.22M brawler-game pairs):

| Stand-in for the brawler | Log loss | Share of the "average brawler" → "real rows" gap closed |
| --- | --- | --- |
| Real trained rows (ceiling) | 0.66781 | 100% |
| Average of all other brawlers (what serving does today) | 0.67418 | 0% |
| Average of its class | 0.67276 | 22% |
| Ridge from mechanics | 0.67329 | 14% |
| Ridge from mechanics + class | 0.67273 | 23% |

Paired brawler-level bootstrap, mechanics + class minus class: **−0.00003 [−0.00049, +0.00043]**,
57 of 109 brawlers better. Mechanics beat the plain average but carry **nothing beyond class**.
Neutral. Per the ship rule, nothing changes in serving. (Cheap and worth noting: the class average
alone beats today's global-mean fallback by 0.0014 [0.0008, 0.0020] on a new brawler's games.
That is a serve-time change outside the world model.)

Caveat: the rest of the network was trained with each brawler present, so this is an optimistic
single-model proxy, not a retrain per brawler.

## Test 2 — do mechanics explain the model's errors, by map?

The model's logit is a fixed offset. A small logistic term on
`d = Σ mechanics(team A) − Σ mechanics(team B)` (range, log health, log DPS, move speed, lob,
splash; standardized) is fit on the earlier 60% of the games (to 2026-12-05 02:54Z) and scored on
the later 40% (152,311 games). Δ = change in test log loss vs the model alone (negative = better).
CIs are game-level bootstraps and so are too narrow (games share players and brawlers).

| Term | Mechanics | Class | Class + mechanics | Mechanics beyond class |
| --- | --- | --- | --- | --- |
| Global | −0.00043 | −0.00082 | −0.00090 | −0.00008 [−0.00013, −0.00003] |
| Per mode | −0.00059 | −0.00094 | −0.00114 | −0.00020 [−0.00033, −0.00006] |
| Per map | −0.00062 | −0.00070 | −0.00094 | −0.00024 [−0.00037, −0.00010] |

Shuffling which brawler gets which mechanics (10 placebos per row) gives at best −0.00035 (global),
−0.00045 (mode) and −0.00045 (map). The real mechanics beat every placebo.

Reading:

- **Mechanics carry a real but tiny signal beyond class:** about 0.0002 log loss, mostly at the
  mode level. For scale, the retrain gate's seed noise is 0.0035, and reply-aware seats
  (−0.0004) did not ship.
- **The map dimension adds almost nothing.** Class + mechanics: global −0.00090, per map
  −0.00094. Spatial geometry is the main thing scaling map tracing would buy, and its ceiling looks
  low here. The model's map embedding already prices map × brawler.
- Part of every gain here is drift since 2026-11-26 (a balance change landed 2026-12-01).
  Any per-brawler correction absorbs drift, which is why shuffled placebos also help. A retrain
  would take some of it back.

## Decision

- Nothing ships to scoring.
- **Don't scale map tracing (world-model step 3) on this evidence.** Per-map mechanics
  interactions add nothing over a global term.
- Worth a pre-registered test if pursued: mechanics as side features *inside* a retrain (a
  mode-conditioned term), judged by the normal retrain gate. Expected size ≈0.0002, likely below
  what the gate can see.
- Separate, cheap and outside the world model: a class-mean fallback for brand-new brawlers
  instead of the global mean.
