# Wall-break pressure term: design (pre-registered 2026-12-20, before any held-out scoring)

**Question.** Tanks need cover to close distance. When the lobby has several brawlers that destroy
walls, does a tank lose value that the production model does not already price? Concretely: does
adding a "wall-break pressure × tank" term to the model improve held-out outcome prediction inside
the production blend?

**Where the hypothesis came from (disclosed).** On 2026-12-20 the user flagged an all-tank rail on
Sneaky Fields (ours Chester + Griff, theirs Ruffs / Rico / Bull, Mythic, last pick). An exploratory
scan of crawler games found that tanks win about 2 points less, relative to other classes, in
lobbies with at least two non-tank wall-breakers (Sneaky Fields Mythic+, n = 83k, placebo p = 0.003;
all Brawl Ball Mythic+, p = 0.08). That scan used a hand-picked list (Colt, Brock, Dynamike, Shelly,
Griff) and looked **only at Brawl Ball**, over every crawler game up to about 2026-12-21 00:30 UTC.
The evaluation window E1 below overlaps that scan for Brawl Ball. The other five modes were not
examined.

## Wall-breaker list (fixed here, sourced)

From the cached Fandom wikitext in `data/processed/wiki-mechanics-cache/` (one file per brawler).
A brawler is a **core wall-breaker** if its Super destroys obstacles in the default kit:

> Bo, Brock, Bull, Colt, Dynamike, El Primo, Frank, Grom, Nani, Pearl, Piper, Shelly, Tara, Tick

The **broad** list adds brawlers that break walls only through a gadget, a star power, a
hypercharge, one of several cycling Supers, or a conditional pull:

> + Bolt, Chester, Gene, Gray, Griff, Moe, Ruffs, Stu

Jae-Yong has no cached page and counts as a non-breaker. Tanks on the core list (Bull, El Primo,
Frank) are **left out of the primary count**, so the term cannot just re-learn the known
two-tank penalty.

## The term (primary: one parameter)

For a game with teams A and B:

- `K` = number of non-tank core wall-breakers in the whole lobby (both teams, 0–6)
- `f = K × (tanks_A − tanks_B)`, with Tank being the reference class (`class_overrides.json` applied)
- corrected model: `logit P' = logit P_model + β·f`. The hypothesis predicts β < 0.

`β` is fit once, by logistic regression with `logit P_model` as a fixed offset, on the pinned
Ranked archive (`data/raw/ranked-balance-2026-12-01`, era start 1794355200 through 1795668913 inclusive).
The archive was never looked at for this hypothesis. Nothing else is fitted.

**Model:** `winprob.npz` sha `f746d4e9…`, the archive model whose training ends at 1795668913. The
live model on 2026-12-20 (`72d3ad00…`, crawler-only, 812k rows) trained on crawler games
through 2026-12-20, so it would leak into E1. A shipped version would refit β against whatever
model is live.

## Evaluation sets

- **E1:** home-crawler games in `data/raw/matches.jsonl` with 1795668913 < ts ≤ 1797814800
  (2026-12-21 01:00 UTC), on a Ranked map of the six modes, with all six brawlers known. Same filter
  as the mode-specific counter test.
- **E2 (fresh):** the same filter with ts > 1797814800. No game here existed when this was written.

## Primary endpoint and gate

ΔAUC of the production blend with P' minus the same blend with P, on E1. The blend is
`DEFAULT_WEIGHTS` as live: .40 model / .25 map / .05 synergy, counter 0. Map and synergy features
come from archive tables (`build_tables`, global) and are antisymmetric team-A advantages, as in
`research_notes/Mode-specific counter/`. The CI is a paired bootstrap clustered by lobby (six
player tags) with 1,000 reps.

**Gate:**
1. If the E1 95% lower bound is ≤ 0, stop and ship nothing.
2. If E1 passes, freeze β and the script, and score E2 once it holds ≥ 300,000 games. Ship only if
   the E2 lower bound is also > 0. This follows the reply-aware lesson: that change shipped on one
   neutral test and then failed a fresh re-test.

## Secondary (reported, not gating)

- Model alone: Δ log-loss and ΔAUC of P' vs P.
- Per mode, and the **five non-Brawl-Ball modes pooled**: the part of E1 the discovery scan never
  touched.
- Mythic+ only (lowest tier in the lobby ≥ 13).
- Variants, each fit on the archive the same way: a per-class β for all 7 classes (non-tank
  classes count wall-breakers other than themselves); the broad list; a separate β per mode.
- Sneaky Fields alone (it is in the discovery data, so this one is descriptive only).
- Placebo: 100 draws that replace the non-tank core list with non-breakers matched on class and
  similar pick rate, refit on the archive and scored on E1. Reports where the real ΔAUC falls.
  This checks for "tanks dislike ranged lobbies" as opposed to anything about walls.
- The motivating board: how its rail would change.
