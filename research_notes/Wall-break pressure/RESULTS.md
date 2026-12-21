# Wall-break pressure term: results (scored 2026-12-20)

**Verdict: fails the pre-registered gate. Nothing ships, and E2 is not run** (gate step 1 in
[DESIGN.md](DESIGN.md)). Once the model's prediction is known, a tank is not measurably worse in a
lobby full of wall-breakers. Adding the term makes Brawl Ball slightly worse, Sneaky Fields included.

**Data.** β fit on 11,482,633 archive games (era start through the archive model's cutoff).
Scored on E1: 885,155 home-crawler games (589,543 lobbies) played after that cutoff. Model
`f746d4e9…`. Runtime 16 min. Raw output: `data/processed/wall-break/results_E1.json`.

## The fit (archive, model logit as offset)

| Term | β (logit per unit) | SE |
|---|---|---|
| **Primary: K × (tanks_A − tanks_B), core list** | **−0.0081** | 0.0012 |
| Broad list | −0.0084 | 0.0008 |
| Placebo lists (mean of 100 class- and pick-rate-matched draws) | −0.0055 | |

- The sign is as hypothesized, but the size is tiny. One tank, with one more non-tank wall-breaker
  in the lobby, costs about 0.2 win-rate points.
- **About two thirds of it is not about walls.** Same-class non-breakers with similar pick rates
  give β = −0.0055 on average.
- **The per-class fit puts nothing on tanks:** Tank +0.0001 ± 0.0013. Assassins (+0.015) and
  Controllers (+0.010) gain when breakers are around, and Supports lose (−0.008). The one-parameter
  term was picking up those classes, with tanks standing in as their mirror image.
- Per mode, β is largest in Bounty (−0.023) and Knockout (−0.019). **Brawl Ball: −0.0037 ± 0.0024,
  not significant.** Heist goes the other way (+0.004).

## Held-out (E1)

| Blend (DEFAULT_WEIGHTS, model slot swapped) | AUC |
|---|---|
| Base (production) | 0.624779 |
| + primary term | 0.624774 |
| + per-class | 0.624733 |
| + broad | 0.624765 |
| + per-mode β (exploratory) | 0.624800 |

| Paired ΔAUC vs base, lobby-clustered bootstrap | Δ [95%] |
|---|---|
| **Primary (1,000 reps)** | **−0.000005 [−0.000017, +0.000007]**: fails (lower bound ≤ 0) |
| Per-class | −0.000049 [−0.000093, −0.000013]: hurts |
| Broad | −0.000015 [−0.000031, +0.000002] |
| Per-mode β | +0.000020 [+0.000001, +0.000037]: exploratory, see below |
| Brawl Ball only | **−0.000080 [−0.000114, −0.000046]: hurts** |
| Sneaky Fields only (overlaps the discovery data) | **−0.000159 [−0.000234, −0.000091]: hurts** |
| Knockout / Bounty | +0.000044 / +0.000047, lower bounds > 0 |
| Non-Brawl-Ball (never examined in discovery) | +0.000009 [−0.000003, +0.000020] |
| Mythic+ | +0.000009 [−0.000006, +0.000024] |

- Model alone: log-loss 0.668313 → 0.668315 with the term, slightly worse.
- Placebo ΔAUC: mean −0.000004 (sd 0.000004). The real term sits at p = 0.75 among them, so it
  does no better than a random list of the same classes.
- The per-mode variant's interval clears zero, but it was a secondary arm. Its gain is about
  1/35 of the mode-specific counter's, and it comes from Knockout and Bounty, not Brawl Ball. Not
  worth shipping, and it does not support the wall story: Brawl Ball is the mode where walls should
  matter most.

## Why the exploratory scan saw −2 points

The scan compared each brawler's **raw** win rate across lobbies. The model already prices most of
that gap: its counter head scores every tank-vs-brawler pair (tank into Colt, tank into Brock), and
per-brawler strength is in its embeddings. What is left after the model is about 0 in Brawl Ball
and slightly positive on Sneaky Fields, which is why the correction hurts there. This is inferred
from the raw gap being large while the conditional one is not; the raw gap itself was not re-fit
on the archive.

## The motivating board

Ours Chester + Griff, theirs Ruffs / Rico / Bull. None of them is a **non-tank core**
breaker: Chester, Griff and Ruffs break walls only through a cycling Super, a gadget and a star
power, and Bull is a tank. So the primary term is 0 on this board. Under the broad list K = 3, and
Rosa's model value would drop about 0.6 points, about 0.3 on the blended score (61.0 → ~60.7).
The rail would not change.

## Caveats

- Match-level (full 3v3), not pick-level. Same limitation as Results 4–5 in `docs/model-evaluation.md`.
- Archive model only. The live model on 2026-12-20 is a crawler-only retrain (`72d3ad00…`) that
  can't be scored on E1 without leakage. A weaker model might leave more of the raw gap unpriced.
- The wall-breaker list comes from the wiki's default-kit text and does not know which gadget or
  star power a player has equipped (battle logs don't record it).

## Reproduce

```bash
PYTHONPATH=backend .venv/bin/python "research_notes/Wall-break pressure/eval_wallbreak.py" --set E1
```

Needs `data/processed/winprob.npz` = sha `f746d4e9…` and the archive in
`data/raw/ranked-balance-2026-12-01`. About 16 minutes. It caches the archive logits under
`data/processed/wall-break/`.
