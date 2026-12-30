# Model Evaluation — How the draft signals are weighted, and whether that should change

For the current release see [predictive counters](#predictive-counters).
The objective blend uses map results, a model forecast, role fit and available
ally synergy. The separate head-to-head bar has zero weight. Readiness and
personal history adjust the result after blending. Mastery is display-only.
Earlier ablations below describe the weights at the time of each experiment.

This doc records the held-out ablation that tunes those weights. It has been run twice —
June 2026 on ~40k matches, and **August 2026 on ~995k matches** — and the headline finding
**reversed** between runs as the dataset grew 25×.

> TL;DR (2026-08-10, n = 995,135) — Draft is a small but real edge (AUC ~0.59–0.65 by mode;
> matchmaking equalizes teams). **The retrained net now out-discriminates every empirical
> signal** (AUC .625 vs .608 for the blend) — a full reversal of the June result, where the
> empirical side out-ranked a weaker net and earned ~69% of the stacker weight (it now earns
> ~22%). **Context-dependent (per-map/mode) weighting still does not help.** Applied
> rebalance: `model .20 → .40`, funded by `map .32 → .25`, `synergy .15 → .05` (its
> conditional coefficient is ~0 in every mode), `counter .23 → .20`.
>
> **2026-12-02 (Result 4):** draft-*stage* weighting doesn't help either (tested at board level over
> all 72 snake orders). What helped was data: merging the 11.5M-game Ranked archive into the stats
> raised the board-level ranking AUC from .603 to .636.

## Method (leakage-free by construction)

Three scripts, run over the labeled Ranked matches:

- [`scripts/ablate_components.py`](../backend/scripts/ablate_components.py) — net vs. empirical signals, head-to-head.
- [`scripts/ablate_context.py`](../backend/scripts/ablate_context.py) — does the right weighting move by mode?
- [`scripts/sweep_blend.py`](../backend/scripts/sweep_blend.py) — concrete full-blend candidates (model + trio), scored as shippable fixed weight sets.

Design choices that keep the comparison honest:

1. **The net is re-trained on the train split inside the harness.** The shipped model was
   trained on data that has since grown, so reusing its holdout would leak. We retrain with
   the same recipe (incl. early stopping) so the net is calibrated, not overtrained.
2. **Empirical stats are built on the train rows only**, then scored on held-out rows.
3. Each draft signal is expressed as an **antisymmetric team-A advantage** (map/synergy as a
   team-vs-team difference, counter as the directed cross-matchup), so a positive score means
   "team A favored" and swapping teams negates it.
4. Calibration / stacking logistic regressions are fit with **cross-validation on the
   out-of-sample features**, so reported probabilities never see their own label.
5. For the per-mode test, features are **5-fold cross-fit over the full dataset** (each fold's
   stats come from the other folds) so per-mode estimates are stable.

## Result 1 — the net now subsumes most of the empirical signal (reversed from June)

Held-out validation (n = 149,270), all predictors well-calibrated (ECE ≤ 0.003):

| Predictor | log-loss | acc | AUC |
|---|---|---|---|
| always 0.5 | 0.6931 | .500 | — |
| net only | 0.6673 | .588 | **.625** |
| empirical blend only | 0.6740 | .576 | **.608** |
| net + empirical | 0.6667 | .589 | **.626** |

Standalone AUC of each raw signal: map `.608`, synergy `.584`, counter `.590`, blend `.608`, net `.625`.

- The **net out-discriminates the empirical blend** (.625 vs .608), and stacking the blend on
  top of it adds almost nothing (+.001 AUC). The embeddings have absorbed what the count
  tables know, plus interactions they can't represent.
- The stacker now assigns **~78% of the weight to the net, ~22% to the empirical side** — the
  exact mirror of June's 31/69. The June table (n = 6,031 val: net .567, blend .581) is kept
  below for the record; the flip tracks the net's training set growing 40k → 995k matches
  (shipped-model AUC .576 → .627 across the same period).

<details>
<summary>June 2026 run (n = 40,208) — the superseded result</summary>

| Predictor | log-loss | acc | AUC |
|---|---|---|---|
| net only | 0.6861 | .547 | .567 |
| empirical blend only | 0.6831 | .556 | .581 |
| net + empirical | 0.6826 | .560 | .583 |

Stacker: ~69% empirical / ~31% net. Standalone: map .568, synergy .564, counter .570.
</details>

## Result 2 — context-dependent weighting still does not help

Cross-fit over all 995,135 matches, per mode. `map/syn/cnt` are the standardized weights each
empirical signal earns; the AUC columns compare **fixed** (shipped weights), **global-refit**
(one logistic over all rows), and **mode-refit** (a logistic refit within the mode):

| Mode | n | map | syn | cnt | AUC fixed | global-refit | mode-refit |
|---|---|---|---|---|---|---|---|
| Gem Grab | 157,653 | +.24 | −.03 | +.19 | .600 | .602 | .602 |
| Brawl Ball | 159,981 | +.26 | −.10 | +.23 | .595 | .599 | .600 |
| Knockout | 168,114 | +.27 | −.02 | +.12 | .588 | .592 | .592 |
| Hot Zone | 158,166 | +.41 | −.10 | +.23 | .631 | .636 | .636 |
| Heist | 188,403 | +.51 | −.08 | +.16 | .641 | .648 | .647 |
| Bounty | 162,818 | +.28 | −.03 | +.11 | .587 | .592 | .592 |

- **`mode-refit` ≈ `global-refit` in every mode** (within ±0.001 AUC), on 26× the June sample.
  Context-dependent weighting remains not worth building.
- **Synergy's conditional coefficient is negative in all six modes** (−.02 to −.10): given map
  and counter, the pair-winrate tables add nothing — they are redundant, not informative.
  (Standalone, synergy still ranks at .584 — the redundancy is conditional.)
- What varies is still **how much draft matters at all**: Heist (.65) vs Bounty/Knockout
  (~.59). That's a confidence signal, not a reweighting one.

> **Draft-phase weighting — tested 2026-12-02, no gain.** Completed matches carry no pick
> order, so the phase test is board-level: replay every holdout board over all 72 snake orders
> and ask whether a blend ranks the *winning* draft's picks higher. Weights fitted per stage
> (open seats vs the last pick, plus two new safety signals) ranked new games no better than
> `DEFAULT_WEIGHTS` (ΔAUC −0.0008, 95% [−0.0051, +0.0033]). See Result 4.

## Result 3 — the applied change: shift weight from the trio to the model

Held-out AUC of **fixed** full-blend candidates (model + trio in one linear mix, prob-unit
values as `score_candidate` blends them; no fitting, so no overfit):

| Full-blend weighting (model/map/syn/cnt) | held-out AUC |
|---|---|
| June-2026 shipped `.20 / .32 / .15 / .23` | 0.6245 |
| pre-June `.20 / .40 / .15 / .15` | 0.6248 |
| **chosen `model-40` `.40 / .25 / .05 / .20`** | **0.6262** |
| `model-50` `.50 / .20 / .05 / .15` | 0.6260 |
| `model-60` `.60 / .16 / .02 / .12` | 0.6257 |
| `model-70` `.70 / .10 / .00 / .10` | 0.6252 |
| net-only `.90 / 0 / 0 / 0` | 0.6247 |
| refit ceiling (train-fit, val-scored) | 0.6267 |

- The curve **plateaus at model .40–.50 and falls off toward net-only** — the trio still earns
  its keep as a complement, just not as the majority partner. Note net-only ≈ the June-2026
  shipped weights: leaving the weights untuned wastes the whole model upgrade.
- `model-40` beat the shipped weights in **200/200 paired bootstrap resamples** and sits within
  .0005 AUC of the linear ceiling.
- The unconstrained refit's raw weights (e.g. a negative counter coefficient) are collinearity
  artifacts — the net has absorbed the counter signal — which is exactly why the decision is
  made on fixed candidates, not the refit.

**Applied change** ([`scoring.py`](../backend/bsdraft/engine/scoring.py)): `model 0.20 → 0.40`,
`map 0.32 → 0.25`, `synergy 0.15 → 0.05`, `counter 0.23 → 0.20` (role, mastery, personal
unchanged).

**Why keep synergy at .05 instead of 0?** Match-level redundancy is not candidate-level
uselessness: mid-draft, with two allies picked and no model-visible enemy comp, the pair
tables are still the only "fits with what we have" signal, and the blend renormalizes over
active signals — a small weight keeps that behavior (and its explanation in the UI) alive at
negligible cost (.0002 AUC vs the best syn-0 candidate).

## Limitations

- **Low ceiling.** Ranked matchmaking equalizes teams (base team-A win-rate 0.510), so no
  weighting scheme pulls far past ~0.63 AUC pooled. The honest claim is "a small, real draft
  edge," not "predicts winners."
- **Match-level ≠ candidate-level.** The reweight direction transfers; exact magnitudes don't.
- The reweight's downstream effect on *pick rankings* can't be validated against outcomes (no
  pick-level labels), so the change stays on the conservative side of the plateau.
- **These weights chase the model's quality.** The 69/31 → 22/78 flip shows the optimal blend
  moves with the net's training set. Re-run the suite after major dataset growth or an
  architecture change; the sweep exists so that check is one command.
- **Masked-model note (2026-08-12).** The shipped net is now trained on masked partial drafts
  (see [MODEL_CARD.md](MODEL_CARD.md)), and the engine feeds it the live board directly instead
  of completing teams with top-meta picks. This suite evaluates all signals at *full comps*
  (match-level labels are all that exist), so its weight calibration point is unchanged, and the
  retrain was gated by a paired full-comp comparison against the previous checkpoint. What did
  change is the model signal's mid-draft behavior: it now reads closer to 0.5 early (honest
  marginal) instead of the wider completion-based spread the weights were originally swept
  against. That can't be validated here for the usual reason (no pick-level labels) — but note
  the ablation scripts train their own *unmasked* nets internally, so their net-vs-empirical
  comparison remains apples-to-apples across reruns.
- **Role is confidence-scaled, not flat (2026-08-18).** `role_fit` is a hand-set mode×class prior
  and is *not* part of the validated ablation above (the sweep tunes only map/model/counter/
  synergy). Because Ranked compresses empirical `map_wr` into a narrow band while role spans a wide
  hand-set range, at its nominal 0.10 weight role was delivering ~29% of the first-pick ranking
  spread — co-equal with map — and, being map-invariant, it flat-topped the same archetypes across
  every map of a mode. Role now shrinks toward neutral by each candidate's own map-data confidence:
  `role_eff = 0.5 + (1 − map_conf)·(role_fit − 0.5)`. On well-sampled maps role nearly drops out
  (Crystal Arcade: role's effective ranking influence fell 29% → 10%, map now primary) so rankings
  track real per-map win-rate; on freshly-rotated / zero-data maps `map_conf → 0` and the full
  archetype prior remains, which is exactly where it earns its keep. The weight and renormalization
  are unchanged — only the role *value* is gated. Not outcome-validated (no pick-level labels), same
  caveat as the rest of the trio.

## Within-team synergy — the class-synergy term (2026-08-27)

**Question that started it:** the recommender kept surfacing redundant picks — a second tank
after a tank, Grom after Sprout (two immobile throwers, both dived by one assassin). Why doesn't
the win-prob net discount that on its own?

**Root cause (architecture).** The net's team strength is `S(team) = MLP(mean(brawler_emb), ctx)`.
Mean-pooling is order-invariant but *collapses composition*: strip the MLP's one ReLU and `S`
reduces to a pure sum of independent per-brawler contributions (`TEAM_SIZE` is fixed, so the mean's
denominator never varies), making a brawler's marginal value independent of its teammates —
redundancy is then *unrepresentable*. The only explicit interaction term, the counter head
`PA·QB − PB·QA`, is exclusively cross-team; there was **no within-team interaction term at all**.

**The fix that shipped.** A learnable symmetric **class×class** synergy matrix `M` (7 archetypes),
entering the logit as `T(A) − T(B)` with `T(team) = Σ_{i<j} M[cls(i), cls(j)]` (see
`models/winprob.py` / `models/serve.py`, `--class-synergy`). Archetype-level rather than
per-brawler on purpose: it pools *every* same-class pairing in the data into one estimate — 28
parameters over ~1.8M matches — where a per-brawler synergy embedding is starved (redundant pairs
co-occur rarely) and swings wildly across retrains. The sign is never assumed; the data decides.

**What the data actually supports — and it's weak.** Isolated from individual brawler strength,
the redundancy signal is *comparable in size to seed noise*:

- **Throwers (Artillery) are the one archetype whose same-class anti-synergy reproduces** across
  seeds (diagonal ≈ −0.03 to −0.07; negative in every run) — the Grom+Sprout intuition, learned.
- **Two tanks is NOT penalized, correctly.** Raw outcomes say stacked tanks *win* (Brawl Ball
  win-rate by tank count: 0→0.48, 1→0.52, 2→0.55, 3→0.59 over 573k matches), and it is **not a
  skill artifact** — `corr(tank_count, tier) = −0.14` (weaker players stack tanks and still win).
  The class term's Tank diagonal sits near 0: tanks win on *individual strength* (the strength
  term), not on stacking synergy — so the model keeps them, which is right.
- Every other archetype's diagonal is noise around zero (flips sign across seeds; full-matrix
  seed-to-seed correlation only ≈ +0.6).

**Two levers that did *not* work** (removed, not shipped):

- **Rank-weighting** the loss toward high-tier games (to learn the high-rank truth that stacked
  throwers stop winning above Mythic) was *counterproductive* in every variant — at high rank the
  few double-thrower comps that appear are played deliberately/well, so the residual anti-synergy
  *shrank*. It also trims the (correct) tank behavior. Confirmed across both the per-brawler and
  class parameterizations.
- **L2-regularizing** the class matrix to isolate "throwers only" *backfired*: shrinking toward 0
  drags the thrower signal (~0.05) down into the noise band (~0.02), where it flips sign across
  seeds — seed correlation went from +0.59 (plain) to −0.08 (regularized). Signal and noise are
  the same size; a magnitude penalty can't separate them.

**It then fell out of production for a week (2026-08-27 -> 2026-09-03).** Worth recording,
because nothing was broken and nothing errored. `--class-synergy` was declared `store_true`, and
`scripts/collect.py`'s unattended `--retrain-on-shift` argv never passed it, so every automatic
retrain rebuilt the model *without* the term; `collect.py` publishes on training success
unconditionally, so each one went straight to the `data-latest` release and the live API's
hot-swap. It was found only by loading the published `winprob.npz` and reading `_config`
(`class_synergy: False`, no `class_syn` / `brawler_class` arrays) against `git show
HEAD:data/processed/winprob.npz` (`True`, both arrays present). Three guards now: the flag is
`BooleanOptionalAction` defaulting **on**, the unattended retrain workflow names it explicitly,
and `scripts/export_model.py` refuses to overwrite an artifact with one that has
fewer capabilities (a `True` config flag going `False`, a set value going `None`/absent — which
is how `mask_row`, i.e. partial-draft support, would vanish — or a weight array disappearing),
unless `--allow-capability-downgrade` is passed. The refusal exits non-zero on stderr, so
`retrain-model.yml` updates the `model-stale` issue instead of publishing. See
`backend/tests/test_export_capability_guard.py`.

Restoring it does **not** endanger the unattended retrain gate, which was the open worry — the
+0.0034 figure below is measured against the *strength+counter ablation baseline*, not against
the previous checkpoint the gate actually compares to. Re-measured 2026-09-03 by running the
exact production command (`--class-synergy --candidates 3 --max-full-delta 0.0035`) against the
then-current no-synergy checkpoint on 2.27M matches: candidate deltas **+0.0005 / +0.0002 /
+0.0002**, best-of-3 chose seed 2 at **+0.0002** — comfortably inside the 0.0035 gate. The
learned same-class diagonal reproduced the documented shape (Artillery −0.035, Support −0.041,
Controller −0.024, Tank −0.005, Marksman and Damage Dealer positive): throwers discounted,
tanks essentially untouched.

**Shipping decision.** The plain, all-rank class-synergy term is shipped as a *gentle, honest
nudge*: it reproducibly discounts throwers and leaves everything else ~unchanged. Cost is
**+0.0034 full-comp val logloss / −0.008 AUC** vs. the strength+counter baseline — right at the
~0.0035 seed-noise floor, i.e. roughly accuracy-neutral. (That "floor" was later found to be the incumbent's in-sample edge, not seed noise: [Retrain gate leakage](../research_notes/Retrain%20gate%20leakage/RESULTS.md).) The broader lesson: **redundancy
discounting is barely learnable from this (mid-ladder) data** — the effect is real only for
throwers and only weakly; anything stronger or cleaner would need high-rank data (unavailable) or
a deliberate heuristic, not more model tuning.

## Result 4 — archive-fed stats and draft-stage weights (2026-12-02)

Board-level test on 2,756 crawler lobby-boards played after the published model went live,
with 1,358 more as a supplemental holdout. The method is pre-registered and the inputs are pinned:
[`research_notes/Archive-fed signals/`](../research_notes/Archive-fed%20signals/RESULTS.md).
The score is the AUC of D, the winning team's expected pick percentile minus the losing team's,
averaged over the 72 snake orders. All arms use the same published model.

| Blend | AUC (primary) |
|---|---|
| `DEFAULT_WEIGHTS`, crawler-only stats (8,660 games; production before) | 0.603 |
| **`DEFAULT_WEIGHTS`, crawler + 11.5M-game archive (shipped)** | **0.636** |
| Stage weights + exposure/response, same merged stats | 0.635 |
| Model marginal alone, same merged stats | 0.636 |
| Popularity (map use-rate) | 0.534 |

- **The data was the lever, not the weights.** The archive merge adds +0.033 [+0.017, +0.049], and
  +0.047 on the supplemental holdout. Stage-fitted weights add −0.001 over it. The fit leaned on
  the model more at the last pick (.39 → .57), but that ranks no better on new games.
- **Among snake seats, suggestions carry the most signal at the last pick.** The gap between
  winners' and losers' pick percentiles is +5.5 points there, against +4.6 in open seats
  (+4.9 on blind boards). A top-3 pick wins 8.4 points more often there, against 6.2 in open seats.
- **On merged stats the blend ≈ the model alone** (Δ < 0.001), continuing Result 1's trend.
- `exposure` and `response` ship dormant (zero weight, never computed). Turning them on needs a
  fresh holdout, (c) beating `DEFAULT_WEIGHTS` with a lower bound above zero, and re-centring
  them first: `response` is a soft minimum and sits below 0.5 for nearly every candidate.
- 2026-12-06: PR #63 switched them on for open seats as a design choice, on this neutral result.
  It was reverted the same night under the owner's rule that a change ships only if it measurably
  helps. It returns only by passing the gate above on boards played after this test.
- 2026-12-07 re-test on 12,000 fresh snake boards (Dec 2–6), pre-registered: ΔAUC −0.0004,
  95% [−0.0024, +0.0017]. Gate failed; they stay off. The same run found `DEFAULT_WEIGHTS` now
  beats the model alone by +0.004 [+0.001, +0.007]. See
  [`research_notes/Reply-aware retest/`](../research_notes/Reply-aware%20retest/RESULTS.md).

## Result 5 — mode-specific matchup table (2026-12-03)

The `counter` signal reads a head-to-head win rate pooled over every mode. A pre-registered test
built pooled and per-mode tables from the 11.5M-game archive and scored the production blend on
130,253 later crawler games, using the archive model `f746d4e9…`. Full write-up:
[`research_notes/Mode-specific counter/`](../research_notes/Mode-specific%20counter/RESULTS.md).

- **The pooled counter slightly hurts the blend:** −0.0007 AUC [−0.0009, −0.0005] against no
  counter. Given the model it earns a negative coefficient, because it double-counts overall
  strength borrowed from other modes.
- **The mode-specific table fixes the harm but adds nothing:** +0.0007 [+0.0005, +0.0009] over
  pooled, which passes the gate, and ≈ no counter. Standalone it is far better (AUC 0.588 → 0.613;
  Bounty 0.560 → 0.598), but the model already prices matchups.
- Gains are concentrated in Bounty, Knockout and Brawl Ball. Gem Grab, Hot Zone and Heist are
  within noise. Match-level only: whether matchups matter more at the last pick needs a board-level
  test on a fresh holdout.
- **Decision (2026-12-06): counter weight 0.20 → 0.** It matches the "no counter" arm, which is
  ≥ both tables here and costs no memory on the 512 MB host. Prompted by a live board: Bridge Too
  Far, Mythic, enemy Lola first → Bibi #1 on CTR 63 (Bibi vs Lola pooled: 854 games, two-thirds
  outside Heist). On that map Bibi is 19–23 against Lola and 54.3% overall (6.8k games), while
  8-Bit is 57.0% against Lola (2,041 games) and 59.1% overall (168k), #1 of 95. The value is still
  computed and shown on the board; it no longer enters the score. The model's own matchup term is
  untouched and still lifts Bibi there (empty board 8-Bit .589 > Bibi .566; with Lola Bibi .584 >
  8-Bit .558); that is a model question for the next retrain, not a blend weight.

## Result 6: wall-break pressure (2026-12-20), no gain

Prompted by an all-tank rail on Sneaky Fields: does a tank lose value when the lobby has several
brawlers that destroy walls? A raw scan of Brawl Ball games said yes: about −2 points against other
classes. The pre-registered test added a one-parameter term to the model logit,
`β × K × (tanks_A − tanks_B)`. K counts non-tank brawlers whose Super destroys walls, per the cached
wiki. β was fit on the 11.5M-game archive and the term was scored on 885,155 later crawler games
with the archive model `f746d4e9…`. Full write-up:
[`research_notes/Wall-break pressure/`](../research_notes/Wall-break%20pressure/RESULTS.md).

- **Fails the gate:** ΔAUC −0.000005 [−0.000017, +0.000007]. It **hurts in Brawl Ball**
  (−0.00008 [−0.00011, −0.00005]) and on Sneaky Fields itself.
- The model most likely already prices the raw gap: its counter head scores each tank-vs-breaker
  matchup. Given the model, the archive's Brawl Ball β is −0.0037 ± 0.0024, not significant.
- What β is left is not about walls. Lists of same-class non-breakers with similar pick rates
  reproduce two thirds of it (placebo p = 0.75 on ΔAUC). A per-class fit puts Tank at 0 and
  Assassins and Controllers above it.
- Do not build a wall-break signal from class-level lists. A real test would need per-map
  destructible-wall geometry (`backend/bsdraft/world/`) and equipped-gadget data, and the battle log
  doesn't record gadgets.

## Predictive counters

December 13, 2026. The draft board requests a forecast for the acting
team on picks one through five in Mythic, Legendary and Masters solo
queue. The first team acts at one, four and five. The second team acts
at two and three, then takes [the sixth pick](#sixth-pick-experiment)
with no reply left. Blind drafts, out-of-order entries and requests
without supported forecast inputs keep the previous scorer.

### How the forecast works

[The NumPy scorer](../backend/bsdraft/engine/late_strength.py) starts with
every data-backed legal brawler covered by its frozen fit. Bans, existing picks and each simulated
pick remove IDs for both teams. Every choice changes the distribution of
future picks through map and rank usage, ally pairings and matchups. The
last team to pick gets more probability on replies that reduce the opening
team's chance of winning. The tilt multiplies each choice weight by
$\exp(-5.84p)$ before normalization, where $p$ is the opening team's
predicted win probability for that complete lineup. When we pick second
or third this last player is our ally. The estimate averages over the
remaining choices, so a rare counter can still punish a recommendation.

At picks one through three we use 256 stratified paths per candidate
through the fifth lock. Common deterministic draws keep repeated requests
and roster comparisons stable. The final reply is integrated exactly on
every path. Picks four and five sum all legal completions exactly. The
public result is shared by the two endpoints. The caller's roster and
personal history affect only their own choices.

The fit covers 109 brawlers. A [new Ranked entrant](backend-architecture.md#ranked-debuts)
can be banned without invalidating the forecast. The simulator omits that
brawler from future replies. When eligible for advice, the entrant uses the
regular model estimate while covered candidates retain their forecasts and
sixth-pick blend. Once either team locks an entrant outside the fit, the
whole board uses the regular scorer.

Every full lineup uses brawler strengths by map and rank, teammate
pairs and directed matchups. The forecast replaces the masked network
term in the usual blend. Role fit stays neutral. With allies known the
model gets 50%, map results 31.25%, teammate results 6.25% and the fixed
neutral role term 12.5%. Before an ally is known, the remaining weights
are renormalized. The [first pick](#opening-map-evidence) has separate weights.
The score is a ranking measure. The displayed confidence
measures map sample coverage.

### Evidence and limits

The [offline exporter](../backend/bsdraft/engine/late_pack.py) pins its
inputs by SHA-256. The outcome fit used 750,932 archived sets. Rank effects
used 75,090 later solo lobbies and are [served at half size](#rank-offsets-are-halved). Ranked battle logs omit pick order. In
the first 5,000 fresh lobbies with reconstructed order, the average AUC
for played picks four and five was 0.5953 for the previous scorer,
0.6060 for the individual model without rank offsets and 0.6018 with
rank offsets. The rank-adjusted improvement over the previous scorer
had bounds of −0.0069 to +0.0200. The point estimate was lower than
the previous scorer in Masters. The trial continues under its original
rules. Shipping the rank-aware forecast was a product decision before
the trial reached a verdict. Its results do not cover picks one to three
or measure the wins caused by switching.

A local integration check ran both list endpoints for each of six seats
on all 24 covered maps, rotating the three ranks. The public rankings
agreed and all sixth picks matched the previous scorer. In 12 sampled
early boards, a separate 2,048-draw replay kept all 12 leaders. Mean
absolute difference in candidate forecasts was 0.27 percentage points,
with a maximum of 1.32 points. This compares numerical approximations
only. See [activation and rollback](deployment-topology.md#predictive-counters).

### Early pressure

December 29, 2026. [The correction](../backend/bsdraft/engine/early_pressure.py)
adjusts the log odds of a supported solo forecast at picks one through five.
It leaves the reply distribution, bans, mask fallback, new entrants outside
the fit and sixth pick alone. Both pick endpoints use the same
adjusted probability. The existing blend and the Masters shortlist still apply.

The three inputs share a mobility factor. It increases linearly from zero at
2.5 tiles per second to one at 2.85, with full credit for movement during a
regular attack. Multiply this by the fraction of visible opponents who build
up over time, their average range credit (zero at seven tiles, one at nine,
linear in between), and an opening objective indicator for Bounty, Gem Grab,
Brawl Ball or Hot Zone. Both opponent features are zero before the first
opposing pick. These are static December 8 kit estimates, with no inference
about loadouts, lane assignments or movement during a game.

The residual fit held the forecast fixed on 156,448 solo lobbies from
December 12–22. It treated each of six players as fifth picker once per
lobby with a hidden reply. The coefficients in the order above were
−0.02808, +0.03821 and +0.02151. Subtract the training mean of this
linear combination for the bracket and turn before multiplying by the
rank weight. The correction is pinned to the underlying forecast digest.
Recheck the fit and kit coverage when replacing that bundle.

On December 23–28 we averaged all 18 assignments of acting side, fifth pick
and hidden reply per lobby. Lower errors are better. Changes are in millionths
relative to the original forecast. Intervals are pointwise paired 95% estimates
by lobby. Selection among 17 weights on these data makes the gains optimistic.

| Bracket | Weight | Lobbies | Log loss change [95% interval] | Brier change |
| --- | ---: | ---: | ---: | ---: |
| Mythic | 1.5× | 44,032 | −47.51 [−80.21, −14.80] | −21.29 |
| Legendary | 0.75× | 38,692 | −14.71 [−31.58, +2.15] | −6.90 |
| Masters | 0.5× | 1,883 | −2.58 [−51.92, +46.75] | −0.89 |

The logs omit actual pick order. Over picks one through five with one
outcome-independent order per lobby, log loss changed by −95.03, −32.55 and
+20.21 millionths respectively. Averaging every order in Masters gave −11.91
[−55.27, +31.45]. Masters forecasts were effectively tied. The visible twelve
covered 23 of 46 filmed choices, up from 21. Agreement with a player does
not measure the win rate of an unplayed alternative.

### Knockout ranking

December 29, 2026. On a supported solo Masters Knockout turn, add a
[tactical adjustment](../backend/bsdraft/engine/knockout.py) to the
recommendation score after blending and before account adjustments.
The win probability, underlying model inputs, ban scores and projected
replies stay fixed. Both pick endpoints share this ordering.

| Turn | Pressure against setup | Fast, wide attacks | Ranged control | Wall breaking | Spawn control |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2–3 | 0.24 | 0.12 | 0.08 | 0 | 0 |
| 4 | 0.12 | 0.08 | 0 | 0 | 0 |
| 5–6 | 0.12 | 0.08 | 0 | 0.23 | 0.07 |

Each term multiplies a candidate capability minus its historical map
mean by a visible opportunity and the shared coefficient above. Pressure
responds to ramping opponents and wide attacks to mobile ranged threats.
Ranged control protects exposed teammates without doubling up. Wall
breaking depends on breakable terrain, who benefits from cover and
whether an ally can already open it. Spawn control values delayed area
attacks on maps with narrow exits and discounts redundant area coverage.
At five there is one reply left. Estimate its cover use from Masters
pick counts after removing bans and locks. An immobile teammate can
also make denying spawn pressure valuable. At six use the known enemies.

The sum scales the ranking bonus through the change in a logistic curve
at the current probability, times the model share of the active blend.
It never replaces the model probability. The [frozen inputs](../data/reference/knockout.json)
cover 109 base kits from December 8, four layouts and aggregate usage.
The first three kit means use the earlier all-rank training sample. The last
two means and reply frequencies use 2,055 earlier Masters Knockout drafts.
Kit columns follow the named fields in the scorer. Wall and spawn fields
are graded capabilities, including half credit for conditional access.
They are estimates without observed loadouts or play paths. No simulator
or draft mechanics files are loaded at runtime. Review the input snapshot
and repeat the ranking checks before changing the pinned forecast or maps.

With the same 36-name shortlist, top-12 agreement rose from 41 to 47 on
77 filmed decisions, including 9 to 15 on 21 Knockout picks. The examples
helped select the policy. On 159 previously unseen Masters Knockout
lobbies (369 decisive rounds), coverage on turns 2–6 rose from 46.81% to
47.72%, a gain of 0.91 percentage points (paired 95% interval 0.44 to 1.38).
The logs omit order, so each lobby averages 72 possible orders. The 688,215
candidate forecasts, log loss and Brier scores were unchanged. The first
recommendation changed on 10.61% of turns 2–6. On changed decisions its
original win forecast averaged 0.82 points lower, giving equal weight to
affected lobbies. Increased agreement cannot establish a win-rate gain.

### Rank offsets are halved

December 22, 2026. The per-rank strength offsets were fit with a prior
standard deviation of 0.15 log-odds that was never tuned. A Legendary
Hideout board that opened with Shelly prompted a check: her Legendary
offset was the second-largest in the pack, from about 400 picks. On
28,715 lobbies after the fit the offsets' calibration slope was 0.53.
They point the right way and are twice too large, for common and rare
brawlers alike. A pre-registered test on 96,535 later lobbies (Dec 15–21)
multiplied every offset by 0.5:

| Metric | Production | Halved | Difference, 95% interval |
| --- | ---: | ---: | ---: |
| Full-lineup log loss | 0.665401 | 0.664632 | −0.00077 [−0.00100, −0.00054] |
| Opener pair order | 54.533% | 54.531% | −0.003 pts [−0.036, +0.030] |

Log loss improved in each rank. Dropping the offsets entirely was no
better than keeping them, and shrinking by pick count only tied the
uniform halving. The exporter applies the factor (`RANK_EFFECT_SCALE`).
The change is a calibration fix. Shelly on that board moved from 9th to
10th of 109: her thin Legendary map record still earns credit after the
small-sample discount, which this test did not examine. See
[the study](../research_notes/Bracket%20effect%20shrinkage/RESULTS.md).

## Opening map evidence

December 13, 2026. Only the first pick with an active solo forecast
uses the following adjustment. Let $n$ be a brawler's recency-weighted
rounds on this map in the current bracket, $r$ its usual smoothed rate
and $p$ the team forecast over legal drafts. Battle logs include all
pick positions together. We discount positive evidence from small
samples. Doing this symmetrically would also raise scores for weak records.

$$
r_1 = r - \max(0,r-0.5)\frac{400}{n+400},
\qquad
s_1 = \frac{0.40r_1 + 0.25p + 0.10 \cdot 0.5}{0.75}.
$$

At 400 weighted games the opening score credits half the advantage.
The numbers are a ranking policy. They are not an estimate of how often
a brawler was picked first. The API keeps the original map win rate,
sets `breakdown.map` to the credited value and exposes `opening_map_games`
for the card. Account adjustments follow the blend. The same forecast
eligibility checks govern both lists. Picks two through six, ban values,
unsupported boards keep their prior behavior.

**Dry Season.** With Najia, Edgar, Mr. P and Mandy banned, Ash's
Legendary map rate was 57.55% on 197 weighted games versus Brock's
52.60% on 39,835. The forecast put them at 52.31% and 52.48%.
The original ranking gave the personalized account Ash 53.17 and Brock
52.63. In the same replay Brock led at 52.64 and Ash ranked fifth at
51.52. Unrestricted recommendations depend on a different pool.
The observations cannot distinguish pick-order bias from sampling noise.

**Evaluation.** Score all six played choices as possible openers. Compare
each winner with each loser in the same lobby and count ties as half.
The archived sets use a November map table and outcome fit through Dec 3,
with later rank and choice adjustments removed. They lack bans and exclude
77,018 sets with Thunder Frogs, who lacked November results. The second
study used the production forecast with recorded bans and the frozen
December 12–13 sample. The first 7,500 lobbies informed development.
An exploratory no-ban comparison also used the full sample.

| Comparison | Original | New | Difference in percentage points, 95% interval |
| --- | ---: | ---: | ---: |
| 755,875 earlier sets, no bans | 55.187% | 55.286% | +0.100 [+0.076, +0.126] |
| 15,137 later lobbies, recorded bans | 54.597% | 54.684% | +0.087 [−0.025, +0.200] |
| 5,444 Legendary lobbies in the later sample | 54.625% | 54.845% | +0.220 [+0.037, +0.404] |

Intervals use a paired bootstrap over 24 maps in the archive and paired
lobby means in the later sample. Repeated players can narrow them.
The later overall result remains inconclusive. These checks measure
ordering. Neither source establishes actual first-pick win lift.

The weight change drove the gain. With the new weights alone, leaders
with fewer than 400 weighted games increased from 45 to 62 on a systematic
sample of 757 later boards. Discounting positive map results brought
that count down to 23 and changed 110 leaders versus the original.
The larger swap also produced 23 such leaders but changed 175 leaders.
The discount alone slightly worsened ordering. In the earlier archive
the chosen combination slightly increased squared error on small samples
(0.246725 to 0.246775). The later winner-minus-loser percentile gap
changed by −0.014 points [−0.257, +0.229] on the 757 boards.

[Method, alternatives and reproduction](../research_notes/Opening%20map%20evidence/plan.md)

### Forecast-led weights fail a fresh holdout (2026-12-21)

Prompted by Doug leading a Legendary opener on Flaring Phoenix with the lowest reply forecast of
the top six. A pre-registered test asked whether the forecast should outweigh the map rate on the
first pick: map .25 / forecast .40 against production's .40 / .25. It was scored once on 96,535 solo Mythic+
lobbies from Dec 15–21, which no earlier opener study had read, with the same frozen inputs and metric as above.

| Opener score | Pair order | Δ vs production, pts [95%] |
| --- | ---: | ---: |
| Production (.40 map / .25 forecast) | 54.533% | — |
| Forecast-led (.25 / .40) | 54.451% | −0.082 [−0.126, −0.039] |
| Forecast only | 54.156% | −0.378 [−0.451, −0.302] |
| Map only | 54.480% | −0.053 [−0.114, +0.008] |
| Production + stats `exposure` .10 | 54.519% | −0.014 [−0.040, +0.011] |

The gate fails, so the weights stay. Doug's lead came from a +0.9-point personal-history nudge
on a near-tie, and the forecast-led arm would have kept it. The metric has no lock order, so it
favours map rates that already carry late-pick selection. It cannot reward counter-safety
specifically. [Design](../research_notes/First-pick%20forecast%20weight/DESIGN.md) ·
[Results](../research_notes/First-pick%20forecast%20weight/RESULTS.md)

### A stronger discount was tested and not shipped

December 22, 2026. After [the rank offsets were halved](#rank-offsets-are-halved),
the Shelly board still rested on a 57.0% map rate from 144 weighted games.
A pre-registered test raised the half-credit point from 400 to 1,600
weighted games on 96,535 later lobbies (Dec 15–21). Pair order changed by
−0.007 points [−0.024, +0.010], so 400 stays. Weaker and no discount were
no better. Played picks with a 55–58% record on under 400 games won 55.9%
± 1.7 afterwards, against the 52.3% the discount credits: thin records
mostly hold up for the players who choose them. Those picks are
self-selected and the log has no pick order, so this does not show such a
brawler is a sound opener. See
[the study](../research_notes/First-pick%20map%20discount/RESULTS.md).

## Sixth-pick experiment

December 13, 2026. The network uses the map for team strength and shares
its opponent pairings across maps. At pick six all opponents are known.
The sixth-pick scorer averages the network's win probability with the
complete lineup probability from the existing forecast model. The latter
adds a map-specific adjustment to each shared matchup and uses rank when
estimating brawler strength. No future pick is sampled. The role prior,
map score, synergy and account adjustments stay unchanged. The separate
head-to-head display retains zero weight.

On 22,637 later solo lobbies from December 12–13, we hid one player per
lobby, scored 2,230,599 legal choices and evaluated the actual choice.
The hash assignment is independent of results. Actual lock order and the
outcomes of unchosen alternatives are unknown. The sample is shared with
a separate study of earlier turns. This analysis uses only the final seat.

| Model component | Pick score AUC | Winning minus losing pick percentile | Team log loss | First choice changed |
| --- | ---: | ---: | ---: | ---: |
| Network | 0.62020 | 4.850 | 0.66995 | — |
| Map and rank model | 0.63367 | 5.394 | 0.66350 | 61.2% |
| Equal average | 0.63307 | 5.305 | 0.66363 | 37.3% |

The equal average gained 0.01287 AUC (paired 95% interval +0.01048 to
+0.01526) and 0.455 percentile points (+0.253 to +0.657) over the
network. The two alternatives were close. The average trailed full
replacement by 0.00061 AUC (−0.00291 to +0.00169). We chose the average
because it changes fewer recommendations. These are
nominal paired intervals using DeLong placements for AUC and standard
errors of paired means for the other metrics. Shared players across
lobbies can narrow the intervals artificially. No measured win lift.

**Bridge Too Far.** Under the screenshot's roster and history, Otis and
Brock faced Byron, Piper and Chuck. The old scorer ranked Draco 55.98 and
Kaze 55.53. The average put Kaze first at 54.49, Bibi second at 53.45 and
Draco third at 52.93. Full replacement put Bibi first. These are pick
scores. Among 973 later lobbies on this map, the equal average gained
0.00489 AUC (−0.00341 to +0.01320). Repeating the ranking analysis with
each of the six players hidden in turn gave a change of −0.043 percentile
points (−0.395 to +0.310). The map alone shows no clear gain. A future
test with recorded last picks would address the simulated-order limitation.

[Method and reproduction](../research_notes/Sixth%20pick/plan.md) ·
[Full results](../research_notes/Sixth%20pick/results.json) ·
[All six substitutions](../research_notes/Sixth%20pick/sensitivity.json)

## Blind-pick map weight (2026-12-22)

Blind boards (Diamond and below) now blend map .39 / model .26 instead of
.25 / .40. Role, synergy and counter are unchanged, and so are drafted boards.

**Setup.** Current era, rolling forward folds of three days. Stats are built
on everything before a fold and scored on the fold. The model is the archive
net trained through 11-26, so every scored game is after its cutoff. Weights
were chosen per rank band on the first three folds (Dec 7-16, 463k games) from
a fixed grid with the model at .40, then scored on the last two (Dec 16-22,
293k games). The registered scheme was a weight per band. Arms: A is the
shipped .25, B is one refit global weight (.40), C is the per-band weight.

**Result.** Only the blind bands moved. Mythic, Legendary and Masters fit to
.15-.25 and showed no gain, so they keep the default. The shipped rule is the
narrower one: map .60 against model .40 (the same .65 budget) on blind boards.
Held-out AUC change against A, with the model scored two ways because a blind
board never sees the enemy:

| Band | n | Full 3v3 model | Each brawler alone |
| --- | --- | --- | --- |
| Gold and below | 34,828 | +0.0129 [+0.0118, +0.0139] | +0.0071 [+0.0057, +0.0083] |
| Diamond | 83,449 | +0.0032 [+0.0026, +0.0038] | +0.0025 [+0.0018, +0.0033] |

It also beats the global refit B in both bands and both scorings (Diamond
+0.0013 and +0.0007, Gold and below +0.0062 and +0.0023; all intervals
exclude zero). Narrowing to the blind bands was decided after seeing the
per-band fit, so the first fresh week of games is the clean re-test.

**Why.** The net takes no rank input. In the blind brackets the bracket's own
map table is the main rank-specific signal, and it earns more weight there.

**Bracket prior strength, no gain.** The same folds tested the prior that
shrinks a bracket's (brawler, map) rate toward the all-rank rate
(`stats.PRIOR`, 20 games). Alone, the map term is better at 300-600 games
(AUC +0.005 [+0.0046, +0.0056]). In the blend it is worse: 300 against 20 is
-0.0003 [-0.0005, -0.0002] overall and -0.0015 at Diamond and below, and
re-tuning the map weight for each prior does not recover it. The prior stays
at 20. A thin bracket cell is noisy, but smoothing it harder removes the rank
signal the net lacks.

## Reproduce

```bash
PYTHONPATH=backend .venv/bin/python backend/scripts/ablate_components.py   # -> docs/ablation.json
PYTHONPATH=backend .venv/bin/python backend/scripts/ablate_context.py      # -> docs/ablation_context.json
PYTHONPATH=backend .venv/bin/python backend/scripts/sweep_blend.py         # full-blend candidates
```

## Ranking confidence

On supported Mythic and Legendary solo turns 1–6, estimate how often each brawler is
picked when open on this map in the last seven days. Add 50 open drafts
at the historical map and rank rate from the ban snapshot. For the resulting
fraction $u$, the discount is $d=w\frac{0.05}{0.05+u}$, with $w=0.75$ in Mythic
and $w=1$ in Legendary. A missing snapshot,
unsupported draft or unknown candidate receives no adjustment.

Apply the discount only to the positive part of the fitted standalone
strength and the effective map rate above 50% after opening shrinkage.
For prediction $p$ and positive strength $s$, deduct the model share
of $p-\sigma(\operatorname{logit}(p)-d s)$ from the ranking score.
Halve $s$ on turn six to reflect the direct model's half share. Deduct
the map share of the discounted map excess separately. Keep the forecast,
map evidence, teammate effects and matchup inputs unchanged. Apply roster
adjustments afterward.

In 600 fresh Legendary drafts (1,235 rounds, all 24 maps) between 03:29 and 03:48 UTC
on December 30, top-12 coverage went from 34.51% to 45.79%. The coverage
gap between winning and losing picks rose from 7.12 to 8.84 percentage
points (paired 95% interval for the change +0.56 to +2.94). These games
preceded the rollout. We averaged six balanced reconstructed pick orders
per draft because logs omit the actual order. Each draft had equal weight,
using round win share within each draft. This measures historical pick
coverage and its association with winning. It cannot establish a causal
increase in win rate.

On December 30 from 04:07 to 04:48 UTC, the same comparison on 3,500 fresh
Mythic drafts (7,906 rounds across all 24 maps) gave 29.45% coverage without
the adjustment, 34.34% at 0.5× and 36.75% at 0.75×. Winner advantage was
7.29, 7.48 and 7.77 percentage points respectively. For 0.75× versus zero,
the paired 95% interval for the change in winner advantage was +0.11 to
+0.85 points. This sample comes from mid-season. It does not establish how
well the same rule works immediately after a reset.
