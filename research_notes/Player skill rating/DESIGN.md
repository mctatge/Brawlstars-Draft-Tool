# Player skill rating vs Ranked tier — design (written before scoring)

**Question.** Ranked tier is a weak skill measure: it partly reflects grind and resets each season. Can a rating built from match results tell strong players from weak ones better than tier does?

**Data.** Every labeled 3v3 match in `data/raw/matches.jsonl` (June → 2026-12-06), sorted by game time. Ratings update on all of them. Evaluation uses only Ranked matches whose six tiers are all in 1–22.

## Rating

The rating is an online two-team Bradley–Terry model (Weng & Lin 2011, the "BT full pairing" used by OpenSkill). Each player has a mean μ and a variance σ², starting at μ₀ = 25 and σ₀ = 25/3. For a match, team strength is the sum of its players' μ and σ². The update moves each player's μ by their share of the team's variance times the surprise, and shrinks their σ².

Uncertainty grows back before every match: σ² ← min(σ₀², σ² + τ_game² + τ_day² · idle days). The per-match drift τ_game = 25/300 is OpenSkill's default and keeps σ from collapsing. The inactivity term makes a returning player less certain. The rating is computed strictly in time order. A match's features are read **before** that match updates anyone, so no match sees its own result.

The draft is not adjusted for. Picking strong brawlers counts as part of a player's skill here.

## Windows

| Window | Dates (UTC) | Use |
|---|---|---|
| History | start → 2026-11-11 | ratings only |
| Validation | 2026-11-11 → 2026-11-25 | choose rating config; fit calibrations |
| Test | 2026-11-25 → end | scored once |

**Config grid**, chosen on validation log-loss of arm B: β ∈ {25/6, 25/3}, τ_day ∈ {0, 0.5}.

## Arms

Each arm is a logistic regression with an intercept, fit on validation and applied to test.

- **A — tier:** mean tier of team A minus that of team B.
- **B — rating:** the logit of the rating's own P(A wins).
- **C — both.**

## Metrics and gate

**Primary:** test log-loss. Also reported: AUC. A 1,000-resample bootstrap over test matches gives 95% intervals on ΔLL(B − A) and ΔLL(C − A).

- **Rating beats tier** if ΔLL(B − A) has its 95% upper bound below 0.
- **Rating adds information beyond tier** if ΔLL(C − A) has its 95% upper bound below 0.

The same numbers are reported on the subset where all six players have at least 5 prior rated games. That subset is secondary: it shows the ceiling once players are known.

## Exploratory (not gated)

1. **Season timing.** Resets are found from players' own tier drops: days on which an unusually large share of returning players (previous game within 3 days) fall 3 or more tiers. On all Ranked matches, compare the AUC of tier and rating by days since the last reset (0–6, 7–13, 14–27, 28+). The user's hypothesis is that tier is weakest early in a season.
2. **Teammate dependence.** Rerun the per-brawler teammate-strength fit with rating gaps in place of tier gaps, on current-era slots. Check whether Bibi stays among the least teammate-dependent and Melodie among the most.
