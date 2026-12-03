# Why Janet ranked 24th and Cordelius 48th

November 30, 2026. The first 5,000 matches with objective stats support calling Janet a gem carrier. They give little reason to raise the pick score of every carrier or anti-dive brawler. An offline two-point bonus moved Janet to 12th and Cordelius to 35th on Drage’s boards, yet it made little difference to how well the recommender distinguished winners’ picks from losers’ picks in new matches. Live rankings were unchanged.

## What put each pick below the top 12

I replayed the two requests captured at 12:21 p.m. EST with the released weights and the 9,947-match empirical tables. Both drafts used all five scoring terms, with 40% on the neural prediction, 25% on the map win rate, 20% on matchups against the visible enemies, 5% on synergy with teammates, and 10% on a class-based role estimate. The class estimate fades as the candidate’s own map sample grows. The tactical instructions about holding gems and saving a Super have no separate term in this score. Scores below are on the board’s 0–100 scale. [Saved requests and production checks](../research_notes/Drage%20draft%20review/november-second-collection-replays.json) · [All candidates, component contributions and sample sizes](../research_notes/Drage%20draft%20review/role_rank.json)

| Board | Drage’s pick | Visible cutoff | Relevant alternative | First overall |
| --- | --- | --- | --- | --- |
| Undermine, fifth pick, Pro request using all ranks | Janet, 24/96 · 57.16 | Willow, 12th · 58.92 | Gus, 11th · 59.19 | Chuck · 61.34 |
| Flaring Phoenix, sixth pick, Masters | Cordelius, 48/94 · 50.51 | Shelly, 12th · 55.95 | Fang, 22nd · 54.16 | Angelo · 60.84 |

**Janet.** Amber and Melodie were locked against Squeak and Gale. The neural model rated Janet at 65.8%, ahead of Gus at 64.0% and Max at 62.8%. The map term reversed their order. Janet’s smoothed Undermine win rate was 48.3% on 59.7 effective appearances. Gus’s was 61.9% on 48.1. That gave Gus 3.41 score points over Janet from the map alone. Janet gained 0.69 back on the neural term and 1.38 on enemy matchups. Removing just the map term moved Janet to 18th and Gus to 32nd. The cutoff itself is sensitive to a different assumption. Willow had zero Undermine appearances, and the class estimate gave her 1.50 of her 1.76-point lead over Janet. Effective appearances are recency-weighted. Mortis was still available at this decision. [Fifth-pick replay](https://www.youtube.com/watch?v=zfVedb9S98w&t=1091s) · [Score breakdown](../research_notes/Drage%20draft%20review/role_rank.json)

**Cordelius.** Amber and Squeak were facing Najia, Piper and Edgar. Fang’s 3.64-point lead came mostly from the neural prediction (+2.12) and the average matchup against those three enemies (+1.90). Synergy added 0.43 and the map term favored Cordelius by 0.80. Both are classified as Assassins and received the same role score. Neither had a Masters appearance on this map or a Masters matchup against any of the three opponents in the snapshot. The pooled, smoothed Edgar matchup was 43.9% for Cordelius and 51.3% for Fang. Giving Edgar the entire empirical matchup term still left Cordelius 48th. Shelly, another reviewed anti-dive option, already ranked 12th. The frozen net estimated 63.7% for her completed team and 50.1% for Cordelius’s. [Drage holds Shadow Realm for Edgar](https://www.youtube.com/watch?v=YitwQlb1ieA&t=930s) · [Opponent cells and score ablations](../research_notes/Drage%20draft%20review/role_rank.json)

## What the new matches show

The neural checkpoint trained on 4,968 labeled matches from the November 11 balance era. The next 5,000 archived matches had distinct match keys and 4,979 decided outcomes. They were new to the checkpoint. Their battle times overlap the first collection, so I also checked the 1,575 decided games played after its last battle. Kit definitions came from the released game plan. No observed gems, deaths or outcomes were used to identify a role before evaluating it. The 95% intervals below resample groups of matches with the same map and six players so repeated rounds stay together. Skill, player selection and players who recur in other groups can still affect the estimates. [Training run](https://github.com/mctatge/Brawlstars-Draft-Tool/actions/runs/46462719005) · [Carrier analysis](../research_notes/Drage%20draft%20review/gem_carrier_holdout.json) · [Anti-dive analysis](../research_notes/Drage%20draft%20review/anti_dive_holdout.json)

**Holding gems.** Across 815 Gem Grab matches, 225 teams fielded exactly one of Janet, Gus, Gene, Pam or Gray. That brawler averaged **3.34 gems held**, compared with **2.02 per teammate**. The paired difference was +1.32 gems (95% interval +0.60 to +2.08). Janet herself held 1.27 more gems than her teammates on average across 113 appearances (+0.20 to +2.27). Almost all the named-pick evidence came from Janet and Gus. When a team fielded none of the five, the game plan’s generic carrier assignment averaged 0.15 fewer gems than teammates across 1,400 teams (−0.43 to +0.14). A named kit has stronger empirical support for this job than a generic lane assignment. [Objective comparisons and subgroup counts](../research_notes/Drage%20draft%20review/gem_carrier_holdout.json)

**Winning with a gem carrier.** In the 216 matches where exactly one side had a reviewed carrier, that side won 111 times (51.4%). The frozen neural model expected 50.5% from those completed teams. The difference was **+0.9 percentage points** (−6.4 to +8.3). For Janet on Undermine specifically, there were 15 wins in 32 appearances across just 13 lobbies, against 43.5% predicted. The interval for her excess win rate ran from −16.0 to +22.6 points. None of the 232 Undermine matches reproduced the four revealed picks in Drage’s draft. [Win outcomes and exact-board checks](../research_notes/Drage%20draft%20review/gem_carrier_holdout.json)

**Stopping a dive.** I compared teams with an exposed backline ally facing a known diver. For each team I subtracted the frozen model’s complete-draft win probability from the observed result, then compared teams with a reviewed defender to those without one. In Knockout, 50 teams had a credited defender and 376 did not. The difference was **+2.0 percentage points** across 168 qualifying lobbies (−15.2 to +18.0). Pooling all modes gave −1.5 points across 993 lobbies (−8.6 to +5.8). The strictly later games and a separate sample allowing each player only one match also left the direction uncertain. There were **zero Cordelius–Edgar matchups in 898 Knockout matches**, including the 215 on Flaring Phoenix. Across all modes the pair appeared five times. The archive records deaths but has no event showing who Edgar jumped onto or whether a Super interrupted him. [Defender definitions, control groups and uncertainty](../research_notes/Drage%20draft%20review/anti_dive_holdout.json)

## Would a role bonus improve the pick list?

I tested one fixed adjustment offline. It added two score points to a reviewed gem carrier when the two shown allies lacked one. In Knockout it added two points to a reviewed defender when a visible diver threatened an ally and the game plan could name no defender yet. The bonus was applied to every qualifying legal candidate, including competitors for the same job. [Offline rule and evaluation code](../research_notes/Drage%20draft%20review/role_bonus_holdout.py)

For this test the empirical tables were rebuilt using **only the earlier 4,968 labeled matches**. I checked that they reproduced the first release’s recorded ranks and scores before evaluating the 5,000 new records. Because the battle log lacks draft order, I rotated each team member through the candidate slot. On Gem Grab I also rotated which enemy stayed hidden at pick five. On Knockout all three enemies were visible at pick six. I used recorded bans, the board’s eligible pool, and the rank-specific tables for turn-based drafts. For each played candidate, its percentile was the fraction of legal alternatives it outranked. I averaged the simulated turns within each team, then compared the winning team’s average percentile with the losing team’s in the same match. The comparison tests whether a bonus better separates played picks by outcome. The results of unplayed alternatives remain unknown. [Inputs, reproduced controls and results](../research_notes/Drage%20draft%20review/role_bonus_holdout.json)

| Mode and simulated seat | Matches | Winner-minus-loser margin before → after, percentile points | Change (95% interval) |
| --- | ---: | ---: | ---: |
| Gem Grab, fifth pick | 801 | 1.167 → 1.203 | +0.036 (−0.121 to +0.198) |
| Knockout, sixth pick | 882 | 1.574 → 1.584 | +0.010 (−0.075 to +0.098) |

The strictly later games gave similar uncertainty in both modes. A two-point bonus can put Janet on the visible list on this one board, but the broader test gives no dependable reason to ship it. I would keep the rankings as they stand, retain the kit-specific gameplay advice, and treat the benefit of saving an interrupt for a particular teammate as an open matchup question.

## Reproducing the analysis

Use the November production backend from commit `89f6e09` on `PYTHONPATH` and run these from the project root. The saved weights and 9,947-match stats live beside the scripts. The holdout scripts read fixed byte ranges of the local append-only archive. Outputs contain aggregate evidence.

```bash
evidence='research_notes/Drage draft review'
weights="$evidence/role_rank_winprob_4968.npz"
matches='data/raw/matches.jsonl'
python "$evidence/role_rank.py"
python "$evidence/gem_carrier_holdout.py" "$matches" "$weights" "$evidence/gem_carrier_holdout.json"
python "$evidence/anti_dive_holdout.py" "$matches" "$weights" "$evidence/anti_dive_holdout.json"
python "$evidence/role_bonus_holdout.py"
```
