# What Drage sees in a draft

Drage regularly chooses a brawler for a specific job before the other team has finished picking. On Hard Rock Mine he deliberately left Rico available so he could answer with Gigi. On Undermine he chose Janet because she could escape with the gems. Brawl Draft sometimes identifies the same candidate and sometimes misses the plan even when it likes the pick. Across **14 ranked drafts in five November 2026 uploads**, the deployed board included **five of Drage’s 14 locks in its first 12 recommendations**. The first improvement I would make is to retain the bans and per-player objective statistics now visible in Supercell’s battle logs. They give us a way to check ban patterns and who ends up holding the gems. Lane assignments and defensive intent still require footage. A held-out test supports evaluating map-specific matchups alongside today’s model before changing recommendations. [Hard Rock Mine](https://www.youtube.com/watch?v=YitwQlb1ieA&t=46s) · [Undermine](https://www.youtube.com/watch?v=zfVedb9S98w&t=1091s) · [All replay inputs and scores](../research_notes/Drage%20draft%20review/draft-replays.json)

## Where the recommendations agreed

On Parallel Plays, Drage saw Edgar as a threat to Juju and considered several ways to defend their home zone. **R-T, one of the options he named, ranked first. Shade, his actual choice, ranked seventh.** His team won the opening game, then struggled to split the two zones. Drage tried taking Shade right himself, and they lost the set. On New Horizons, the board ranked teammate Doug **fourth** alongside Piper and Melodie. Drage initially objected, then noticed that Mandy was the enemy’s only piercing threat. He kept Melodie close to Doug. The victory screen recorded 86,316 healing for Doug. The board rated Doug highly here. Its score does not reveal whether it recognized the healing interaction. [Parallel Plays draft](https://www.youtube.com/watch?v=xeUk5MXdr7s&t=98s) · [Lane change](https://www.youtube.com/watch?v=xeUk5MXdr7s&t=469s) · [Doug rationale](https://www.youtube.com/watch?v=ZF1_jtbiJyU&t=94s) · [Scorecard](https://www.youtube.com/watch?v=ZF1_jtbiJyU&t=295s)

| November upload | Rank of each brawler Drage locked, in video order |
| --- | --- |
| [6th](https://www.youtube.com/watch?v=YitwQlb1ieA&t=46s) | Gigi 53, Cordelius 22, **Ollie 8**, Buzz 61 |
| [19th](https://www.youtube.com/watch?v=ZF1_jtbiJyU&t=95s) | Melodie 84, Shade 13 |
| [23rd](https://www.youtube.com/watch?v=xeUk5MXdr7s&t=98s) | **Shade 7**, Gale 21 |
| [25th](https://www.youtube.com/watch?v=zfVedb9S98w&t=65s) | **Gray 11**, **Darryl 12**, Janet 22 |
| [29th](https://www.youtube.com/watch?v=Vx7f0RyG08M&t=61s) | Kit 74, Sprout 20, **Rico 5** |

The replays used the public recommendation endpoint, only the picks visible at the time, the observed bans, and no personalization. We checked in-game draft and gameplay frames against timestamped automatic captions, then replayed Drage’s lock in each game plus six teammate decisions. This distinction matters when players swap. On Ring of Fire he locked Gale and played Mina. The replay used the rank on his card. Masters has its own statistics, while a Pro request falls back to all ranks. The published match data ends **October 19**, before all five uploads. The agreement rate describes this selected sample. It cannot tell us which unplayed pick would have won. [Replay packet](../research_notes/Drage%20draft%20review/draft-replays.json) · [Swap](https://www.youtube.com/watch?v=xeUk5MXdr7s&t=1080s) · [Data release](https://api.github.com/repos/mctatge/Brawlstars-Draft-Tool/releases/tags/data-latest)

On Dry Season, Drage named Max as a normal choice but passed because of his connection in Japan. The board put Max 11th and his eventual Sprout 20th. He played the left wall to target Belle and lost the set. A general-purpose model can give a sensible answer that an individual player has a good reason to decline. [Pick discussion](https://www.youtube.com/watch?v=Vx7f0RyG08M&t=497s) · [Wall positioning](https://www.youtube.com/watch?v=Vx7f0RyG08M&t=702s)

## The board cannot price an available reply

On Hard Rock Mine, Drage wanted teammate Gus at pick three. Taking Rico immediately would let the opponent take Gigi. Leaving Rico available gave his team a chance to answer with Gigi at pick six. The opponents took Rico and Spike, Drage locked Gigi, and the footage shows him eliminating Rico in the opening exchange. At pick three, Brawl Draft preferred **Rico 12th to Gus 25th**. Replacing the Chester ban with a Gigi ban kept the ban count at six and changed **none of the 99 common candidates’ scores** at the API’s reported precision. Removing the brawler on which his plan depended had no effect on the relative value of Gus and Rico. [Draft discussion](https://www.youtube.com/watch?v=YitwQlb1ieA&t=46s) · [Opening exchange](https://www.youtube.com/watch?v=YitwQlb1ieA&t=147s) · [Controlled replay](../research_notes/Drage%20draft%20review/reply-checks.json)

An inexpensive first experiment is to let the user inspect a named opponent reply and see which of their candidates move. Keep it explicitly conditional. On Open Business, Drage anticipated a punishing Barley and explained why Mortis would be hard to take against the already-selected Melodie. The enemy actually chose Spike and Byron. Ordered draft records would let us measure how often opponents take the replies we model. [Open Business discussion](https://www.youtube.com/watch?v=ZF1_jtbiJyU&t=1153s) · [Earlier search evaluation](../docs/MODEL_CARD.md)

## The battle log can help test the game plan

**Preserve bans, combat statistics and objective statistics when collection next resumes.** A November 30 read-only check of three accounts found 27 distinct ranked matches across six modes. Every one of the 162 player slots carried a named ban and combat stats. The objective field recorded gems held, goals, bounty stars, Hot Zone time or safe damage according to mode. Knockout had no objective field. The parser currently drops these fields. They can tell us what players actually banned and help test whether the proposed gem carrier typically holds gems. The sampled records contained no explicit pick order, lane or round breakdown. [Field audit](../research_notes/Drage%20draft%20review/battle-schema-aggregate.json) · [Current parser](../backend/bsdraft/collect/match.py)

A separate eligibility issue matters before using newer data. Ranked now requires Power 11 everywhere. The board still permits Power 9 through Diamond, and the free-brawler detector treats the absence of Power 9–10 appearances as evidence that a brawler is free. Once every pick must be Power 11, that observation can no longer distinguish a free brawler from an owned one. [Supercell’s November rules](https://supercell.com/brawlstars/en/blog/game-updates/release-notes-november-2026/) · [Implementation and field notes](../research_notes/Drage%20draft%20review/november-data.md)

**Make the post-draft plan sensitive to the threat that changes a player’s job.** On completed Undermine, the app assigned Amber the mine and Janet carrier cover. Drage took Janet to carry, and she held six gems near her back line with one second left. On Flaring Phoenix, the plan gave Cordelius a cross-fire angle and Squeak responsibility for protecting teammates. Drage explicitly saved Cordelius’s Super for Edgar, passing up another target. The assignment misses who can stop Edgar when he jumps onto either teammate. Test whether the plan can name the threat, assign someone to stop it, and offer a different opening when another teammate carries. [Janet’s countdown](https://www.youtube.com/watch?v=zfVedb9S98w&t=1239s) · [Cordelius holds his Super](https://www.youtube.com/watch?v=YitwQlb1ieA&t=930s) · [Actual game-plan output](../research_notes/Drage%20draft%20review/reply-checks.json)

## Map-specific matchup rates merit a shadow test

On Undermine, the board preferred Gus (14th) to Janet (22nd) and Max (64th). It still preferred Gus when we explicitly tried Mortis, Edgar or Buzz in the final enemy slot. Yet in the archived Undermine matches against Mortis, Janet teams won 80/132 and Gus teams won 735/1,405. The explicit pooled counter statistic favors Gus across maps. At Masters on this map, Janet had only four appearances against Mortis, all losses. These figures justify shrinking estimates toward the pooled rate when a map has little data. They cannot identify which player faced Mortis in lane. [Candidate comparison](../research_notes/Drage%20draft%20review/reply-checks.json) · [Original choice](https://www.youtube.com/watch?v=zfVedb9S98w&t=1091s) · [Observed matchup counts](../research_notes/Drage%20draft%20review/janet-video.md#historical-undermine-matchups)

The lookup tables used September 16–October 2 games, model calibration used October 3–11, and evaluation used October 12–19. On **569,172 held-out matches**, adding a map adjustment to an empirical predictor improved log loss from 0.669528 to 0.668890. Seven of eight days improved. Adding the same frozen September 13 neural model to both the baseline and challenger narrowed the gain. Across 554,013 covered games, log loss moved from **0.662746 to 0.662591**. The change was −0.000155, with a 95% day-block interval from −0.000333 to +0.000083. At Legendary and above, the change was −0.000335 across 35,557 games, with an interval of −0.000855 to −0.000174. The Masters-and-above subset covered only four dates and 3,692 games. Both tests predicted complete-team outcomes, and neither reproduced the exact deployed blend. Run the challenger in shadow on newer matches and partial drafts before changing weights. The review was read-only against production. [Empirical holdout](../research_notes/Drage%20draft%20review/map_pair_holdout.json) · [Frozen-network holdout](../research_notes/Drage%20draft%20review/frozen_net_holdout.json)

<details>
<summary>Reproduce the historical comparisons</summary>

From the repository root, using the full backend virtual environment and the archived October 19 match file, run the following. The neural comparison uses the tracked September 13 checkpoint from commit <code>2fe8fcb</code>. The script checks its SHA-256 digest.

```sh
audit='research_notes/Drage draft review'
PYTHONPATH=backend .venv/bin/python "$audit/map_pair_holdout.py" data/raw/matches.jsonl /tmp/drage-empirical.json
git show 2fe8fcb:data/processed/winprob.npz > /tmp/drage-september-13.npz
PYTHONPATH=backend .venv/bin/python "$audit/frozen_net_holdout.py" data/raw/matches.jsonl /tmp/drage-september-13.npz /tmp/drage-frozen.json
```

</details>

## November 30 follow-up after the first November retrain

At **11:45 a.m. EST on November 30, 2026**, production served the first November 11–era neural checkpoint. The training run used 4,968 ranked matches. On three completed drafts, probabilities calculated independently from the published weights matched the live API to four decimals on Undermine (0.6057), Flaring Phoenix (0.5008) and Parallel Plays (0.3692). All three differed from the October outputs. [Training run](https://github.com/mctatge/Brawlstars-Draft-Tool/actions/runs/46462719005) · [API health](https://bsdraft-api.onrender.com/api/health) · [Timestamped verification and replay inputs](../research_notes/Drage%20draft%20review/november-first-model-replays.json)

| Identical pre-pick board | October release | First November release |
| --- | --- | --- |
| Undermine, pick 5. Pro request fell back to all ranks. | Gus 14th, **Janet 22nd**, Max 64th | Gus 1st, **Janet 22nd**, Max 31st |
| Flaring Phoenix, pick 6. Both replays used the Masters table. | Fang 19th, **Cordelius 22nd** | Fang 26th, **Cordelius 44th** |

Drage’s gem carrier and his defensive answer to Edgar both remained outside the visible top 12. The November Masters table contained 693 matches across all maps. These two positions show which disagreements survived a small, fresh model snapshot. The outcomes of the alternative picks remain unknown. [Undermine decision](https://www.youtube.com/watch?v=zfVedb9S98w&t=1091s) · [Flaring Phoenix decision](https://www.youtube.com/watch?v=YitwQlb1ieA&t=492s)

**November 30, 12:21 PM EST.** After the stats refresh to 9,947 matches, Undermine ranked Gus #11, Janet #24 and Max #17 using the all-ranks fallback. Flaring Phoenix ranked Cordelius #48 and Fang #22 using 1,608 Masters matches across all maps. The same November neural weights served both checks. [Second replay snapshot](../research_notes/Drage%20draft%20review/november-second-collection-replays.json)

The [Janet and Cordelius ranking audit](Janet%20and%20Cordelius%20ranking%20audit.md) reproduces both rankings signal by signal and tests the role hypotheses on the next 5,000 matches.

The [full balance-window review](Drage%20games%20since%20the%20November%20balance%20changes.md) covers 72 filmed ranked drafts from the 20 uploads published November 11–30. It includes the additional Janet and Cordelius decisions, Gale’s sixth pick on Triple Dribble, and match-level checks on the first 5,000 enriched records.
