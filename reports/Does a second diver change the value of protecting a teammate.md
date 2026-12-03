# Does a second diver change the value of protecting a teammate?

November 30, 2026. Drage had Willow and Lumi against Rico and Mortis on Triple Dribble. Once the opponent added Melodie, he chose Gale over Bull and El Primo to keep both divers off Willow. His team won. We tested three questions. Does the model give Gale extra credit specifically for protecting Willow? Do other defenders move up when a second diver appears? Do the new match outcomes support increasing their scores? [Draft decision](https://www.youtube.com/watch?v=HgNDy8lJhbM&t=1189s) · [End of the set](https://www.youtube.com/watch?v=HgNDy8lJhbM&t=1617s)

**Decision.** Keep the current rankings. The model gives Gale credit for facing Melodie but cannot learn an extra matchup benefit specific to saving Willow from a second diver. A tested two-point bonus moved eligible defenders up a median of ten places and produced no measurable improvement in how the rankings separated winners’ picks from losers’ picks.

## What the model can learn from Gale’s board

| Candidate | Rico and Mortis visible, 95 eligible picks | Melodie also visible, 94 eligible picks | Change in pick score, points |
| --- | ---: | ---: | ---: |
| Gale | 95th | 94th | +0.48 |
| Bull | 12th | 15th | −1.30 |
| El Primo | 10th | 12th | −1.36 |

The live API reproduced both Gale ranks and scores. Gale gained 1.78 score points relative to Bull. Every eligible alternative still outranked him. To isolate Willow’s contribution, we repeated the comparison with Buster in Willow’s seat and Lumi in the other seat. We also replaced Mortis with Griff so that revealing Melodie introduced the first diver. This gives four boards with the same map, bans and final reveal. [Four controlled replays](../research_notes/Drage%20draft%20review/second_diver_controls.json)

On all four boards, revealing Melodie added **0.13289 log-odds** to the neural model’s preference for Gale over Bull. For Gale over El Primo it added **0.19650** each time. The reason is visible in the model. It learns how allied brawlers work together, how the enemy team works together, and the individual matchups across the two teams. When we compare Gale with Bull and reveal the same enemy, the extra matchup credit for that reveal cannot depend on which teammate needs protecting or who else can dive. Turning the result into a probability and blending in the other scoring signals still allows the final score and ranking to move. On the real board, the neural prediction for the Gale lineup rose from 22.7% to 24.2%. [Serving implementation](https://github.com/mctatge/Brawlstars-Draft-Tool/blob/89f6e09/backend/bsdraft/models/serve.py) · [Pinned serving code and artifact hashes](../research_notes/Drage%20draft%20review/role_rank.json) · [Numerical check](../research_notes/Drage%20draft%20review/second_diver_controls.py)

## How other defenders and maps responded

We took real enemy trios containing exactly two reviewed divers, hid one diver, then revealed either that diver or a legal non-diver with similar pick frequency on the same map. Allies, other enemies and bans stayed fixed. We ranked each available defender among the candidates eligible in **both** scenarios. A rise of five percentile points means the defender passed about five of every hundred alternatives. We tried both reveal orders because the archive contains final teams and bans but omits pick order. [Replay design, controls and board inputs](../research_notes/Drage%20draft%20review/second_diver_reveals.json)

Across **25 lobbies on 15 maps** with a vulnerable ally revealed, available defenders averaged **2.18 percentile points higher** against the second diver than against the comparison pick. The 95% interval from resampling those lobbies was +1.11 to +3.19. Boards without an exposed teammate showed a larger rise of +3.40. In the 12 lobbies permitting both types of ally board, the average response with an exposed ally was 1.09 points lower. These intervals describe variation in the model’s rankings across the sampled lobbies. [Per-map and per-defender results](../research_notes/Drage%20draft%20review/second_diver_reveals.json)

| Defender | Exposed lobbies where eligible | Mean rank-percentile change, diver versus comparison pick |
| --- | ---: | ---: |
| Shelly | 24 | +7.53 |
| Gale | 20 | +6.67 |
| Lou | 11 | +4.71 |
| Otis | 25 | +2.44 |
| Charlie | 24 | +1.53 |
| Maisie | 25 | −0.28 |
| Cordelius | 24 | −4.65 |

The direction varied by map as well. Across eligible defenders the change was +4.31 on Layer Cake (three lobbies), +0.36 on Dry Season (two), and −0.25 on Triple Dribble (one). Those sample sizes limit map-specific conclusions. On Drage’s exact board, revealing Melodie moved Shelly from 48th to 30th while Gale stayed last. A defender can move up the list even if its own score falls when the alternatives fall farther. [Filmed board and all matched comparisons](../research_notes/Drage%20draft%20review/second_diver_reveals.json)

We repeated the comparison using only ranged alternatives for the enemy’s last slot. The defender response averaged +2.21 percentile points with an exposed teammate and +3.51 without one. In the 12 lobbies where we could hold the specific defender, two enemy brawlers and both reveal options fixed while varying the visible allies, the response was **0.89 points smaller** with an exposed ally (95% lobby interval −1.55 to −0.20). This measures how the scorer reacts to different ally choices in these lineups. The winning choice remains unobserved for each hypothetical lineup. [Matched ally comparisons](../research_notes/Drage%20draft%20review/second_diver_reveals.json)

## Which match outcomes are available

The independent test set contains the first 5,000 matches collected after the November checkpoint’s training collection. We counted a teammate as exposed if they were a reviewed backline class, Rico or Colt and did not themselves belong to the seven named defenders. The eight reviewed divers are Mortis, Buzz, Edgar, Darryl, Fang, Lily, Melodie and Gigi. The seven defenders are Gale, Cordelius, Otis, Charlie, Maisie, Shelly and Lou. These are the draft assistant’s existing kit definitions. They describe who could cover a teammate. The recorded combat stats cannot tell us whether someone interrupted a dive. [Role definitions](https://github.com/mctatge/Brawlstars-Draft-Tool/blob/89f6e09/backend/bsdraft/engine/tactics.py) · [Archive slice and lineup counts](../research_notes/Drage%20draft%20review/second_diver_controls.json)

| Enemies with dive access | Exposed teams with a named defender | Exposed teams without a named defender |
| --- | ---: | ---: |
| Exactly one | 301 team appearances in 130 lobbies | 2,104 in 856 lobbies |
| Exactly two | 6 team appearances in 2 lobbies | 54 in 25 lobbies |

The two guarded lobbies were **Shelly with Gus** against Edgar and Melodie on Dry Season (two wins in three games), and **Lou with Brock and Sirius** against Darryl and Lily on Flaring Phoenix (one win in three). The six games yielded three wins against 2.26 expected by the frozen neural model. No map-and-teammate combination had observations in all four cells of the table. That prevents a direct comparison of whether a particular teammate on a particular map benefits more from a defender against the second diver. Totals are team appearances, and a lobby groups the same six players on the same map. [Lineup details and observed deaths](../research_notes/Drage%20draft%20review/second_diver_controls.json)

We also counted **Bull and El Primo**, two alternatives Drage considered. The two-diver guarded cell then contained 20 appearances in eight lobbies. Bull accounted for all six additional lobbies, spanning Dueling Beetles, Gem Fort, Hot Potato, Parallel Plays, Pinball Dreams and Sneaky Fields. Across the earlier training collection, we also found Shelly with Willow and Squeak on Triple Dribble against Darryl and Lily. Those teammates lost both games in one lobby. The earlier observation supplies a comparison for the footage and is excluded from the independent outcome test. [Expanded definition and earlier-batch coverage](../research_notes/Drage%20draft%20review/second_diver_controls.json)

Relative to the frozen network’s completed-team predictions, the guarded-minus-unguarded win-rate difference was −1.79 percentage points against one diver (95% lobby interval −9.45 to +5.22) and +10.68 points against two. The nominal incremental difference was +12.48 points. Two guarded lobbies supply the entire positive estimate, too few for a dependable interval. Among the 1,575 labeled games strictly later than the newest training battle, 21 exposed sides faced two divers without a reviewed defender and zero faced them with one. Across the full new collection Willow never faced two reviewed divers. [Outcome comparison and time cutoff](../research_notes/Drage%20draft%20review/second_diver_outcomes.json)

## Would a two-point bonus improve the ranking?

We tested a fixed bonus of two pick-score points for each legal reviewed defender when the board showed exactly two divers and at least one exposed teammate, and the allied picks still lacked a reviewed defender. The benchmark used the **earlier 4,968-match** empirical tables and neural checkpoint. The 5,000 new records were held out from both. The script reproduced the archived first-release rankings before applying the bonus. We simulated all assignments of the observed teams consistent with picks four, five and six and averaged them within each recorded match. The real drafting order is unknown. [Evaluation code](../research_notes/Drage%20draft%20review/second_diver_bonus.py) · [Results and exclusions](../research_notes/Drage%20draft%20review/second_diver_bonus.json)

Of 4,890 eligible matches, 58 from 25 lobbies had at least one simulated choice that triggered the rule. Across 155 distinct boards, the bonus moved eligible defenders up a median of **10 places** (middle half, 4–14) and changed the first recommendation on five boards. The independent scoring question was whether it gave the winning team’s actual picks more of a lift than the losing team’s picks. Among those 58 matches, the winning-minus-losing rank-percentile gap changed by **+0.019 points** (95% lobby interval **−0.138 to +0.171**). Restricting the comparison to simulated choices where the rule actually fired gave **+0.083** (−0.741 to +0.846). The outcome for a brawler nobody picked is unknown. [Paired ranking results](../research_notes/Drage%20draft%20review/second_diver_bonus.json)

Two checks qualified that result. In the strictly later subset, the affected matches yielded +0.143 points (−0.016 to +0.365, nine lobbies). Applying the same bonus against just one diver as a comparison gave −0.046 points (−0.100 to +0.010, 946 lobbies). Neither establishes an outcome advantage from promoting the whole defender list. The live snapshot uses 9,947 matches for its empirical rankings. On the filmed board, even the experimental bonus would move Gale only from 94th to 92nd. [Frozen rank test](../research_notes/Drage%20draft%20review/second_diver_bonus.json) · [Serving-snapshot board and bonus](../research_notes/Drage%20draft%20review/second_diver_controls.json)

## Reproducing the checks

The four analysis scripts sit together in the Drage research folder. From the project root, the following commands use the serving checkout and the existing Python environment. The inputs and estimates are local. No player tags are needed in the reports.

```sh
export PYTHONPATH="../Brawl Draft-game-plan/backend"
research_dir="research_notes/Drage draft review"
.venv/bin/python "$research_dir/second_diver_controls.py"
.venv/bin/python "$research_dir/second_diver_reveals.py"
.venv/bin/python "$research_dir/second_diver_outcomes.py"
.venv/bin/python "$research_dir/second_diver_bonus.py"
```
