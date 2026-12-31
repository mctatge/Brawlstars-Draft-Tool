# Changelog

Notable, user-visible changes to [brawldraft.com](https://brawldraft.com). The site deploys
continuously from `main`, so entries are **dated, not versioned** — newest first. Routine
retrains, doc edits, and internal refactors are left out unless they changed what users see.

## 2026-12-30

- **Loadouts always show what the pros equip.** The "of pros" share used to
  disappear when a gadget was picked for the map or the enemy team. It now stays
  on the item they use most, even when our pick differs.

- **Mythic recommendations now use recent draft activity.** When a brawler
  rarely gets picked while available on this map, strong map and individual
  ratings carry a little less weight in the list. Win probabilities stay the same.

- **The game plan is now about you.** Once your team is complete, tap the
  brawler you're playing. You get up to five short tips: where to start, what
  range to fight at, who to watch for, how to use your Super, and how to close
  out the mode. Your gadget, star power and gears sit next to them. The old
  team-wide tables are gone.

- **Gadget and star power picks got better.** Gadgets now depend on the map and
  the enemy team. Star powers follow what most tournament players equip. With
  your tag loaded, gears are ranked from the ones you own.

- **Legendary solo pick recommendations now account for recent play on the map.**
  A brawler that rarely gets picked when available receives less credit for
  strong map results and individual strength. Win predictions stay the same.

## 2026-12-29

- **Masters Knockout suggestions now account for tactical fit.** Picks
  two through six consider pressure and ranged threats. The last two
  picks also weigh opening up walls and controlling spawn exits. This
  changes pick scores and ordering while keeping win predictions intact.

- **Pick suggestions now account for early pressure.** On supported solo
  turns one through five, the board considers how quickly a brawler can
  contest the opening objective and pressure the opponents already shown.
  This adjustment is strongest in Mythic and smallest in Masters.

- **Masters pick suggestions now start from the 36 most common available
  brawlers on the map.** On supported solo turns, the board shows the 12
  highest-scoring choices in that group. You can still pick any legal brawler.

- **Ban advice now accounts for who actually gets through bans.** On supported
  solo maps from Mythic through Masters, the board estimates the other team's
  bans from earlier drafts at your rank. USE IF OPEN shows how often a brawler
  gets picked when neither team bans them.

## 2026-12-26

- **Rey and Ruby can be banned.** Each joins the pick grid automatically
  once the next stats update shows a Ranked pick. Recommendations wait
  for 20 games after weighting recent matches more heavily.

## 2026-12-22

- **Rank-specific brawler adjustments are half as strong.** In Mythic and
  above, the forecast behind your picks shifts each brawler up or down for
  your rank. Those shifts turned out to be about twice too large: a brawler
  with a good week at Legendary kept more of the bump than later games
  supported. They are now halved, which predicted the following week's
  results better in every rank. Scores move by about half a point on average,
  most on your last pick.

- **Blind-pick boards lean more on map results.** In Diamond and below, where
  everyone picks without seeing the enemy, a brawler's record on the map at
  your rank now counts for more than the model's read (it was the other way
  round). On the most recent week of games this ordered picks better in both
  blind rank bands. Mythic and above are unchanged.

## 2026-12-21

- **Balance patches no longer switch the model off.** After a patch, the board
  used to fall back to new-patch stats until the model was retrained. That took
  days, and the stats are thin in the meantime. Now it keeps the previous
  patch's model and shifts each buffed or nerfed brawler using the patch's
  damage, health and reload numbers. On the first days after the November
  patches, those predictions beat both the stats alone and the unadjusted
  model. The daily patch-notes check records the numbers automatically.

- **Your record breaks ties; it no longer overrides the meta.** A brawler's
  personal-history adjustment now tops out at 1 point (was 2), reached at 20
  weighted games (0.05 per game). Two records could previously swing a pair
  of picks by 4 points, enough to put a brawler you win a lot with ahead of a
  clearly stronger meta pick. The YOU badge shows the new, smaller adjustment.

## 2026-12-17

- **Missing gears now cost what the data says.** A Power 11 copy with no
  gears plays about 4 points worse than the same player's fully geared
  brawlers. The penalty was a 1.4-point guess; it is now 2.5 points (1.25
  per empty slot), measured on the daily ownership panel, and the
  "no gear" chip is labelled measured.

- **Ranked Season 52's free brawlers are on the board.** Pam, Edgar, Janet,
  Clancy, Sandy and Draco are this season's six maxed loans. They show as
  free and count as fully built whether or not you own them. Season 51's
  list expired December 15, so the board showed no free brawlers until this
  update. Supercell hadn't posted the list, so it was read from today's
  Ranked games: these six were the only brawlers players picked while their
  profiles showed them under Power 11 or not owned.

## 2026-12-15

- **Gadget and star power labels fixed across the roster.** A full audit of
  all 448 items corrected about 60 effect labels that the loadout advice
  ranks by. Damage reduction now reads as Sustain (Carl's Protective
  Pirouette, Jacky's Hardy Hard Hat, Darryl's Steel Hoops), self-pulls and
  teleports read as Mobility (Carl's Flying Hook, Janet's Backstage Pass,
  8-Bit's Cheat Cartridge), and enemy debuffs no longer read as your own
  buffs. Some recommended builds change as a result.

## 2026-12-13

- **First picks give less credit to high win rates from small samples.**
  In Mythic, Legendary and Masters solo queue, opening recommendations
  with a draft forecast now put more weight on well-supported map results.
  The MAP bar shows the adjusted value and the top card shows how many
  weighted games support it. Later picks are unchanged.

- **Final picks now account for map-specific matchups.** In Mythic, Legendary
  and Masters solo queue, the board averages two estimates for each completed
  lineup. One uses the existing network and the other accounts for rank and
  how each matchup changes across maps. The game plan uses the same estimate
  after you lock your pick. Refresh an older tab to get the update.
- **Short streaks have less influence on your picks.** Each weighted game on a
  brawler can move its score by up to 0.1 points, with a two-point limit.
  The YOU badge shows the adjustment. Short records also have less effect on
  missing-item deductions. Older tabs that send pick order now get predictive
  counters automatically on eligible solo turns.
- **Picks now account for likely counters.** In Mythic, Legendary and Masters
  solo queue, the board weighs who can still answer your pick and how those
  replies affect your team. It updates after each ban and lock. Picks one
  through three sample possible drafts. Picks four and five check every
  legal continuation.

## 2026-12-08

- **Cosmo’s Telescope Trap** now shows how it controls an area. It blocks enemy movement
  abilities and reveals invisible enemies inside it.

## 2026-12-06

- **Your first personalized pick no longer stalls for ~30 seconds.** Building your own win rates
  used to read the whole 4.4 GB match history to find your games. The server now keeps an index
  of which games each player is in, so it reads only yours and the wait on your pick is under a
  second. For about a minute after each server restart, while the index builds, it takes about 10
  seconds instead.
- **Missing Buffies now cost a measured amount.** Each missing gadget, star or hyper Buffy used to
  take a guessed 1.0 point off your copy's score. It now takes 0.9, measured from 15,000 players'
  results on a brawler before and after its Buffies came out, owners against non-owners. The
  measured effect is about 1.8 points per Buffy, and probably more, because some of today's owners
  bought theirs late. The score deducts the cautious end of that range for now. A daily check of
  which Buffies players own will tighten it over the next few weeks.
- **Gadget and star-power picks now follow what players actually chose.** Where most players who
  own only one of a brawler's two gadgets (or star powers) picked the same one, that is the pick,
  tagged with the share; elsewhere the effect-based guess remains. Against 52 pro loadouts this
  matches 33 of 51 gadgets (was 29) and 37 of 51 star powers (was 25). Bibi in Heist now shows
  Vitamin Booster and Home Run, the pro loadout.
- **Pick scores no longer add the counter number on top of the model.** The counter bar is the
  brawler's head-to-head record against the enemy picks, pooled across every mode. The model already
  accounts for matchups, so adding it again double-counted them and imported results from the wrong
  modes. On Bridge Too Far against Lola, that put Bibi first on a 63 counter even though she is
  19–23 against Lola on that map. A test on later games found rankings slightly better without it.
  The counter bar stays on the board as information.
- **Gadget and star-power tips read 13 items correctly.** The effect reader matched whole words
  only, so "shields herself" and "recovers x health" counted as nothing. Bibi's Batting Stance was
  read as a damage boost and suggested in Heist; it is a shield, and Home Run is now the Heist
  pick, as pros run it. Lola's Stunt Double, Leon's Invisiheal, Nita's Bear With Me and nine
  others now read as healing or shielding.

## 2026-12-04

- **The draft board no longer keeps your browser busy while it sits open.** The pulsing
  active-slot glow and the spinning Ultra Legendary ring used to redraw the whole page 60
  times a second, holding an idle tab at about a third of a CPU core (Chrome flagged it for
  using extra resources). They now run on the graphics card and look nearly the same, cutting the
  tab's idle CPU by about two thirds.

## 2026-12-03

- **Suggestions are back on the model trained on 11.5 million Ranked games.** An automatic
  retrain on the collector's much smaller sample replaced it early on Dec 3 and slightly weakened
  win-probability estimates. The archive model is restored, and automatic retrains now replace it
  only if they score better.

## 2026-12-05

- **A couple of lucky games no longer move your picks much.** When your player tag is loaded, your
  own record with a brawler used to get its full bonus or penalty from as little as one 2-0 set.
  That could put a brawler at the top of your list over a pick the meta rated almost 4 points
  higher. Your record now counts in proportion to how many games it has, using a weight fitted on
  real ranked data. It also counts all your games with that brawler, not just the ones on this map.
- **Draft slots no longer flicker on hover.** Hovering a drafted brawler to see its loadout used
  to blank and re-fade every portrait on the board (bans and both teams) over and over for as
  long as the cursor stayed on it. The board now stays still and only the loadout popover opens.

## 2026-12-02

- **Gear suggestions now match what pros run.** Checked against 52 loadouts from pro ranked
  games: Shield is now always suggested, with Damage as the second gear and Vision in Gem Grab.
  Health, which pros almost never run, is no longer a default pick. The suggested gears now
  match 94 of 104 pro gear slots, up from 58.
- **Better gadget and star power reads.** Effects like "runs faster", "takes less damage",
  hypnotize and charm are now recognized, and an ability's ammo cost no longer counts as a
  reload effect. When both gadgets do the same kind of thing, a secondary effect now decides,
  instead of whichever was listed first.
- Pick suggestions no longer come with a one-line reason ("top winrate on this map", "high
  mastery" and similar). Each one shows the brawler, its score and its stat bars; the game plan
  below the board is where matchups are explained. Ban suggestions keep their line.

## 2026-12-01

- **Suggestions now draw on 11.5 million Ranked games.** The map, matchup and pairing stats
  behind every suggestion now include a public archive of games played since the Nov 11 balance
  patch, on top of the collector's own matches. The archive was compiled from the official API
  by Eli Fried and is MIT-licensed. The match counter now reads in the millions. On 2,756
  drafts played after the archive ends, the suggestions ranked the winning team's picks higher
  than before: 0.636 instead of 0.603, on a scale where 0.5 is chance.
- The ROLE bar on the top suggestion only appears when role fit actually moves the score.
- The draft board displays the number of Ranked matches used for its current draft statistics.
- **Sharper win probabilities.** The draft model now learns from about 11.5 million Ranked games
  since the Nov 11 balance patch (the previous model had about 5,000). On games played after the
  old model went live, it picks the winning side 58% of the time instead of 52%, and its stated
  percentages match how often teams actually win much more closely. The % shown is still the
  chance to win one game.

## 2026-11-30

- Search for a ranked map by name or game mode directly on the draft board. Tap a result
  or select it with the arrow keys and Enter to switch maps and keep your picks and bans.
- The game plan names a gem or ball carrier and explains how to defend a vulnerable teammate
  against a revealed dive. During a turn-based draft it also shows available enemy picks that
  would change those jobs. New Ranked records preserve each player's ban and reported combat
  and objective stats, including measured zeroes.
- Ranked picks and upgrade costs use the Power 11 requirement in every bracket. The board
  uses the six free brawlers announced for the November 19 season and respects each rank’s ban rules.
- Draft stats and model training use the November 11 balance changes as their cutoff. The
  catalog includes Thunder Frogs and the new Ranked maps. Maps enter the board as current
  matches confirm play, and thinly sampled picks still need enough games to qualify.
- The patch watcher follows Supercell’s new location for release notes.

## 2026-10-01

- **Live analysis now starts at the active balance boundary.** Map, matchup, synergy, personal,
  and model training data use the September 16 balance era by default, while the raw archive stays
  available for drift detection and explicit research/backtests. Stale stats/model artifacts are
  rejected instead of silently mixing metas.
- **The draft board names the season's three boosted brawlers.** A compact portrait strip shows
  Ash, Mortis, and Amber with “Free at Power 11,” using the in-game rotation confirmed October 1.
  Separate free grants stay out of this seasonal list. The old Trunk/Willow/Kaze rotation is retired.

## 2026-09-26

- **The map list now follows the live Ranked rotation.** Hot Zone's Quick Travel (in Ranked since
  09-17) and In The Liminal were missing, and five maps that had left the rotation were still
  listed. The upstream catalog still flags Quick Travel as retired, and that flag had hidden a
  live map before (Safe(r) Zone in August). The list now comes from which maps collected Ranked
  games show being played, including when collection is slow. The model learns any such map at
  its next retrain; until then it scores the map as an average map.
- **More fresh Ranked games collected per day.** The collector used to stop at 800 new games an
  hour, about 11k/day. It now collects up to 5000 an hour and checks the most recently active
  players first, so the extra games stay recent. The map rotation, free-brawler detection, and
  win rates react to a patch sooner. An alert now fires when collection stalls for more than 6
  hours; the old check only fired after two days.

## 2026-09-17

- **New About and Contact pages.** [About](https://brawldraft.com/about) says who builds Brawl
  Draft and why: a one-person, open-source, unofficial fan project published under Supercell's
  Fan Content Policy. [Contact](https://brawldraft.com/contact) points bug reports and feature
  requests at the public GitHub issue tracker. Both are linked from the site footers and listed in
  the sitemap.
- **The Privacy page now mentions Cloudflare Web Analytics**, the cookieless page-view counter
  Cloudflare already runs on the site.

## 2026-09-15

- **The home collector processes growing match history with bounded working memory.** Stats
  stream matches, while crawler and rank-export indexes use temporary disk storage. Historical
  matches, recency weighting, and published artifact formats are preserved.

## 2026-09-13

- **Personal picks now account for the Buffies you actually own.** The roster keeps Gadget, Star,
  and Hyper Buffy ownership separate from availability, so Gus with none is scored below a fully
  Buffied Gus while R-T and other brawlers with no released Buffies receive no false penalty. Each
  missing gameplay Buffy is shown as an estimated 1.0-point deduction; old/partial roster data
  remains neutral, and free Ranked brawlers still count as fully built.

## 2026-09-12

- **Loadout advice now has a live data path.** The home crawler can collect ownership profiles,
  build the gated item win-rate artifact, and publish it alongside the match data; Render loads it
  on its normal refresh loop and falls back to the heuristic wherever coverage is still thin.
- **Gadget descriptions and effect parsing are current.** The existing reference snapshot now
  includes the August reworks (including El Primo's Suplex Supplement and Asteroid Belt), and
  loadout classification no longer mistakes words like "removes" or projectile denial for movement
  or raw damage.

## 2026-09-09

- **The post-draft plan now tells each brawler where to start and when to swap.** Finished teams
  get three concrete opening jobs instead of only class labels: an objective position, what to do
  there, and—when the curated map matchup calls for it—which enemy route to match. Parallel Plays
  has the first exact map profile: bottom-left near anchor, top-right pressure, center flex,
  coordinated swaps when an enemy changes zones, and a full collapse once the near zone is fully
  captured. Other maps receive mode-specific jobs without fabricated geometry.

## 2026-09-03

- **A term the model was supposed to have had quietly gone missing from the served model.** The
  win-probability net's class-level within-team synergy matrix — the part that knows two of the
  same archetype are worth a little less together than apart — shipped on 2026-08-27 and then
  vanished from every model published after it. Nothing broke and nothing errored: switching it on
  was an opt-in training flag, the crawler's automatic retrain never passed it, and a retrain
  publishes whenever training succeeds, so each unattended rebuild quietly produced a model
  without the term and shipped it to the live site. It is on by default now, named explicitly in
  the automatic retrain, and the export step refuses to replace the live model with one that has
  fewer capabilities than it. The effect on recommendations was small — the term mostly discounts
  stacked throwers and barely touches stacked tanks — but it was invisible, which is the part
  worth fixing.

## 2026-08-28

- **The draft no longer recommends a brawler it has no data on.** A pick was only ever as good as
  the evidence behind it — but a brawler the crawler has never logged (a datamined catalog entry
  like "Buzz Lightyear", *or* a real brawler that just released, like Wendy) has no evidence at all.
  Its map / synergy / counter signals fell back to neutral and the model embedding was untrained, so
  it was never marked down the way real brawlers with real (sometimes mediocre) stats are — and on a
  first pick where its class role-fit was high (a Damage Dealer on Heist), that "never penalized"
  neutrality floated it into the top picks at **CONFIDENCE 0%**. A brawler is now withheld from the
  recommendations (The Call, the pick list, the meta strip, the ban list) until we've actually
  observed it — its own record has to at least outweigh the smoothing prior. It rejoins the moment
  real games accumulate; nothing that's genuinely in play is affected. (This kicks in only once the
  stats table is populated, so a cold-starting server still shows a full board.)

- **Unreleased brawlers are also dropped from the pickable grid.** A catalog entry flagged
  not-yet-released (Buzz Lightyear) is no longer a selectable tile — you can't draft it in-game, so
  it shouldn't be offered. (The model's vocabulary is untouched; the entry reappears on its own if
  it ever releases.)

## 2026-08-26

- **Free brawlers you own at low power are recommended again.** When you own a brawler that's
  free in Ranked this season, the game hands you a fully-maxed copy — but the tool was reading
  your *account* power level, so an owned-at-Power-1 free brawler was treated as unfieldable and
  silently dropped from your personalized picks, even when it was the map's best pick (Nori on
  Bridge Too Far was the report that surfaced this). The free set now comes from two sources: the
  hand-maintained rotation list **and** a signal read straight from match data — a brawler that
  everyone fields at Power 11, with no one still levelling it, is free right now. That catches
  mid-season grants the release notes never announce (Nori went free ~2026-08-25 with no notice).

- **The "Top Meta" strip now says why a top pick isn't in your list.** On your turn, a strong
  meta pick you can't field (not owned, or under the bracket's power floor) used to just be
  missing from your personalized rail with no explanation, while the meta strip still showed it
  at #1. Those picks are now dimmed and badged with the reason ("needs Power 11 in Mythic"), so
  the two rails reconcile instead of contradicting each other.

## 2026-08-25

- **A data refresh landing mid-draft no longer stalls your next pick.** The server syncs
  fresh match data every 10 minutes, and that used to invalidate your warmed personal
  win-rate stats on the spot — if it happened during your draft, the next pick on your seat
  rebuilt them inline with a full dataset scan (~26 s of "analyzing…" measured live). The
  scorer now serves the just-invalidated stats immediately — ten minutes of global data
  barely moves one player's record — and rebuilds them in the background, so the stall is
  gone from every path except a tag's very first scan, which the pre-warm below already
  covers.

- **Maps added to the Ranked rotation now appear the same day.** When today's flip added
  Beach Ball and Pinhole Punt to the Brawl Ball pool (~18:00 UTC), the board's map list
  would have hidden them for 2–3 days: it only showed maps with a meaningful share of
  collected games, and a just-added map starts from zero. The list now keys off games seen
  in the last 3 days of battle time — a new map surfaces after a few hours of crawling, and
  a map dropped from the rotation leaves within days instead of weeks. If the recent signal
  is missing or too thin (say, after a crawler outage), the old share-of-games cut still
  applies, so the list never goes empty.

- **The day's first personalized pick no longer stalls.** With a saved tag, opening the site
  now pre-warms your personal win-rate stats on the server that scores recommendations, so
  they're ready by the time you reach your first pick. Previously that warm-up ran on the
  wrong machine (the roster lookup host), and the first personalized pick of a session paid a
  full dataset scan — the long "analyzing…" on match one. The warm also re-fires when you
  switch maps, so a mid-session data refresh gets absorbed during the ban phase instead of
  your pick.

## 2026-08-24

- **Per-mode drafting guides.** A new [guides section](https://brawldraft.com/guides) with a
  dedicated page for each of the six Ranked modes — what actually wins the mode, how to
  structure a draft for it, who to ban, and how its competitive map catalog splits into
  archetypes. The pages are static and patch-durable by design: they cover the principles,
  and link to the draft board for the live, data-backed numbers. Linked from the docs nav,
  the site footer, and the draft guide's mode section.

- **Your roster lookup can no longer color anyone else's recommendations.** On the home-hosted
  API, loading a player's roster used to also store it as the server's default, so a later
  visitor who asked for personalized picks without sending their own roster could be scored
  against whoever looked themselves up last. Roster lookups are now strictly read-only — the
  only server-side fallback left is the operator's own roster, loaded once at startup.

- **Draft recommendations are back on the full dataset.** The server is meant to load a
  precomputed stats file built from every collected match, but a rare data glitch — a battle
  log listing the same brawler twice on one team — made that file unreadable, and the server
  had been quietly falling back to stats built from just its most recent 60,000 matches. One
  malformed entry no longer poisons the load, so win rates, synergies, and counters are once
  again computed over the full ~1.6M matches (and every rank bracket, Bronze through
  Legendary, gets its own table again). The health endpoint now also reports which stats
  source is live, so this can never degrade silently again.

- **The MATCHES counter now shows the whole dataset.** The console's header count was reading the
  server's in-memory stats window, which is deliberately capped at the 60,000 most recent matches
  to fit the small cloud instance — so it sat frozen at ~59,864 and looked like data collection
  had died. It now reports the true size of the live dataset (~1.6 million ranked matches and
  growing), counted directly from the synced match file with no extra memory cost.

- **Rank lookups can no longer take the site down — for real this time.** The 2026-08-20 fix
  (decoding the rank index in slices) bought time, not safety: the index has since grown from
  2.5 to 3.0 million players, its decode peak crept back to ~263 MB, and the server was
  OOM-killed again on the 23rd. Three durable fixes ship together: the index is now published
  as raw NumPy arrays (same ~14 MB download, but loading is ~66 MB and a third of a second —
  essentially a memcpy, so growth no longer moves the peak); if the index somehow can't load,
  the server now shows ranks as unknown until the next refresh instead of attempting a ~200 MB
  in-memory rebuild (the very thing that killed it); and a request with an absurdly long player
  tag — which quietly forced a full copy of the index per request, enough for one such request
  to crash the server — is now answered instantly without touching it.

## 2026-08-23

- **Backspace now undoes your last pick.** Press Backspace (or Delete) with the command box empty —
  which it always is right after you place something — and the most recently drafted brawler is
  removed and its slot re-armed to pick again. While you're mid-type it still edits your search text,
  and with nothing on the board it does nothing.

- **The enemy's first pick now sits on the far right.** Their draft fills right-to-left, mirroring
  the in-game layout so the board matches what you're looking at. Your own team is unchanged —
  first pick stays on the left.

- **Your rank re-checks itself every time you switch maps.** Switching maps usually means a new game,
  and rank can drift between games, so the tool now refreshes your live tier automatically instead of
  waiting for you to hit Load — no more drafting a game at last game's rank. It only updates on a
  successful lookup, so a momentary hiccup keeps your last known rank rather than dropping it.

- **Reset now also clears the search box**, so a fresh draft starts with an empty command line.

- **The Heist map "Safe(r) Zone" is back in the pool.** It's live in the ranked rotation, but the
  upstream Brawlify/BrawlAPI catalog still flags it disabled, so it was being filtered out entirely.
  A small force-enable override now keeps it in the ranked pool (and survives the next catalog
  refresh); it surfaces on the site once the crawler has collected enough Heist games on it. Until
  the next retrain the model reads it as a generic Heist map.

## 2026-08-21

- **Your personalized picks now price how far your copy is from the maxed brawler.** Every meta
  number — map win rate, the model's read, synergy, counter — describes a Power 11 brawler on a full
  loadout, because that is what almost the entire corpus is. Scoring an under-leveled or half-built
  copy off that table was silent extrapolation. Now the gap is priced and subtracted from your own
  pick's %: a **measured power-level deficit** (about 4 win-rate points at Power 10, 7.5 at Power 9,
  from a within-player estimate held behind a placebo gate), plus **estimated deficits** for a
  missing star power, gadget, or gear slot. The whole deduction is capped, and it fades out as your
  own record on that brawler grows — a record built on that exact copy already contains the
  handicap. A missing hypercharge is shown but left unpriced; nothing in the match log can measure
  it yet. Relatedly, **mastery is no longer blended into the score** — it is a display-only
  investment bar now, and your personal win rate applies as a small capped nudge rather than a
  weighted signal, so personalization breaks near-ties without floating a weak brawler up the board.

- **Arrow keys now steer the brawler grid from wherever you are.** The grid keeps a live cursor, and
  an arrow pressed outside it moves that cursor by the same step it would from inside — so from a
  fresh board `→` lands on the second brawler and `↓` on the row below, instead of spending a press
  to arrive on the first tile. Previously the keys did nothing until focus had been walked into the
  grid. Typing still owns the caret: with text in the command box, `←`/`→` move through it as before.

- **The post-draft game plan now shows the data, not just the advice.** It used to be a pure
  class-lookup: your three roles, the enemy's three class tips, and mode do's and don'ts. Those
  stay, but the panel now also reads from the same collected matches and win-prob model that rank
  the pick board. A **head-to-head grid** puts your three brawlers against each of theirs, colored
  by verdict, with your comp's average against each enemy — plus three callouts: the matchup to
  lean on, the one at risk, and the enemy your comp does worst against overall. Below it, **form on
  this map** (which of your picks actually performs here, who to play through, who is the weak
  link) and **your pairs** (which two want to play together). At the top, the model's **win
  probability for the finished draft**, and a **style-clash** line reading your comp's shape
  against theirs. Each measured number is shown with the effective sample behind it, and a cell too
  thin to say anything is left out rather than shown at low confidence — the "lean on" and "risk"
  callouts additionally have to clear a two-sigma bar, so a small sample can't take a headline on
  noise. Those two are also split at even, so "lean on" always names a matchup you actually win and
  "risk" one you actually lose. The rule-based half and the measured half are now grouped under
  their own headings, each labelled, so the two never blur.

- **New page: the model dossier.** `/model` is a technical write-up of the machine learning behind
  the board — the antisymmetric logit and the recency-weighted loss set in real LaTeX, nine
  hand-drawn architecture diagrams (the strength path, the counter cross, the mask rows, the two
  decay clocks, the training loop, calibration vs. draft state, signal shares), the full parameter
  table, and the held-out numbers with the places the model loses. Two pieces are interactive: drag
  the logit to watch P(A) + P(B) stay pinned at exactly 1, and click any cell of the 4x4 draft-state
  grid to see what masking does to it. Equations are typeset at build time, so the page ships no
  math JavaScript. "How it works" stays the plain-English version and links across to it.

## 2026-08-20

- **Fixed: an emptied roster could borrow another visitor's.** If the Ranked power-floor filter
  left you nothing fieldable (say, no Power-11 brawlers in a Mythic+ bracket), the backend treated
  your empty roster as "no roster sent" and fell back to the roster it had loaded last — which, on
  a shared host, is whichever player looked theirs up most recently. Your "personalized" picks
  could quietly be scored against someone else's brawlers. An explicitly sent empty roster now
  personalizes against exactly that: nothing owned, just the season's free boosted brawlers.

- **Bigger brawler portraits in the picker, and the boxes around them are gone.** Each grid cell had
  grown to 88px while the portrait inside stayed pinned at 44px, so every brawler sat in the left
  half of a muted grey box with dead space beside it. The portrait now fills its cell and the box is
  gone entirely — with a rarity-colored border on every portrait, a second grey frame around it was
  only competing. Portraits went from 44px to ~62px and a row now holds 11 instead of 8 (unchanged
  at 6 on phones, just larger). Hovering lifts a portrait and glows it in its rarity color.

- **Brawler portrait outlines now show rarity, like in-game.** Portrait borders used to repeat the
  brawler's class color, which the class chips already show. They now use the in-game rarity
  border colors (Rare green through Legendary yellow), and Ultra Legendary brawlers (Sirius, Kaze)
  get the game's animated prismatic ring — a rotating conic gradient with a soft color-cycling
  glow. The picker-grid and top-meta tile hover accents follow rarity too, and the active-slot
  accent ring still takes precedence while a slot is hot.

- **Diamond and below: pick suggestions split into meta + personal columns.** In blind-pick
  brackets everyone on the team picks at once, so marking "which pick is you" never made sense
  there — the seat checkboxes are gone at Diamond and below (Mythic+ keeps them and is unchanged).
  Instead, once your tag loads, the suggestion rail shows two columns for the whole pick phase:
  the map's meta picks, for advising teammates, beside your own best picks — filtered to what you
  can field, weighted by your mastery and your record. Enter locks the top personal pick (marked
  ⏎); with no tag you get the single meta list as before. The brawler picker stays unfiltered in
  these brackets, since teammates' picks are logged from it too.

- **Tab jumps to your first pick on the first press.** The shortcut skipped any unused ban slots as
  advertised, but refused to fire while the cursor sat in the type-to-place box — which is exactly
  where the board parks it on load and after every placement. So the first Tab merely walked focus
  into the brawler grid, and only the second one jumped. It now fires from that box. Every other
  field (the tag box, the map picker) still tabs through normally, and focus is never trapped: once
  the cursor is on your first pick, Tab goes back to plain focus traversal.

- **Looking up your Ranked tier no longer takes the whole site down.** The rank lookup loads an
  index of every crawled player's tier — 2.5 million of them now. Decoding it briefly needed
  ~350 MB for a 28 MB result, which was over the API's memory limit, so the server was killed and
  restarted every single time anyone entered a tag: a few minutes of downtime for everyone, per
  lookup. The index is now decoded in slices, peaking at ~110 MB, with byte-identical results.

- **The map picker now offers only the maps Ranked actually rotates.** It was listing every map
  still in the game's files for the five ranked modes — 113 of them, including pairs you can't
  queue, like "Heist: Pit Stop". The list is now the 27 maps that actually carry their mode's
  ranked games — four per mode (Gem Grab shows seven while the season boundary straddles two
  rotations). A map that's left the rotation keeps a fading tail of old games, so the cut is
  relative: every live map sits within ~8% of its mode's busiest, while a retired one sits 20x
  below. Maps we've barely seen played were ones the model had nothing to say about anyway.
- **Your Ranked tier no longer reports last season's rank as fact.** On a season reset the live
  profile lookup is the only source that knows you've been reset — our match data is a crawl
  snapshot with no season stamp. When that lookup came back "no tier yet this season", the badge
  quietly fell through to the pre-reset snapshot and showed the tier you'd just lost. It now
  says you haven't placed. And when the live lookup can't run at all, the badge still shows the
  snapshot but marks it with a `?` and says so on hover, instead of stating it flatly.

## 2026-08-19

- **Upgrade planner now ranks by value per coin, prerequisites included.** The first cut ranked
  purchases by raw win-rate value with cost as a side note — so its top suggestion could be a star
  power on a brawler still at Power 2 with no items, which you couldn't even field. Every
  recommendation is now the full *package* from where your account actually stands (the power
  climb to your bracket's floor, a first gadget + star power on an unbuilt brawler, the Starr Road
  unlock), priced as a whole and ranked by how much ranked win rate it buys per coin. Ranked's
  power floor is treated as the hard gate it is: below Power 9 (through Diamond) or Power 11
  (Mythic and up) a brawler gets one "make it ranked-ready" card and no item cards. Your live
  Ranked tier sets the floor (pin P9/P11 yourself if the lookup fails — unknown assumes Power 11,
  the safer guess); the bracket's own stats drive the meta read; roster depth discounts a 30th
  option versus a 1st; this season's free brawlers are discounted; unlocks only appear for the
  Starr Road tier you can buy from, with credit prices corrected (Epic 925 / Mythic 1,900 /
  Legendary 3,800 / Ultra Legendary 5,500). Cards show the package steps with per-step cost, a
  value-per-coin meter, and kind filters (Power / Gadgets / Star Powers / Gears / Hypercharges /
  Unlocks).

## 2026-08-18

- **Recommendations now favor the specific map over the game mode.** The mode-archetype nudge
  (e.g. Controllers in Gem Grab, Tanks in Brawl Ball) was quietly about as influential as real map
  win-rates and applied the same on every map of a mode — so the same brawlers surfaced regardless
  of the actual map. It's now scaled down by how much real data exists for that brawler on that
  map: on well-played maps the pick follows the genuine win-rate, while freshly-rotated maps still
  lean on the archetype guidance where there's no data yet. Brawlers no longer flat-top every map
  of their mode.
- **Faster analysis.** The recommend step is ~3.7× faster — the win-probability model now scores
  every candidate in one batched pass instead of one at a time. Identical picks, just quicker.
- **Keyboard-first drafting: Tab and arrow keys.** Press **Tab** to jump straight to your first
  pick, skipping any unused ban slots — handy when only a few bans are used. Browse the brawler
  grid with the **arrow keys**: press ↓ from the search box to drop into the grid, arrow between
  brawlers, and hit Enter to place the highlighted one. Tab still steps through form fields (like
  the tag box) normally and never traps focus, and the same keys work identically on Windows, macOS,
  and Linux.
- **Removed the confusing gear "level" from the loadout popover.** Owned gears used to show a bare
  "Lv3." Brawl Stars removed gear upgrade levels back in 2022 — gears are now a flat purchase at full
  power — so that number (always 3) meant nothing. Owned gears now just show their name.
- **Loadout advice now adjusts to the enemy comp.** The hover popover's gadget / star-power / gear
  picks were frozen at pick time; now the drafted enemy team feeds a bounded overlay: class-count
  reads (dive-heavy, 2 Tanks, poke-heavy) plus a CC-heavy read that fires when *every* enemy
  carries real crowd control in their kit (keyword scan corrected by a full-roster audit — Frank's
  pull, Sandy's sleep and friends were being missed; Carl/Janet's self-dashes no longer count).
  Adjusted items show signed chips ("+ vs dive"), the popover header names the reads it saw, and a
  pick that wins *only because* of the comp is badged ★ PICK · COMP. Gears join in via curated
  counter offsets (Shield vs dive/CC, Damage vs tanks, Health/Speed vs poke). Capped at ±0.15 fit
  so the comp nudges rather than overrules the mode read, measured win rates stay authoritative
  where they exist, and advice refreshes as picks land (Mythic+ drafts only — blind-pick brackets
  can't see the enemy team).
- **Bolt no longer shows Brock's gadgets.** The upstream catalog API serves "Rocket Laces" and
  "Rocket Fuel" under Bolt as well as Brock, and the committed snapshot had carried the duplicate
  since day one — polluting Bolt's loadout advice (the kit-description effect classifier read
  Brock's rockets as Bolt's). The snapshot is fixed, and the catalog fetch now strips any
  accessory served under two brawlers (its description names the real owner) or refuses the
  payload when it can't tell — so the next auto-refresh can't reintroduce it. A test now pins
  accessory-id uniqueness across the committed catalog.
- **Removed the buffie signal everywhere.** The roster API reports which buffies you *own* but
  never how many *exist* per brawler, so the "MISSING BUFFIE" tag misfired on every brawler with
  no buffies released (R-T among them — verified against maxed top-100 rosters). Dropped from the
  pick-card gap tags, the mastery build score (renormalized 3:2:2 over star power / gadget /
  gears), and the purchase advisor.
- **Ranked power floor now actually enforced on the live site.** The live roster service predated
  the gate and omitted `power`, so under-floor brawlers (e.g. a Power-9 Sandy at Legendary) still
  appeared in personalized picks. Redeployed; the picker now marks them "needs Power 11 in
  <bracket>" and they're excluded from your pick's recommendations.
- **Boosted-rotation season flips are now hands-off.** The `valid_until` fail-safe was only
  checked at process start, but the deployed API is kept warm for days — it could serve an expired
  FREE rotation long after a season flipped. The rotation logic now runs on every request against
  an explicit **UTC** clock (all serving hosts agree; hand-staged dates are targetable), and an
  upcoming rotation can be staged with an `active_from` date or exact instant: Season 1
  (Berry / Tara / Meg) serves through 2026-08-18 UTC, and Season 2 (Trunk / Willow / Kaze) takes
  over automatically at 2026-08-19 10:00 UTC — the overnight window between them deliberately
  serves no FREE set, since a wrong badge is worse than a missing one. Non-string dates fail safe
  instead of erroring, a boosted-watch rewrite carries staged dates forward for seasons whose
  names still match, and the committed file is schema-checked in tests.
- Loadout hover: both gear slots are starred on your own seat, not just the single best gear.

## 2026-08-17

- **Purchase advisor** shipped at `/purchases`: enter your tag and get your highest-value next
  purchases — power-11 climbs, gadgets, star powers, gears, hypercharges, new-brawler unlocks —
  ranked by meta strength × purchase impact, with costs as context.
- **Ranked power-floor gate**: drafts never recommend a brawler you can't select in your bracket
  (below Power 9 through Diamond, below Power 11 from Mythic up).

## 2026-08-12

- **Partial-draft-native model**: masked training bakes mid-draft evaluation directly into the
  win-probability net; the deep-search toggle is retired (the lookahead is now implicit).

## 2026-08-11

- **Seat-scoped personalization**: mark which of your team's three picks is *you* — only that
  seat's suggestions filter to your roster and history; teammates draft from the full meta.
- **Season's free "boosted" brawlers**: the three maxed brawlers Ranked hands everyone are
  recommendable even when unowned, with FREE badges (scraped from the official release notes).
- **Loadout hover**: hover any drafted brawler for gadget / star-power / gear advice, filtered to
  what you own on your own seat.
- **Data-driven loadout picks**: gadget/star-power suggestions backed by measured win rates from
  single-item-owner inference, not just heuristics.
- Fixes: ban slots are 3–6 (cursor no longer snaps back to skipped bans); tag-less visitors can no
  longer see the operator's roster; the crawler survives network outages.

## 2026-08-10

- **Console redesign**: the draft board became the tactical-telemetry console (THE CALL, pick
  orders, signal meters, confidence).
- Wendy + Nori added to the reference; the model vocabulary is pinned into the artifact so map
  refreshes can't silently shift embeddings.
- CI watchers added: balance-notes scrape, catalog diff, pipeline staleness.
- Scoring fusion rebalanced toward the trained model per the 995k-match ablation rerun.

## 2026-08-07 → 08-08

- Content pages (draft guide, how-it-works, FAQ), social share card, logo + brand assets, and
  env-gated (dark) AdSense wiring with a privacy page.

## 2026-07-16

- **Balance-change watch**: meta-report artifact, automatic retrain when drift trips, and a daily
  alert pipeline.
- `/api/rank` resolves tiers from a published rank-index artifact; the player tag is remembered
  across visits.

## 2026-06-17 → 06-22 — initial public launch

- Live at **brawldraft.com**: Python win-probability model + draft engine behind FastAPI, Next.js
  board, $0/mo deploy (Render + Cloudflare Pages) self-updating via home crawler → GitHub Release
  artifacts.
- Per-visitor roster personalization through a Cloudflare Tunnel (the Supercell key is IP-locked
  to the home machine); live Ranked-tier resolution; rank-bracket-conditioned stats; blind-pick
  mode for Diamond and below; live model hot-swap; meta-shift banner.
