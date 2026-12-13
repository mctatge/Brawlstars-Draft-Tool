# Opening map evidence

On December 13 a rare brawler led on Dry Season because his high map
rate outweighed a near tie in the draft forecast. The battle log lacks
pick order. Selection into favorable lineups is a hypothesis, and sampling
noise is a second explanation. Evaluate the reliability of using these
records in opening recommendations without treating one loss as a label
for every possible opener.

Use the [frozen sample and engine](../Sixth%20pick/plan.md) with the actual
bans and no locks. Score each of the six played brawlers as a hypothetical
first pick from the same legal pool, preserving the production draws and
forecast. This covers both teams symmetrically. No roster adjustments.
Use the first 7,500 lobbies for development and the remaining lobbies as
a later check. No edits to the running forward study or its inputs.

Compare the current ranking with discounting the map term for small
rank and map samples. Consider shrinking toward the reply forecast, the
all-ranks map rate or even odds. Check a single common strength across all
ranks and maps. Consider mixtures if supported by development data. Include
removing the map term in the comparison. Leave other seats unchanged.

Primary metric is within-lobby ordering, the fraction of the nine
winner versus loser pairs that rank the winner higher, splitting ties.
Also check squared error on played brawlers and separately inspect choices
with fewer than 400 weighted games. Keep all six players together for paired
uncertainty. Report ranks separately. These metrics evaluate predictive
ordering of observed picks. They cannot establish a causal effect or
identify how many games would be won by picking a different opener.

## Candidate selected on the development rows

Shrinking every record toward even odds gave extra credit to weak picks
and lost information. Moving every small map sample toward the forecast
also hurt. Test discounting just the above-average part of a record with
400 weighted games giving half credit. The development comparison favored
more map weight where the map advantage is well supported. Test 0.50 map,
0.15 forecast and 0.10 neutral role. Compare the smaller move to 0.40 map
and 0.25 forecast as a sensitivity check, and separate the effects of the
weight swap and reliability adjustment. Both variants keep the same overall
scale. A parallel exploratory comparison on all rows omitted bans, so this
is a retrospective study, not a prospective or fully blind test.

For computational cost, inspect first choice changes and percentiles using
the full legal pool every 20th lobby in the later sample. Check the first
pool against a reference scoring call. Keep roster and bans fixed for the
Dry Season replay.

## Decision and reproduction

Choose the smaller swap. It preserves more influence from predicted
counters, changed 110 of 757 leaders versus 175 for the larger swap,
and produced the same number of leaders with limited map evidence.
The reliability adjustment trades a little predictive accuracy compared
with changing only the weights for fewer leaders based on small samples.
The comparison includes the smaller weights alone as a follow-up check.

The [main results](results.json) use the inputs pinned by the sixth-pick
study. Order follows crawler arrival blocks with some backfill. The
[archive check](archive_results.json) is a separate retrospective test
on December 4–10 sets. It uses an older outcome fit, omits later rank
offsets and the final choice tilt, and has no bans. Its fit directory
contains the November stats archive and individual_win.npz. It needs
the November battle log for map identity and the extended season 56
Parquet file. All digests are checked by the scripts. Run from the
repository root with Python 3.11, NumPy and PyArrow.

```bash
export PYTHONPATH=backend
dir="research_notes/Opening map evidence"
out=$(mktemp -d)
python "$dir/sample.py" "$boards" "$control" "$out/played.npz"
python "$dir/pools.py" "$boards" "$control" "$out/pools.npz"
python "$dir/compare.py" "$out/played.npz" "$out/pools.npz" > "$out/results.json"
python "$dir/archive.py" "$fit" "$battles" "$season" > "$out/archive_results.json"
```

[Interpretation](../../docs/model-evaluation.md#opening-map-evidence)
