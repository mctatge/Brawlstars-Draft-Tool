# Sixth-pick comparison

December 13, 2026. Use the first 25 complete blocks of the existing
tag-free forward sample (22,637 solo lobbies, 24 maps) once for a separate
sixth-seat replay. This retrospective analysis has no effect on the ongoing
pick four and five tests. The archive contains final selections. The sixth
player is assigned by a hash of player identities independent of results.
For each lobby, keep the two allies and all three opponents, remove bans
and locks from the public pool and score the hidden player's actual choice
and every legal alternative. Use one round per lobby. No personalization.

Compare the live sixth-pick network with the complete-lineup model used
inside the picks one through five forecast. Change only the model term,
preserving the role prior and all other weights. As a second candidate,
average the two team probabilities equally. No tuning of weights, brawler
exceptions or use of the Draco board in fitting. Frozen stats and models
must precede the sample. Include fallbacks in each comparison.

Look for improvements in both AUC of the played pick score and the mean
percentile difference between winning and losing picks. Use paired
lobby-level uncertainty for both metrics. Also check log loss of the
underlying team probability, changes in top pick, and breakdowns by rank,
Heist and Bridge Too Far. The subgroups are diagnostics. This is a test
of prediction and relative placement. It cannot estimate the causal
effect of following a recommendation. Keep any prototype local.

## Reproduction

Run from the repository root with NumPy and the project environment.
The frozen, tag-free sample and snapshots are private inputs. The original
sample producer is `forward_sample.py` on the counterpick-exposure branch.
The loader verifies the block and board digests and ignores subsequent
complete blocks. Results contain only aggregate metrics.

```bash
export PYTHONPATH=backend
dir="research_notes/Sixth pick"
boards="$HOME/.codex/bsdraft-forward/forward.json"
control="$HOME/.codex/worktrees/counterpick-exposure/Brawl Draft/data/processed/counterpick-forward/control"
out=$(mktemp -d)
python "$dir/replay.py" "$boards" "$control" "$out/sixth.npz"
python "$dir/metrics.py" "$out/sixth.npz" > "$out/results.json"
python "$dir/sensitivity.py" "$boards" "$control" > "$out/sensitivity.json"
```

[Results and interpretation](../../docs/model-evaluation.md#sixth-pick-experiment)
include the secondary all-player check on Bridge Too Far. This check was
added after seeing the original comparison. Each lobby contributes one
average gap, keeping all six substitutions together.
