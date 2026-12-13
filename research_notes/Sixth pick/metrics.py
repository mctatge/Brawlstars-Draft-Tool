"""Paired effects by lobby. AUC uses DeLong placements with half credit for ties."""
import json
import sys
import numpy as np

ARMS = ("current", "map_rank", "equal_mix")


def placements(pos, neg):
    """For each winner and loser, fraction of opposite outcomes correctly ordered."""
    def below(x, ref):
        ref = np.sort(ref)
        return (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right")) / (2 * len(ref))

    return below(pos, neg), 1 - below(neg, pos)


def effect(value, *parts):
    # Each array holds paired observations of a mean, split by outcome where needed.
    # A sign reversal of a whole stratum leaves its variance unchanged.
    delta = value - value[0]
    se = np.sqrt(sum((x - x[:, :1]).var(axis=0, ddof=1) / len(x) for x in parts))
    return {
        name: dict(estimate=float(value[j]), delta=float(delta[j]),
                   ci95=[float(delta[j] - 1.96 * se[j]), float(delta[j] + 1.96 * se[j])])
        for j, name in enumerate(ARMS)
    }


def summary(won, rows):
    score, pct, prob, leader = rows.transpose(2, 0, 1)
    if min(won.sum(), (~won).sum()) < 2 or np.any((prob <= 0) | (prob >= 1)):
        raise ValueError("Need two examples per class and probabilities strictly inside (0, 1)")
    positive, negative = [np.stack(x, axis=1) for x in zip(
        *(placements(col[won], col[~won]) for col in score.T))]
    loss = -np.log(np.where(won[:, None], prob, 1 - prob))
    return dict(
        lobbies=len(won), wins=int(won.sum()),
        pick_auc=effect(positive.mean(0), positive, negative),
        percentile_gap=effect(pct[won].mean(0) - pct[~won].mean(0), pct[won], pct[~won]),
        team_log_loss=effect(loss.mean(0), loss),
        first_changed=dict(zip(ARMS, (leader != leader[:, :1]).sum(0).tolist())),
    )


def report(source):
    with np.load(source, allow_pickle=False) as data:
        won, rows = data["won"], data["rows"]
        groups = {r: data["bracket"] == r for r in np.unique(data["bracket"]).tolist()}
        groups.update({"Heist": data["mode"] == "Heist", "Bridge Too Far": data["mid"] == 15000072})
        return dict(sample=json.loads(data["info"].item()), overall=summary(won, rows),
                    diagnostics={k: summary(won[m], rows[m]) for k, m in groups.items()})


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1]), indent=2, allow_nan=False))
