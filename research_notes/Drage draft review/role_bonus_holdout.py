"""Offline policy probe. Run with the November production backend on PYTHONPATH; see the report."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from bsdraft.data import reference
from bsdraft.engine import tactics
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import build_bracketed
from bsdraft.engine.tiers import match_bracket
from bsdraft.models.serve import WinProbModel

HERE = Path(__file__).resolve().parent
START, DIVIDE, END = 3847434634, 3852032792, 3862684134
BATCH_DIGESTS = [
    'cd579485eefe6118efe37a76163a426de0c2ab578be7997c8490510b155ed54e',
    '7d30692ef452940791663dfde660f9eb0e195a6d0ce34b19d75fd302213ceb53',
]
MODEL_DIGEST = 'a0bc5aaf2d3353ee10edcf96cf27bc18e1f0c07ecb09a6999296382120c7d755'
BONUS = 0.02
SNAKE = {'Mythic', 'Legendary', 'Masters', 'Pro'}
BRAWLERS = {b.id: {'id': b.id, 'name': b.name, 'cls': b.cls} for b in reference.load_brawlers()}
CARRIER = {bid for bid, b in BRAWLERS.items() if b['name'] in tactics.CARRIER_TOOLS['Gem Grab']}
DEFENDER = {bid for bid, b in BRAWLERS.items() if b['name'] in tactics._PEEL}


def read_batches(path):
    with path.open('rb') as f:
        f.seek(START)
        raw = [f.read(DIVIDE - START), f.read(END - DIVIDE)]
    assert [sha256(chunk).hexdigest() for chunk in raw] == BATCH_DIGESTS
    batches = [[json.loads(line) for line in chunk.splitlines()] for chunk in raw]
    ids = [{r['match_key'] for r in batch} for batch in batches]
    assert len(ids[0]) == len(ids[1]) == 5000 and ids[0].isdisjoint(ids[1])
    return batches


def verify_training_snapshot(engine):
    controls = json.loads((HERE / 'november-first-model-replays.json').read_text())['pre_pick_cases']
    verified = {}
    for case in controls:
        state = DraftState(**{k: v for k, v in case['request'].items() if k in DraftState.__dataclass_fields__})
        picks = engine.recommend_picks(state, top=200)
        assert len(picks) == case['november_eligible']
        for entry in case['compared_choices']:
            pick = picks[entry['november_rank'] - 1]
            assert pick.name == entry['name'] and abs(pick.score * 100 - entry['november_pick_score']) < 0.00001
            verified[pick.name] = entry['november_rank']
    return verified


def bonus_candidates(state):
    if state.mode == 'Gem Grab':
        return set() if CARRIER.intersection(state.our_team) else CARRIER
    allies = [BRAWLERS[i] for i in state.our_team]
    enemies = [BRAWLERS[i] for i in state.their_team]
    defense = tactics.dive_defense(state.mode, allies, enemies)
    # Protect an already shown ally. The live plan must be asking for team spacing without a named guard.
    return DEFENDER if defense and defense['name'] is None else set()


def saved_board_shadow_ranks():
    # Illustrate movement on the exact 9,947-game snapshot, independently of the holdout test.
    examples = {}
    for board in json.loads((HERE / 'role_rank.json').read_text())['boards']:
        request = board['replay_request']
        state = DraftState(**{k: v for k, v in request.items() if k in DraftState.__dataclass_fields__})
        bonus = bonus_candidates(state)
        picks = sorted(board['candidates'], key=lambda p: p['score_points'] + 100 * BONUS * (p['id'] in bonus),
                       reverse=True)
        rank, candidate = next((i, p) for i, p in enumerate(picks, 1) if p['name'] == board['chosen'])
        examples[candidate['name']] = {'baseline': candidate['rank'], 'shadow': rank}
    return examples


def chosen_percentiles(engine, state, actual):
    ranked = engine.recommend_picks(state, top=200)
    values = {p.brawler_id: p.score for p in ranked}
    if actual not in values:
        return None
    bonus = bonus_candidates(state)
    def percentile(scores):
        # Fraction of legal alternatives beaten, awarding half credit for a tie.
        chosen = scores[actual]
        return sum((v < chosen) + 0.5 * (v == chosen) for k, v in scores.items() if k != actual) / (len(scores) - 1)
    before = percentile(values)
    if not bonus:
        return before, before
    after = percentile({k: v + BONUS * (k in bonus) for k, v in values.items()})
    return before, after


def sides_for_match(engine, row, mode, bracket):
    sides = [[p['brawler_id'] for p in row[k]] for k in ('team_a', 'team_b')]
    bans = sorted({p['banned_brawler_id'] for k in ('team_a', 'team_b') for p in row[k] if 'banned_brawler_id' in p})
    if len(set(sides[0] + sides[1])) != 6 or set(bans).intersection(sides[0] + sides[1]):
        return None
    scores = []
    for own, opposition in (sides, sides[::-1]):
        picks = []
        for i, actual in enumerate(own):
            allies = own[:i] + own[i + 1:]
            # Slot 5 sees only two enemy picks. Average all three possibilities for their hidden last pick.
            for enemies in combinations(opposition, 2 if mode == 'Gem Grab' else 3):
                state = DraftState(row['map_id'], mode, allies, list(enemies), bans,
                                   we_pick_first=(mode == 'Gem Grab'), rank_bracket=bracket)
                pair = chosen_percentiles(engine, state, actual)
                if pair is None:
                    return None
                picks.append(pair)
        scores.append(np.mean(picks, axis=0))
    return scores


def summarize(samples):
    if not samples:
        return None
    values = np.array([s[1:] for s in samples])
    group_sums = defaultdict(lambda: np.zeros(3))
    for (lobby, before, after) in samples:
        group_sums[lobby] += (before, after, 1)
    groups = np.array(list(group_sums.values()))
    rng = np.random.default_rng(20261130)
    deltas = []
    for _ in range(120):  # small batches bound temporary memory
        draws = rng.integers(len(groups), size=(25, len(groups)))
        totals = groups[draws].sum(axis=1)
        deltas.extend((totals[:, 1] - totals[:, 0]) / totals[:, 2])
    before, after = values.mean(axis=0)
    return {'matches': len(values), 'six_player_map_groups': len(groups),
            'baseline_winner_minus_loser_percentile_points': before * 100,
            'shadow_winner_minus_loser_percentile_points': after * 100,
            'change_points': (after - before) * 100,
            'change_95pct_interval': (100 * np.percentile(deltas, [2.5, 97.5])).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=HERE.parents[1] / 'data/raw/matches.jsonl')
    parser.add_argument('--model', type=Path, default=HERE / 'role_rank_winprob_4968.npz')
    parser.add_argument('--output', type=Path, default=HERE / 'role_bonus_holdout.json')
    args = parser.parse_args()
    assert sha256(args.model.read_bytes()).hexdigest() == MODEL_DIGEST
    old, new = read_batches(args.archive)
    stats, brackets = build_bracketed(matches=old, analysis_start_ts=1794355200, analysis_era_id='2026-11-11')
    assert stats.n == 4968
    model = WinProbModel(args.model, validate_current_era=True)
    assert model.available and model.supports_partial
    engine = DraftEngine(stats, model, brackets)
    last_ts = max(r['ts'] for r in old)
    result = {'batch_sha256': BATCH_DIGESTS, 'model_sha256': MODEL_DIGEST, 'bonus': BONUS,
              'saved_board_shadow_ranks': saved_board_shadow_ranks(),
              'baseline_stats_rows': stats.n, 'reproduced_first_release_ranks': verify_training_snapshot(engine),
              'latest_first_batch_battle_utc': datetime.fromtimestamp(last_ts, timezone.utc).isoformat(),
              'role_definitions': {'carrier': sorted(BRAWLERS[i]['name'] for i in CARRIER),
                                   'defender': sorted(BRAWLERS[i]['name'] for i in DEFENDER)},
              'modes': {}}
    for archive_mode, mode in [('gemGrab', 'Gem Grab'), ('knockout', 'Knockout')]:
        samples, future = [], []
        counts = Counter()
        for row in new:
            if row['mode'] != archive_mode:
                continue
            counts['raw'] += 1
            bracket = match_bracket(row)
            if row['a_won'] is None:
                counts['draw'] += 1
                continue
            if bracket not in SNAKE:
                counts['blind_or_unknown'] += 1
                continue
            scores = sides_for_match(engine, row, mode, bracket)
            if scores is None:
                counts['ineligible_pick_or_inconsistent_board'] += 1
                continue
            margin = (scores[0] - scores[1]) * (1 if row['a_won'] else -1)
            group = row['map_id'], tuple(sorted(row['player_tags']))
            s = (group, *margin)
            samples.append(s)
            if row['ts'] > last_ts:
                future.append(s)
        result['modes'][mode] = {'counts': dict(counts), 'all': summarize(samples),
                                 'strictly_after_last_first_batch_battle': summarize(future)}
        print(mode, result['modes'][mode], flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
