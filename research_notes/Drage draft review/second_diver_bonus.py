"""Fixed +2 point shadow test for two visible divers. No policy or model changes.

Use the released bsdraft backend on PYTHONPATH and the same directory as
role_bonus_holdout.py. Defaults use the original repo archive and frozen .npz.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
from bsdraft.engine import tactics
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import build_bracketed
from bsdraft.engine.tiers import match_bracket
from bsdraft.models.serve import WinProbModel
from role_bonus_holdout import BRAWLERS, BATCH_DIGESTS, DEFENDER, HERE, MODEL_DIGEST, SNAKE, read_batches, verify_training_snapshot

DIVERS = frozenset(i for i,b in BRAWLERS.items() if b['name'] in tactics._DIVE)
BACK = frozenset(b['id'] for b in tactics._backline(list(BRAWLERS.values())) if b['id'] not in DEFENDER)
BONUS = 0.02
SEATS = {4: (1,2), 5: (2,2), 6: (2,3)}
# For each side and seat, give every legal assignment to seen/hidden players the same weight.
CHOICES = {seat: math.comb(3,a)*math.comb(3,b)*(3-a) for seat,(a,b) in SEATS.items()}
REPS = 3000
SEED = 20261130


def setup(archive, weights):
    global engine
    old, _ = read_batches(archive)
    stats, brackets = build_bracketed(matches=old, analysis_start_ts=1794355200, analysis_era_id='2026-11-11')
    assert stats.n == 4968 and sha256(weights.read_bytes()).hexdigest() == MODEL_DIGEST
    engine = DraftEngine(stats, WinProbModel(weights, validate_current_era=True), brackets)
    # The snapshot is immutable for the lifetime of this research process. Memoizing these
    # pure lookups avoids redoing the same shrinkage computations for every candidate.
    for table in (stats,*brackets.values()):
        for name in ('brawler_rate','synergy','counter'):
            setattr(table,name,lru_cache(maxsize=24000)(getattr(table,name)))


def score_slate(key):
    mid,mode,bracket,bans,seat,allies,enemies = key
    state = DraftState(mid,mode,list(allies),list(enemies),list(bans),we_pick_first=seat<6,rank_bracket=bracket)
    rows = engine.recommend_picks(state,top=200)
    ids = np.array([r.brawler_id for r in rows])
    before = np.array([r.score for r in rows])
    rewarded = np.isin(ids,list(DEFENDER))
    after = before + rewarded*BONUS
    def ranks(scores):
        # Midranks keep rank and percentile well-defined at exact ties.
        v = np.sort(scores)
        weaker = np.searchsorted(v,scores,'left')
        equal = np.searchsorted(v,scores,'right') - weaker
        return len(v) - weaker - (equal-1)/2
    r0,r1 = ranks(before),ranks(after)
    return ids,r0,r1


def prepare(archive):
    old,new = read_batches(archive)
    split = max(r['ts'] for r in old)
    slates = defaultdict(list)
    records = []
    excluded = Counter()
    for r in new:
        br = match_bracket(r)
        sides = [tuple(sorted(p['brawler_id'] for p in r[k])) for k in ('team_a','team_b')]
        raw_bans = [p.get('banned_brawler_id') for k in ('team_a','team_b') for p in r[k]]
        if r['a_won'] is None:
            excluded['draw_or_unlabeled'] += 1
            continue
        if br not in SNAKE:
            excluded['non_snake_or_unknown_bracket'] += 1
            continue
        if any(v is None for v in raw_bans):
            excluded['incomplete_bans'] += 1
            continue
        bans = tuple(sorted(set(raw_bans)))
        if len(set(sides[0]+sides[1]))!=6 or set(bans)&set(sides[0]+sides[1]):
            excluded['repeated_or_banned_pick'] += 1
            continue
        mode=MODE_CAMEL_TO_DISPLAY[r['mode']]
        record=dict(map=r['map_name'],mode=mode,lobby=(r['map_id'],tuple(sorted(r['player_tags']))),
                    future=r['ts']>split,win=r['a_won'],side_outcomes=[],rank={},seat_appearances=Counter())
        # Each side/match enters the direct outcome comparison once, irrespective of
        # the number of hypothetical hidden picks. Require an unambiguously exposed ally.
        for side in (0,1):
            own,opp=sides[side],sides[1-side]
            ng=DEFENDER.intersection(own)
            nd=len(DIVERS.intersection(opp))
            if BACK.intersection(own) and len(ng)<=1 and nd>0:
                record['side_outcomes'].append((nd,bool(ng),bool(r['a_won'])==(side==0),next(iter(ng),None),
                    engine.model.prob(list(own),list(opp),r['map_id'],mode)))
            for seat,(na,ne) in SEATS.items():
                for allies in combinations(own,na):
                    if not BACK.intersection(allies) or DEFENDER.intersection(allies):
                        continue
                    for enemies in combinations(opp,ne):
                        nd = len(DIVERS.intersection(enemies))
                        if nd == 0:
                            continue
                        key=(r['map_id'],mode,br,bans,seat,allies,enemies)
                        targets=tuple(i for i in own if i not in allies)
                        slates[key].append((len(records),side,targets))
                        record['seat_appearances'][nd,seat]+=len(targets)
        records.append(record)
    return records,slates,excluded,split


def interval(groups, coefficients):
    """Bootstrap paired match totals jointly within a map/six-player cluster."""
    if not groups:
        return None
    arr=np.array(list(groups.values()),dtype=float)
    # Values and denominators for one or more means/contrasts.
    terms=arr.sum(axis=0)
    num,den=terms[::2],terms[1::2]
    if (den==0).any():
        return {'estimate':None,'ci95':None,'clusters':len(arr)}
    point=float((num/den)@coefficients)
    enough=(arr[:,1::2]>0).sum(axis=0).min()>=8
    sims=[]
    if enough:
        rng=np.random.default_rng(SEED)
        for _ in range(REPS//50):
            ix=rng.integers(0,len(arr),size=(50,len(arr)))
            v=arr[ix].sum(axis=1)
            good=(v[:,1::2]>0).all(axis=1)
            sims.extend((v[good,::2]/v[good,1::2])@coefficients)
    return {'estimate':point,'ci95':np.quantile(sims,[.025,.975]).tolist() if sims else None,'clusters':len(arr)}


def summarize(records,nd):
    # A match's winner-minus-loser change is zero on untreated hidden-pick assignments.
    # Each seat is equally weighted, then each complete match is equally weighted.
    pool=defaultdict(lambda:np.zeros(2))
    exposed=defaultdict(lambda:np.zeros(2))
    gap=defaultdict(lambda:np.zeros(4))
    per_seat={s:defaultdict(lambda:np.zeros(2)) for s in SEATS}
    observed=defaultdict(lambda:np.zeros(4))
    nr=hits=nside=0
    counts=Counter()
    observed_sums=np.zeros((2,3))
    named=Counter()
    triggered=[]
    baseline=np.zeros(2); updated=np.zeros(2); weights=np.zeros(2)
    for r in records:
        group=r['lobby'];nr+=1
        # rank cell contains sum of percentile changes, original and new percentile, and n.
        data=r['rank'].get(nd,np.zeros((2,3,4)))
        win_side=int(not r['win']);loss_side=1-win_side
        covered=data[:,:,3].sum()>0
        deltas=np.array([(data[win_side,i,0]-data[loss_side,i,0])/CHOICES[s] for i,s in enumerate(SEATS)])
        delta=float(deltas.mean())
        pool[group]+=(delta,1)
        if covered:
            hits+=1
            exposed[group]+=(delta,1)
            triggered.append(r)
            for i,s in enumerate(SEATS):
                if data[:,i,3].sum():
                    per_seat[s][group]+=(deltas[i],1)
            for orientation,side in enumerate((win_side,loss_side)):
                # Equal weight for equally plausible seats; average only triggered choices.
                d=sum(data[side,i,:]/CHOICES[s]/3 for i,s in enumerate(SEATS))
                baseline[orientation]+=d[1];updated[orientation]+=d[2];weights[orientation]+=d[3]
                gap[group][2*orientation:2*orientation+2]+=d[[0,3]]
        for n,guard,won,guard_id,prob in r['side_outcomes']:
            if n!=nd:continue
            nside+=1;cell=int(guard)
            counts['guard' if guard else 'none']+=1
            observed_sums[cell]+=(won,prob,1)
            observed[group][2*cell:2*cell+2]+=(100*(won-prob),1)
            if guard:named[BRAWLERS[guard_id]['name']]+=1
    def rawcell(i):
        w,p,k=observed_sums[i]
        return {'sides':int(k),'wins':int(w),'win_rate':w/k if k else None,'frozen_model_expected':p/k if k else None}
    def divide(n,d):return float(n/d) if d else None
    return {'screened_matches':nr,'triggered_matches':hits,'triggered_lobbies':len(exposed),
            'all_match_change_winner_minus_loser_percentile_points':interval(pool,[1]),
            'triggered_match_change_winner_minus_loser_percentile_points':interval(exposed,[1]),
            'triggered_by_seat_change':{str(s):interval(v,[1]) for s,v in per_seat.items()},
            'conditional_on_triggered_choices':{'winner_baseline':divide(baseline[0],weights[0]),
                'winner_shadow':divide(updated[0],weights[0]),'loser_baseline':divide(baseline[1],weights[1]),
                'loser_shadow':divide(updated[1],weights[1]),'change_in_winner_minus_loser_gap':interval(gap,[1,-1])},
            'actual_completed_boards':{'guard':rawcell(1),'no_guard':rawcell(0),
                'guard_minus_no_guard_residual_pp':interval(observed,[-1,1]),'guard_names':dict(named)}}


def rank_movement(guards):
    if not guards:return {'n':0}
    pairs=np.array(guards);a,b=pairs.T
    return {'n':len(pairs),'baseline_rank_median':float(np.median(a)),'shadow_rank_median':float(np.median(b)),
            'individual_rank_gain_median':float(np.median(a-b)),
            'individual_rank_gain_quartiles':np.quantile(a-b,[.25,.75]).tolist(),
            'new_top_5':int(((a>5)&(b<=5)).sum()),'new_top_10':int(((a>10)&(b<=10)).sum())}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,default=HERE.parents[1]/'data/raw/matches.jsonl')
    ap.add_argument('--weights',type=Path,default=HERE/'role_rank_winprob_4968.npz')
    ap.add_argument('--output',type=Path,default=HERE/'second_diver_bonus.json')
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    setup(args.archive,args.weights)
    verified=verify_training_snapshot(engine)
    records,slates,excluded,split=prepare(args.archive)
    keys=sorted(slates,key=lambda key:-len(DIVERS.intersection(key[-1])))
    counts=Counter();distributions=defaultdict(list);played=defaultdict(list)
    guard_by_name=defaultdict(lambda:defaultdict(list));num_changed_top1=Counter()
    def collect(key,result):
        nd=len(DIVERS.intersection(key[-1]));seat=key[4];col=seat-4
        ids,r0,r1=result
        ix={n:i for i,n in enumerate(ids)}
        counts[nd]+=1
        num_changed_top1[nd]+=int(set(ids[r0==r0.min()])!=set(ids[r1==r1.min()]))
        for guard in DEFENDER.intersection(ids):
            i=ix[guard];pair=(r0[i],r1[i])
            distributions[nd].append(pair);guard_by_name[nd][BRAWLERS[guard]['name']].append(pair)
        for idx,side,targets in slates[key]:
            cell=records[idx]['rank'].setdefault(nd,np.zeros((2,3,4)))[side,col]
            for bid in targets:
                assert bid in ix, 'Reconstructed played candidate excluded from its legal baseline slate'
                i=ix[bid];p0=100*(len(ids)-r0[i])/(len(ids)-1);p1=100*(len(ids)-r1[i])/(len(ids)-1)
                cell+=(p1-p0,p0,p1,1)
                if bid in DEFENDER:played[nd].append((r0[i],r1[i]))
    def snapshot(nd):
        return dict(unique_triggered_slates=counts[nd],top_one_changed_slates=num_changed_top1[nd],
                    legal_guard_rank_points=rank_movement(distributions[nd]),
                    actually_played_guard_rank_points=rank_movement(played[nd]),
                    legal_guard_moves_by_name={k:rank_movement(v) for k,v in guard_by_name[nd].items()},
                    all=summarize(records,nd),strict_future=summarize([r for r in records if r['future']],nd))
    out=dict(archive_sha256=BATCH_DIGESTS,model_sha256=MODEL_DIGEST,snapshot_verified=verified,
             frozen_stat_matches=4968,new_batch_entries=5000,excluded=dict(excluded),
             total_eligible=len(records),last_old_battle_utc=datetime.fromtimestamp(split,timezone.utc).isoformat(),
             tactic_sha256=sha256(Path(tactics.__file__).read_bytes()).hexdigest(),
             bonus_points=2,divers=sorted(tactics._DIVE),guards=sorted(tactics._PEEL),
             backline_classes=sorted(tactics._BACKLINE),backline_extras=['Rico','Colt'],analyses={})
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(args.archive,args.weights)) as pool:
        for nd in [2,3,1]:
            subset=[k for k in keys if len(DIVERS.intersection(k[-1]))==nd]
            for key,res in zip(subset,pool.map(score_slate,subset,chunksize=32)):
                collect(key,res)
            out['analyses'][str(nd)]=snapshot(nd)
            scope=out['analyses'][str(nd)]['all']
            print(nd,'divers:',counts[nd],'distinct slates;',scope['triggered_matches'],'triggered matches;',scope['triggered_match_change_winner_minus_loser_percentile_points'],flush=True)
    out['two_divers_by_mode']={}
    out['two_divers_by_map']={}
    for field,target in [('mode','two_divers_by_mode'),('map','two_divers_by_map')]:
        for value in sorted(set(r[field] for r in records)):
            subset=[r for r in records if r[field]==value]
            s=summarize(subset,2)
            out[target][value]={k:s[k] for k in ('screened_matches','triggered_matches','triggered_lobbies',
                'triggered_match_change_winner_minus_loser_percentile_points','actual_completed_boards')}
    out['method']={'policy':'Exactly two named opposing divers revealed; apply a fixed 2 points to each legal reviewed guard if locked allies include a non-guard vulnerable backliner and contain no guard. At enforcement, at least two versus exactly two differs only for three visible divers; this dataset reports three separately. The one-diver calculation is a hypothetical specificity control; the actual two-diver policy gives zero bonus there.',
       'ranking':'Unpersonalized released DraftEngine with the frozen 4,968-match stats and original November checkpoint. Only recorded six-slot ban sets from labeled Mythic+ 3v3 ranked games. Duplicate named bans across teams are accepted and deduplicated in availability. No objective, player score, outcome or unrevealed pick enters the scoring slate.',
       'simulation':'Pick order is absent. For each side, enumerate every combination of the locked actual teammates/enemies and played candidate at seats 4, 5, 6. For each seat each assignment counts equally. The three seats count equally per side, including zero changes for inapplicable assignments. Winner and loser scores are paired within match. Percentiles give half credit for ties. This does not identify the real turn or a counterfactual win.',
       'movement':'Rank summaries use each distinct actionable board and legal defender equally. The played-guard movement additionally repeats each potential played guard per qualifying assignment and archived entry; the match-level endpoint, not its descriptive counts, handles dependence.',
       'outcomes':'Completed-board outcome cells count each qualifying side once; exactly two/one/three divers on the opposing completed team, ≥1 strict non-guard backliner, and zero or one reviewed guard. Residual is win minus frozen completed-board probability. Endpoint includes no boards already covered when the candidate was hidden; real rank, map, and opponents still differ across guarded/unguarded teams.',
       'uncertainty':'Percentile 95% intervals from 3,000 bootstraps of same-six-player/same-map lobbies, preserving both sides and every recorded round. At least 8 lobbies contributing to every contrasted mean are required to display an interval. Player reuse between lobbies and composition, skill, draft order and pickup sampling remain potential confounds. The untested alternative outcome after substituting a recommendation is unavailable.',
       'scope':'The current archive ended at the frozen first enriched 5,000 match boundary when this was run. The collection split overlaps in battle time; a second slice includes only battles strictly later than the maximum training timestamp.'}
    args.output.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':
    main()
