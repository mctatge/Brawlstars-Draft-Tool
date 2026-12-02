"""Re-score 72 filmed draft choices with identical deployed engine, stats, bans and brackets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'data/processed/post-fix-comparison'
SEATS = ROOT / 'research_notes/Drage draft review/patch_window_replays.json'
COMMIT = '7e16aad19839fc20517a7fd0baa8053cf1c705b1'
STATS_SHA = '770e27fd5d311c402f143038932a8f921ad3ae633bc1fdf5565229a39b7091d0'


def score(model_name):
    from bsdraft.engine.engine import DraftEngine
    from bsdraft.engine.state import DraftState
    from bsdraft.engine.stats_store import load_stats
    from bsdraft.models.serve import WinProbModel

    stats_path = EXP / 'replay-stats.json.gz'
    assert hashlib.sha256(stats_path.read_bytes()).hexdigest() == STATS_SHA
    stats, brackets = load_stats(stats_path)
    model_file = EXP / f'{model_name}.npz'
    model = WinProbModel(model_file)
    assert model.available and model.supports_partial
    engine = DraftEngine(stats, model, brackets)
    rows = []
    for seat in json.loads(SEATS.read_text())['drage_seats']:
        state = DraftState(**seat['pre_pick_state'])
        assert seat['missing_ban_slots'] == 0 and state.next_to_act() == 'us'
        picks = engine.recommend_picks(state,top=200)
        ranked = [p.name for p in picks]
        position = next((i for i,name in enumerate(ranked,1) if name.casefold()==seat['lock'].casefold()),None)
        rows.append({'url':seat['url'],'map':seat['map'],'lock':seat['lock'],'rank':position,
                     'top':ranked[:3],'candidates':len(picks)})
    ranks = [r['rank'] for r in rows if r['rank']]
    return {'rows':rows,'model_sha256':hashlib.sha256(model_file.read_bytes()).hexdigest(),
            'eligible':len(ranks),'top12':sum(r<=12 for r in ranks),'median_rank_when_eligible':median(ranks),
            'stats_n':stats.n,'stats_sha256':STATS_SHA,'engine_commit':COMMIT}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',choices=['incumbent','challenger'],required=True)
    parser.add_argument('--inside-pinned-checkout',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.inside_pinned_checkout:
        (EXP / f'drage-{args.weights}.json').write_text(json.dumps(score(args.weights),indent=2)+'\n')
        return
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)
        archive=src/'source.tar'
        subprocess.run(['git','archive','-o',str(archive),COMMIT,'backend/bsdraft','data/reference'],cwd=ROOT,check=True)
        subprocess.run(['tar','-xf',str(archive),'-C',tmp],check=True)
        env={**os.environ,'PYTHONPATH':str(src/'backend')}
        subprocess.run([sys.executable,__file__,'--weights',args.weights,'--inside-pinned-checkout'],env=env,check=True)


if __name__=='__main__':
    main()
