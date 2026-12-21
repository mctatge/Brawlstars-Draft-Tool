# Summarize every failed retrain-model.yml run since 2026-12-03: incumbent sha, dataset size, gate delta.
#   bash scan_ci_runs.sh /tmp/gate-logs
L=${1:?log dir}; mkdir -p "$L"; R=$(gh repo view --json nameWithOwner -q .nameWithOwner)
ids=$(gh run list -R $R --workflow retrain-model.yml --limit 100 --json databaseId,createdAt,conclusion -q '.[] | select(.conclusion=="failure" and .createdAt > "2026-12-03") | .databaseId')
for id in $ids; do [ -s $L/f$id.log ] || gh run view $id -R $R --log > $L/f$id.log 2>/dev/null & done; wait
for f in $L/f*.log; do id=$(basename $f .log); t=$(head -1 $f | awk -F'\t' '{print $3}' | cut -c1-16)
 sha=$(grep -oE "[0-9a-f]{64}  data/processed/winprob.npz$" $f | head -1 | cut -c1-8)
 g=$(grep -oE "paired logloss delta [+-][0-9.]+ exceeds the allowance [0-9.]+" $f | head -1 | sed 's/paired logloss delta //')
 n=$(grep -oE "samples=[0-9]+" $f | head -1)
 other=""; [ -z "$g" ] && other=$(grep -m1 -oE "(Error|error|refus|SystemExit|Waiting)[^\"]{0,110}" $f | head -1)
 echo "$t ${id#f} inc=$sha $n gate=[$g] $other"; done | sort
