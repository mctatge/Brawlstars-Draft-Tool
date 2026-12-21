#!/usr/bin/env bash
# Run in a fresh checkout of main. Only a dated, verified change can write
# the manifest. Never interpret a scraped heading or body as shell input.
set -euo pipefail
BODY="$RUNNER_TEMP/balance-body.md"
HEADER=$(PYTHONPATH=backend python -m bsdraft.collect.patch_era --issue-body "$BODY" --write)
jq '{status,current_era,proposed_era,dates,future_dates,reason}' <<<"$HEADER"
STATUS=$(jq -er '.status' <<<"$HEADER")
FP=$(jq -er '.notes_fingerprint' <<<"$HEADER")
TITLE=$(jq -er '.title' <<<"$HEADER")
SOURCE=$(jq -er '.source_url' <<<"$HEADER")

# Issue deduplication must never consume a future-dated patch. Reevaluate
# eligibility and recovery from a failed CI dispatch on every daily run.
if [[ "$STATUS" == propose ]]; then
  jq -e '.written == true and .layout_warning == false' <<<"$HEADER" >/dev/null
  ERA=$(jq -er '.proposed_era' <<<"$HEADER")
  [[ "$ERA" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]
  BRANCH="bot/balance-era-$ERA"
  FILE=data/reference/balance_eras.json
  PATCH_FILE=data/reference/patch_changes.json
  git add -- "$FILE"
  # The era's parsed numeric changes (catalog ids and numbers only), when any were read.
  if [[ -n "$(git status --porcelain -- "$PATCH_FILE")" ]]; then git add -- "$PATCH_FILE"; fi
  STAGED=$(git diff --cached --name-only)
  if [[ "$STAGED" != "$FILE" && "$STAGED" != "$FILE"$'\n'"$PATCH_FILE" ]]; then
    echo "Unexpected staged files: $STAGED" >&2
    exit 1
  fi
  git diff --cached --check
  # A manually closed proposal or a review hold must remain closed/held.
  PR=$(gh pr list --state all --base main --head "$BRANCH" --limit 1 \
    --json number,state,labels,headRefOid,autoMergeRequest --jq '.[0] // {}')
  if [[ "$PR" == '{}' ]]; then
    git config user.name "github-actions[bot]"
    git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
    git commit -m "Start the $ERA balance era"
    HEAD_SHA=$(git rev-parse HEAD)
    # Never force an existing branch. Recover an interrupted create only
    # when the entire remote tree matches our generated tree.
    if ! git push origin "HEAD:refs/heads/$BRANCH"; then
      git fetch --depth=1 origin "refs/heads/$BRANCH"
      git diff --quiet HEAD FETCH_HEAD
      HEAD_SHA=$(git rev-parse FETCH_HEAD)
    fi
    NUMBER=$(gh pr create --head "$BRANCH" --base main --title "Start the $ERA balance era" \
      --body "Use the UTC day boundary for [dated balance changes]($SOURCE). The prior match archive stays intact. A merged cutoff rebuilds stats and requests a gated retrain on fresh games. Until that retrain passes, the previous era's model keeps serving with patch offsets when the era's numeric changes were read (data/reference/patch_changes.json)." | grep -oE '[0-9]+$')
  elif jq -e '.state == "OPEN" and (.labels | all(.name != "needs-review"))' <<<"$PR" >/dev/null; then
    NUMBER=$(jq -er '.number' <<<"$PR")
    HEAD_SHA=$(jq -er '.headRefOid' <<<"$PR")
    git fetch --no-tags --depth=1 origin "refs/heads/$BRANCH"
    [[ "$(git rev-parse FETCH_HEAD)" == "$HEAD_SHA" ]]
    # Compare against the generated index. Never auto-merge extra files or
    # a superseded proposal. Let a reviewer resolve a diverged branch.
    git diff --cached --quiet FETCH_HEAD
  else
    echo "Existing proposal closed or flagged for review."
    exit 0
  fi
  # Bot pushes can suppress push CI. Dispatch the protected branch checks
  # against the exact head and request normal, non-admin auto-merge.
  gh workflow run ci.yml --ref "$BRANCH"
  if ! jq -e '.autoMergeRequest != null' <<<"$PR" >/dev/null; then
    gh pr merge "$NUMBER" --match-head-commit "$HEAD_SHA" --auto --squash --delete-branch
  fi
fi

MARKER="<!-- bs-patch:$FP -->"
LABELS=(--label balance-change)
if [[ "$STATUS" == review ]]; then
  MARKER="<!-- bs-era-review:$(jq -er '.fingerprint' <<<"$HEADER") -->"
  printf '\n\n**Review the effective balance date.** %s No automatic cutoff was written.\n%s\n' \
    "$(jq -er '.reason' <<<"$HEADER")" "$MARKER" >> "$BODY"
  LABELS+=(--label needs-review)
elif jq -e '.has_content == false and .layout_warning == false' <<<"$HEADER" >/dev/null; then
  exit 0
fi
EXISTS=$(gh issue list --label balance-change --state all --limit 500 --json body |
  jq --arg m "$MARKER" 'any(.[]; .body | contains($m))')
if [[ "$EXISTS" == true ]]; then
  echo "Already reported $MARKER"
  exit 0
fi
gh label create balance-change --color 5319E7 --description "Official balance or brawler changes" --force
if [[ "$STATUS" == review ]]; then
  gh label create needs-review --color B60205 --description "Automated: needs a human before it can land" --force
fi
gh issue create --title "$TITLE" "${LABELS[@]}" --body-file "$BODY"
