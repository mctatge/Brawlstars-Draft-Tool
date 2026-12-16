# Download one data-latest asset, retrying through the crawler's hourly republish.
#
# The home crawler replaces every data-latest asset each hour (`gh release upload --clobber`
# deletes, then uploads). For the ~578 MB matches.jsonl.gz that leaves a window of minutes in
# which the asset is missing ("no assets match the file pattern") or a download already in
# flight is cut off ("stream error ... PROTOCOL_ERROR"). Both failed retrain runs on 2026-12-15.
# Retry for up to ~15 minutes, and check that a .gz arrived whole before accepting it.
#
# Usage: source .github/scripts/release-download.sh; release_download <asset-name> <dir>
# (sourced, not executed, so the workflow tests' stubbed `gh` applies.)
release_download() {
  local asset=$1 dir=$2 attempt
  mkdir -p "$dir"
  for attempt in 1 2 3 4 5 6 7 8; do
    rm -f "$dir/$asset"
    if gh release download data-latest --pattern "$asset" --dir "$dir" --clobber; then
      if [[ "$asset" != *.gz ]] || gzip -t "$dir/$asset"; then
        return 0
      fi
      echo "::warning::$asset arrived truncated (attempt $attempt)"
    else
      echo "::warning::$asset download failed (attempt $attempt); the crawler may be republishing"
    fi
    sleep $(( attempt * ${RELEASE_RETRY_SECONDS:-30} ))
  done
  echo "::error::$asset still unavailable after 8 attempts"
  return 1
}
