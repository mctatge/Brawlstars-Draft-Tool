"""Drive the watch and retrain workflows with no network, checkout or publishing access."""
import json
import os
import shlex
import shutil
import subprocess

import pytest

from bsdraft.constants import REPO_ROOT

yaml = pytest.importorskip("yaml")
pytestmark = pytest.mark.skipif(not shutil.which("jq") or not shutil.which("bash"),
                                reason="GitHub workflow shell tools unavailable")

WORKFLOWS = REPO_ROOT / ".github/workflows"


def _step(workflow, job, name):
    spec = yaml.load((WORKFLOWS / workflow).read_text(), Loader=yaml.BaseLoader)
    steps = spec["jobs"][job]["steps"]
    return next(s["run"] for s in steps if s.get("id") == name or name in s.get("run", ""))


# Stub commands in the shell itself, so a newly added gh command can never
# hit a remote. A real jq evaluates exactly the same conditions as in CI.
STUB = r"""
function git {
  echo "git $*" >> calls
  case "$1" in
    status) if [[ "$CASE" == patch || "$CASE" == extra ]]; then echo " M data/reference/patch_changes.json"; fi ;;
    diff) if [[ $* == *--name-only* ]]; then echo data/reference/balance_eras.json
            if [[ "$CASE" == patch ]]; then echo data/reference/patch_changes.json; fi
            if [[ "$CASE" == extra ]]; then echo data/reference/patch_changes.json; echo README.md; fi
          elif [[ "$CASE" == stale ]]; then return 1
          elif [[ "$CASE" == additive ]]; then return 1; fi ;;
    rev-parse) echo expected ;;
  esac
}
function gh {
  echo "gh $*" >> calls
  case "$1 $2" in
    'pr list') if [[ $* == *autoMergeRequest* ]]; then echo "$PULL"; fi ;;
    'pr create') echo "https://example.com/pull/5" ;;
    'pr view') echo false ;;
    'issue list') echo "$ISSUES" ;;
    'workflow run') if [[ "$CASE" == ci_failed ]]; then return 1; fi ;;
  esac
}
function python {
  echo "python $*" >> calls
  case "$*" in
    *bsdraft.collect.retrain_inputs*) echo "$PLAN" ;;
    *train.py*) if [[ $RC == 0 ]]; then echo trained > data/processed/winprob.pt; fi; return "$RC" ;;
    *patch_era*|*data.catalog*) echo "$HEADER" ;;
  esac
}
function sha256sum { :; }
"""


def run(tmp, script, case="normal", header=None, issues=(), pull=None, code=0, plan="current",
        event="schedule", rc=0):
    env = dict(PATH=os.environ["PATH"], RUNNER_TEMP=str(tmp), CASE=case, BRANCH="bot/catalog-refresh",
               HEADER=json.dumps(header), PULL=json.dumps(pull or {}), ISSUES=json.dumps(issues),
               GITHUB_OUTPUT=str(tmp / "out"), GITHUB_STEP_SUMMARY=str(tmp / "summary"),
               RC=str(code), PLAN=plan, GITHUB_EVENT_NAME=event)
    (tmp / "out").write_text("")
    (tmp / "calls").write_text("")
    if not (tmp / ".github").exists():
        (tmp / ".github").symlink_to(REPO_ROOT / ".github")   # steps source .github/scripts
    result = subprocess.run(["bash", "-eo", "pipefail", "-c", STUB+script], env=env, cwd=tmp,
                            text=True, capture_output=True)
    calls = (tmp / "calls").read_text()
    assert result.returncode == rc, (result.stdout, result.stderr, calls)
    return calls, (tmp / "out").read_text()


ERA = dict(status="propose", written=True, layout_warning=False, notes_fingerprint="old",
           source_url="https://supercell.com/", title="Test", proposed_era="2026-12-01",
           fingerprint="review", reason="Ambiguous", has_content=True)
SCRIPT = (REPO_ROOT / ".github/scripts/balance-watch.sh").read_text()


def test_effective_date_after_already_announced_notes(tmp_path):
    calls, _ = run(tmp_path, SCRIPT, header=ERA, issues=[{"body": "<!-- bs-patch:old -->"}])
    assert "gh pr create --head bot/balance-era-2026-12-01" in calls
    assert "gh workflow run ci.yml --ref bot/balance-era-2026-12-01" in calls
    assert "gh pr merge 5 --match-head-commit expected --auto" in calls
    assert "gh issue create" not in calls


def test_era_proposal_carries_its_parsed_patch_changes_and_nothing_else(tmp_path):
    calls, _ = run(tmp_path, SCRIPT, case="patch", header=ERA, issues=[{"body": "<!-- bs-patch:old -->"}])
    assert "git add -- data/reference/patch_changes.json" in calls
    assert "gh pr create --head bot/balance-era-2026-12-01" in calls
    calls, _ = run(tmp_path, SCRIPT, case="extra", header=ERA, rc=1)
    assert "git commit" not in calls and "gh pr" not in calls


@pytest.mark.parametrize("status", ["review", "unchanged", "future"])
def test_never_advance_an_unconfirmed_patch(tmp_path, status):
    calls, _ = run(tmp_path, SCRIPT, header=dict(ERA, status=status, written=False))
    assert "git " not in calls and "gh pr" not in calls
    assert "gh issue create" in calls
    assert ("--label needs-review" in calls) == (status == "review")


def test_failed_ci_dispatch_or_manual_hold_never_merges(tmp_path):
    calls, _ = run(tmp_path, SCRIPT, case="ci_failed", header=ERA, rc=1)
    assert "gh pr merge" not in calls
    for pull in (dict(state="CLOSED"), dict(state="OPEN", labels=[{"name": "needs-review"}])):
        calls, _ = run(tmp_path, SCRIPT, header=ERA, pull=pull)
        assert "gh pr merge" not in calls and "git push" not in calls


def test_unsafe_catalog_is_reported_once_without_staging(tmp_path):
    script = _step("keepwarm.yml", "catalog-watch", "bsdraft.data.catalog")
    risk = dict(changed=True, safe_to_automerge=False, title="Incomplete", fingerprint="xyz")
    calls, _ = run(tmp_path, script, header=risk)
    assert "gh issue create" in calls and "--label needs-review" in calls
    assert "git " not in calls
    calls, _ = run(tmp_path, script, header=risk, issues=[{"body": "<!-- bs-catalog:xyz -->"}])
    assert "gh issue create" not in calls and "git " not in calls
    calls, _ = run(tmp_path, script, case="additive", header=dict(risk, safe_to_automerge=True))
    assert "gh workflow run ci.yml" in calls and "gh pr merge 5 --match-head-commit" in calls


def test_pending_change_retry_and_no_duplicate_training(tmp_path):
    plan = _step("retrain-model.yml", "retrain", "plan")
    assert run(tmp_path, plan)[1] == ""
    assert run(tmp_path, plan, event="workflow_dispatch")[1] == "train=true\n"
    for reason in ("catalog", "balance", "balance,catalog"):
        assert run(tmp_path, plan, plan=reason)[1] == "train=true\n"
    fit = _step("retrain-model.yml", "retrain", "fit")
    assert run(tmp_path, fit)[1] == "ready=true\n"
    assert run(tmp_path, fit, code=75)[1] == ""
    assert not (tmp_path / "data/processed/winprob.pt").exists()
    assert run(tmp_path, fit, code=1, rc=1)[1] == ""
    publish = _step("retrain-model.yml", "retrain", "publish")
    assert "--only-model" not in run(tmp_path, publish, case="stale", rc=1)[0]
    assert "--only-model" in run(tmp_path, publish)[0]


def _release_download(tmp, asset, script):
    """Run release_download against a scripted `gh`: ``script`` runs once per attempt, with
    $N = the attempt number and $OUT = the file the real download would write."""
    dl = shlex.quote(f"{tmp}/dl")          # checkouts can live under paths with spaces
    out = shlex.quote(f"{tmp}/dl/{asset}")
    src = shlex.quote(str(REPO_ROOT / ".github/scripts/release-download.sh"))
    body = f"""
N=0
function gh {{ N=$((N+1)); OUT={out}; {script}; }}
source {src}
release_download {shlex.quote(asset)} {dl}
echo "attempts=$N"
"""
    return subprocess.run(["bash", "-eo", "pipefail", "-c", body], text=True, capture_output=True,
                          env=dict(PATH=os.environ["PATH"], RELEASE_RETRY_SECONDS="0"))


def test_release_download_retries_through_a_republish(tmp_path):
    # Missing while the crawler re-uploads, then cut off mid-stream, then whole.
    script = ('if [[ $N == 1 ]]; then echo "no assets match the file pattern" >&2; return 1; fi; '
              'printf "line\\n" | gzip > "$OUT"; '
              'if [[ $N == 2 ]]; then head -c 10 "$OUT" > "$OUT.cut"; mv "$OUT.cut" "$OUT"; fi')
    r = _release_download(tmp_path, "matches.jsonl.gz", script)
    assert r.returncode == 0, r.stderr
    assert "attempts=3" in r.stdout
    assert "truncated" in r.stdout


def test_release_download_gives_up_after_eight_attempts(tmp_path):
    r = _release_download(tmp_path, "winprob.npz", "return 1")
    assert r.returncode != 0
    assert r.stdout.count("download failed") == 8
