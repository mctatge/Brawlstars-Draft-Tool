# Session protocol — how-to

`CLAUDE.md` holds the rules; this file is how to follow them. Mitch directs and approves. Agents
run git, open and merge PRs, and never hand him a command to run.

## Start: your own worktree, never the home folder

`~/Projects/Brawl Draft` is the running copy. launchd runs these services from it. A running
service keeps the code it has loaded; a restart loads whatever the home folder holds at that moment.

| Service (`com.bsdraft.*`) | Runs | Sees new code |
| --- | --- | --- |
| `api` | Roster API (`bsdraft.api.main`, port 8000) behind `roster.brawldraft.com` | After a restart |
| `crawler` | `backend/scripts/collect.py --loop`: hourly collection and artifact publishing | After a restart |
| `watchdog` | `backend/scripts/watchdog.py`, a fresh run every 10 minutes | On its next run |
| `tunnel` | `cloudflared` reading `deploy/cloudflared.yml` | After a restart |

So never build, commit, stash, reset or switch branches there: an unsaved edit in the home folder
ends up in a live service at its next restart or run. The home folder is only for running these services
and for `git pull --ff-only` (see "After merging"). Start every task in its own worktree from a
fresh `origin/main`:

```bash
cd "$HOME/Projects/Brawl Draft"
git fetch origin
git worktree add -b <branch> ".claude/worktrees/<task>" origin/main
```

`.claude/worktrees/`, `.venv/`, `.env` and `.claude/launch.json` are gitignored, so a fresh
worktree has none of them. Before editing, check `git worktree list` and `gh pr list`. If another
session covers the same files, say so first.

## During

Commit as you go. Stage only the files you changed, by name; never use `git add -A` or `git add .`.
Never commit `.env`, keys or anything under `data/raw/`.

## Merging deploys brawldraft.com

`main` accepts only pull requests whose `backend` and `frontend` checks pass. The branch must be up
to date with `main` and every review conversation resolved, and admins get no bypass. A merge
redeploys the Render API and the Cloudflare frontend in about 2 to 5 minutes.

1. Push and open the PR yourself (`gh pr create`), with a plain-words title.
2. **Changes players can see** (the board, picks, wording, anything brawldraft.com shows): try it in
   the preview first. Cloudflare comments a preview link on every PR (a
   `*.brawlstars-draft-tool.pages.dev` address). The preview runs the PR's frontend against the
   live API, so a backend change does not appear there, and roster features stay off because the
   roster API answers only the live site's addresses. Try those locally with the `backend-local` +
   `frontend-local-api` pair in [docs/dev-commands.md](../../docs/dev-commands.md), or name them as
   what you could not check. Send Mitch the preview link, name the one thing you could not check,
   and offer no merge until he has tried it.
3. **One go-ahead per merge.** Ask for it on this PR. A yes never carries over to the next PR.
4. **Merge it yourself** once `backend` and `frontend` are green and nothing is still running (no
   pending check, no review in progress): `gh pr merge <n> --squash`, the repo's habit. Never merge
   through a failure, around branch protection or by pushing to `main`, and never force-push
   `main`. If `main` moves, update the branch and wait for the checks again.

## After merging

1. Wait for the deploy, then check it yourself: the change on https://brawldraft.com, and
   https://bsdraft-api.onrender.com/api/health for a backend change.
2. Say whether a home service needs a restart to pick up the change, and which one (see the table
   above). Frontend-only, docs-only and workflow-only changes need none; for anything else, check
   whether a service loads the changed file. A service sees the change only once the home folder
   holds it. If the home folder has unsaved edits, say so and do not restart: a restart would load
   them too. Otherwise, on Mitch's yes, fast-forward the home folder (`git pull --ff-only`), then
   run `launchctl kickstart -k gui/$UID/com.bsdraft.<service>`. A plist change needs `bootout` +
   `bootstrap` instead, and the crawler has its own safe-restart steps (the "Before activating
   collector changes" paragraph in [docs/deployment-topology.md](../../docs/deployment-topology.md)).

## Before stopping

Push your branch (`git push -u origin <branch>`), because nothing may exist only on this Mac. End
with three plain lines: what is live, what is pushed but not merged (with its PR link), and what
is left.

## Explaining a PR

When a PR comes up, explain it in plain words, for example:

> A PR is the one door into the live site. GitHub runs the backend and frontend tests on it, and
> Cloudflare builds a preview copy you can try. Merging it is what puts the change live. Even with
> one developer, it keeps each agent's change separate and tested before players see it.
