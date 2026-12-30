"""Measure the per-slot Buffy effect; merge it into readiness.json.

    PYTHONPATH=backend python backend/scripts/export_buffy.py --method release --profile-since 2026-12-06
    PYTHONPATH=backend python backend/scripts/export_buffy.py --method panel

Two estimators (docs/readiness.md, "Buffy effect size"):

* ``release`` — difference-in-differences around each Buffy release, from the match log plus a
  batch of live profiles (:mod:`bsdraft.data.buffy_release`). Diluted by late buyers, so it is a
  floor on the effect.
* ``panel`` — random effects with event-time controls on the daily ownership panel
  (:mod:`bsdraft.data.buffy_build`, fed by :mod:`bsdraft.collect.buffy_panel`). Exact
  classification; supersedes ``release`` once it passes its gates.

Home-only. Writes only the ``buffie`` block of ``data/reference/readiness.json``; the power constants are
untouched. The serve path uses the block only when ``ok`` is true (every gate passed) — until then
scoring keeps the declared 0.010 prior, labelled estimated. See docs/readiness.md.

The write is gated like export_readiness.py: refused when the placebo or lead test fails or the
estimate misses the volume / |z| bars. ``--force`` writes the block for inspection, stamped
``"forced": true``, which the serve path ignores.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import datetime as dt

from bsdraft.constants import REFERENCE_DIR

DEFAULT_OUT = REFERENCE_DIR / "readiness.json"


def _line(name: str, r: dict) -> str:
    if not r.get("units"):
        return f"  {name:26s} no units"
    extra = f"  acquirers {r['movers']:,}" if "movers" in r else ""
    return (f"  {name:26s} {r['beta']*100:+.2f}pp/slot  se {r['se']*100:.2f}  z {r['z']:+.2f}  "
            f"units {r['units']:,}{extra}")


def report(b: dict) -> None:
    print(f"\nmethod {b['method']}   meta {json.dumps(b['meta'])}")
    print(_line("main", b["per_slot"]))
    for k, r in (b["per_slot"].get("by_k_owned") or {}).items():
        print(f"    owned {k}/3: mean change {r['mean_delta']*100:+.2f}pp  (weight {r['weight']:.0f})")
    if "lead" in b["per_slot"]:
        r = b["per_slot"]
        print(f"  {'lead (reported)':26s} {r['lead']*100:+.2f}pp  se {r['lead_se']*100:.2f}  "
              f"z {r['lead_z']:+.2f}")
        print(f"  {'pre-trend':26s} {r['pretrend']*100:+.2f}pp  se {r['pretrend_se']*100:.2f}  "
              f"z {r['pretrend_z']:+.2f}  -> {'PASS' if b['lead_ok'] else 'FAIL'}")
    for name, r in b["replications"].items():
        print(_line(name, r))
    plc = b["placebos"] if "placebos" in b else {"placebo": b["placebo"]}
    for name, r in plc.items():
        print(_line("PLACEBO " + name, r))
    for name, r in b.get("unit_fe", {}).items():
        print(_line("old unit FE " + name, r))
    print(f"  spread {b['spread']*100:.2f}pp  margin {b['margin']*100:.2f}pp  "
          f"shippable {b['shippable']}  ship {b['ship']}  ok {b['ok']}")


def refusals(b: dict) -> list:
    out = []
    if not b.get("placebo_ok", b.get("placebo", {}).get("ok")):
        out.append("a placebo fails: the design manufactures an effect")
    if b.get("lead_ok") is False:
        out.append("pre-trend test fails: acquirers were already trending before they bought")
    if not b["shippable"]:
        out.append("estimate misses the volume / |z| / sign bar")
    return out


def _build(method: str, visits: Path | None, profile_since: str | None,
           matches: Path | None = None, profiles: Path | None = None) -> dict:
    if method == "panel":
        from bsdraft.data.buffy_build import build
        block = build(visits)
        block["method"] = "panel_twfe"
        return block
    from bsdraft.data.buffy_release import build
    if not profile_since:
        raise SystemExit("--method release needs --profile-since YYYY-MM-DD (the profile batch)")
    since = int(dt.datetime.fromisoformat(profile_since).replace(tzinfo=dt.timezone.utc).timestamp())
    return build(since, matches=matches, profiles=profiles)


def export(out: Path = DEFAULT_OUT, method: str = "panel", visits: Path | None = None,
           profile_since: str | None = None, dry_run: bool = False, force: bool = False,
           matches: Path | None = None, profiles: Path | None = None) -> int:
    block = _build(method, visits, profile_since, matches, profiles)
    report(block)
    why = refusals(block)
    if why:
        print("REFUSING to write:", file=sys.stderr)
        for r in why:
            print(f"  - {r}", file=sys.stderr)
        if not force:
            return 1
        block["forced"] = True
        block["refusals"] = why
    if dry_run:
        print("--dry-run: nothing written")
        return 0
    doc = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    prev = doc.get("buffie") or {}
    if (method == "release" and prev.get("method") == "panel_twfe" and prev.get("ok")
            and not force):
        print("REFUSING: a gated panel measurement is already shipped; the release estimate is "
              "a diluted floor and must not replace it", file=sys.stderr)
        return 1
    doc["buffie"] = block
    out.write_text(json.dumps(doc, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(f"wrote buffie block ({block['method']}) -> {out}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure the Buffy effect; merge into readiness.json.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--method", choices=("panel", "release"), default="panel")
    ap.add_argument("--visits", type=Path, default=None, help="panel visits (method panel)")
    ap.add_argument("--profile-since", default=None,
                    help="UTC date of the profile batch to use (method release)")
    ap.add_argument("--matches", type=Path, default=None, help="match log (method release)")
    ap.add_argument("--profiles", type=Path, default=None, help="profiles.jsonl (method release)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    raise SystemExit(export(args.out, args.method, args.visits, args.profile_since,
                            args.dry_run, args.force, args.matches, args.profiles))


if __name__ == "__main__":
    main()
