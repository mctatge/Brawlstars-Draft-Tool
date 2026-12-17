"""Measure what an empty gear slot costs; merge it into readiness.json.

    PYTHONPATH=backend python backend/scripts/export_gear.py [--dry-run]

Reads the daily Buffy panel's inventory history (:mod:`bsdraft.data.gear_build`): owned Power 11
copies with zero gears against the same players' copies with both slots filled. Home-only. Writes
only the ``gear`` block of ``data/reference/readiness.json``; every other block is untouched. The
serve path uses the block only when ``ok`` is true — otherwise scoring keeps the declared
``MISSING_GEAR_SLOT`` prior, labelled estimated. See docs/readiness.md, "Gear slots".

Refused when the placebo fails or the estimate misses the strata / |z| / sign bar. ``--force``
writes the block for inspection, stamped ``"forced": true``, which the serve path ignores.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bsdraft.constants import REFERENCE_DIR

DEFAULT_OUT = REFERENCE_DIR / "readiness.json"


def _line(name: str, r: dict) -> str:
    if not r.get("n_strata"):
        return f"  {name:10s} no paired strata"
    return (f"  {name:10s} RD {r['rd']*100:+.2f}pp  se {r['se']*100:.2f}  z {r['z']:+.2f}  "
            f"strata {r['n_strata']:,}  n_t {r['n_treated']:,.0f}  n_c {r['n_control']:,.0f}")


def report(b: dict) -> None:
    print(f"\n{b['contrast']}   meta {json.dumps(b.get('meta', {}))}")
    print(f"  games by arm {b['games']}")
    print(_line("no gears", b["no_gears"]))
    print(_line("one gear", b["one_gear"]))
    print(_line("placebo", b["placebo"]) + f"   -> {'PASS' if b['placebo']['ok'] else 'FAIL'}")
    print(f"  shippable {b['shippable']}  two-slot {b['ship_total']:.3f}  per slot {b['ship']:.4f}"
          f"  ok {b['ok']}")


def refusals(b: dict) -> list:
    out = []
    if not b["placebo"]["ok"]:
        out.append("placebo fails: the design manufactures an effect")
    if not b["shippable"]:
        out.append("estimate misses the strata / |z| / sign bar")
    return out


def export(out: Path = DEFAULT_OUT, inventory: Path | None = None, dry_run: bool = False,
           force: bool = False) -> int:
    from bsdraft.data.gear_build import build
    block = build(inventory)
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
    doc["gear"] = block
    out.write_text(json.dumps(doc, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(f"wrote gear block -> {out}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure the empty-gear-slot cost; merge into readiness.json.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--inventory", type=Path, default=None, help="panel inventory.jsonl.gz")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    raise SystemExit(export(args.out, args.inventory, args.dry_run, args.force))


if __name__ == "__main__":
    main()
