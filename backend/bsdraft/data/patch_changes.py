"""Numeric balance changes per balance era, and the per-brawler shift they predict.

After a balance-era bump the live API used to drop the previous era's model and score from thin
new-era stats until a retrain passed its gate. ``data/reference/patch_changes.json`` lists the
numeric changes that era brought in: main-attack damage, max health and reload time, by brawler.
With an entry present, :class:`bsdraft.models.serve.WinProbModel` keeps serving the immediately
previous era's model and shifts each changed brawler's team logit by its predicted change.

The prediction is a smooth power index, measured on 37 changes from the Jun–Nov 2026 patches:

    x_b      = sum over the brawler's changes of  ln(new/old)  (damage, health)
                                                  ln(old/new)  (reload time: shorter is stronger)
    shift_b  = clip(POWER_SLOPE * x_b, -SHIFT_CAP, +SHIFT_CAP)            (win-rate fraction)
    offset_b = logit(0.5 + shift_b)                                         (added per team)

``POWER_SLOPE`` is the slope fitted on the first 23 changes and then frozen; it beat "no change" on
14 changes it had never seen, and on 3.36M post-patch games the patch-adjusted previous-era model
beat both today's stats-only scoring and the unadjusted model. Shots-to-kill breakpoints added
nothing. It tends to under-predict big same-direction packages (it reads only these three stats),
which is the safe direction for a prior. See research_notes/Breakpoint backtest/.

Pure stdlib — the reference layer must import without third-party packages.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bsdraft.constants import REPO_ROOT
from bsdraft.data import reference as R
from bsdraft.data.balance_eras import current_balance_era, load_balance_eras

MANIFEST_PATH = REPO_ROOT / "data" / "reference" / "patch_changes.json"

POWER_SLOPE = 0.17451   # win-rate fraction per unit log power change (frozen; see module doc)
SHIFT_CAP = 0.05        # no single brawler moves more than 5 win-rate points
STATS = ("damage", "health", "reload")


@dataclass(frozen=True)
class StatChange:
    brawler_id: int
    stat: str            # one of STATS; reload is the time between shots, in ms
    old: float
    new: float
    patch: str = ""      # UTC day the change went live, for the record


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _ids_by_name() -> Dict[str, int]:
    return {_norm(b.name): b.id for b in R.load_brawlers()}


def load(path: Optional[Path] = None) -> Dict[str, List[StatChange]]:
    """``{era_id: [StatChange, ...]}``. Raises ``ValueError`` on anything malformed: a bad entry
    must fail loudly in tests and CI, never silently shift a live score."""
    path = path or MANIFEST_PATH
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("version") != 1:
        raise ValueError("patch_changes.json: unsupported version")
    known = {b.id for b in R.load_brawlers()}
    out: Dict[str, List[StatChange]] = {}
    for era_id, entry in (raw.get("eras") or {}).items():
        changes: List[StatChange] = []
        for c in entry.get("changes") or []:
            bid, stat = int(c["brawler_id"]), str(c["stat"])
            old, new = float(c["from"]), float(c["to"])
            if bid not in known:
                raise ValueError(f"patch_changes.json: unknown brawler id {bid} in era {era_id}")
            if stat not in STATS:
                raise ValueError(f"patch_changes.json: unknown stat {stat!r} in era {era_id}")
            if not (old > 0 and new > 0 and math.isfinite(old) and math.isfinite(new)):
                raise ValueError(f"patch_changes.json: non-positive value for {bid} in era {era_id}")
            changes.append(StatChange(bid, stat, old, new, str(c.get("patch") or "")))
        out[str(era_id)] = changes
    return out


def power_index(changes: List[StatChange]) -> Dict[int, float]:
    """Signed log power change per brawler (+ = stronger)."""
    x: Dict[int, float] = {}
    for c in changes:
        step = math.log(c.old / c.new) if c.stat == "reload" else math.log(c.new / c.old)
        x[c.brawler_id] = x.get(c.brawler_id, 0.0) + step
    return x


def win_rate_shift(x: float) -> float:
    """Predicted win-rate change (fraction, e.g. 0.02 = +2 points) for a power index ``x``."""
    return max(-SHIFT_CAP, min(SHIFT_CAP, POWER_SLOPE * x))


def logit_offset(x: float) -> float:
    """Per-team logit term for one brawler: ``logit(0.5 + shift)``."""
    s = win_rate_shift(x)
    return math.log((0.5 + s) / (0.5 - s))


def offsets_for(model_era_id: str, model_start_ts: int, *, path: Optional[Path] = None,
                eras_path: Optional[Path] = None) -> Optional[Tuple[str, Dict[int, float]]]:
    """``(current_era_id, {brawler_id: logit offset})`` when a model trained on exactly the era
    before the current one may be served with patch offsets; ``None`` otherwise.

    Requires a reviewed entry for the current era (an empty change list is a valid, reviewed
    "no numeric changes"). A model two or more eras old, a custom-window model, or a legacy
    model without provenance never qualifies: the offsets only cover one transition."""
    era = current_balance_era(eras_path)
    if era is None:
        return None
    eras = load_balance_eras(eras_path)
    i = next((k for k, e in enumerate(eras) if e.id == era.id), None)
    if not i:
        return None
    prev = eras[i - 1]
    if model_era_id != prev.id or int(model_start_ts) != prev.start_ts:
        return None
    entries = load(path)
    if era.id not in entries:
        return None
    return era.id, {b: logit_offset(x) for b, x in power_index(entries[era.id]).items() if x}


# --- parsing release-note bullets ---------------------------------------------------------------
# Only the three stats the index reads, in the phrasings Supercell has used in 2026. Anything with
# a qualifier ("last shot", "Super", "scaling", "fire punch", a gadget) is deliberately NOT matched:
# a missed change leaves that brawler unshifted (the old model's view), a misread one would mislead.
_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_ARROW = r"\s*(?:to|→|➡️|➡|->|>)\s*"
_VERB = r"(?:increased|decreased|reduced|raised|lowered|changed)"
_STAT_LINE = [
    ("health", re.compile(rf"^health {_VERB}(?: from)? {_NUM}{_ARROW}{_NUM}\.?$", re.I)),
    ("damage", re.compile(
        rf"^main attack\s*[-:–]?\s*(?:max(?:imum)?\.? )?damage {_VERB}(?: from)? {_NUM}{_ARROW}{_NUM}\.?$",
        re.I)),
    ("reload", re.compile(
        rf"^(?:main attack\s*[-:–]?\s*)?reload(?: speed| time)? {_VERB}(?: from)? {_NUM}{_ARROW}{_NUM}\.?$",
        re.I)),
]


def parse_stat_line(text: str) -> Optional[Tuple[str, float, float]]:
    """``(stat, old, new)`` for one bullet such as "Health increased from 5,200 to 5,500.";
    ``None`` for anything else."""
    line = re.sub(r"\s+", " ", text.strip().lstrip("•-*– ").strip())
    for stat, pat in _STAT_LINE:
        m = pat.match(line)
        if m:
            old, new = (float(v.replace(",", "")) for v in m.groups())
            # A halving/doubling is a rework or a misread, not a tuning step: leave it out.
            if old > 0 and new > 0 and old != new and 0.5 <= new / old <= 2.0:
                return stat, old, new
    return None


def changes_from_lines(lines, patch: str = "") -> List[dict]:
    """Walk one balance section: a line that is just a catalog brawler's name (optionally followed
    by " - Buff" or similar) starts that brawler's bullets; each bullet :func:`parse_stat_line`
    reads becomes a change; any other heading ends the brawler. ``lines`` holds strings or
    ``(text, is_heading)`` pairs. Output holds catalog ids and numbers only — never article text."""
    ids = _ids_by_name()
    out: List[dict] = []
    current: Optional[int] = None
    for item in lines:
        text, heading = (item if isinstance(item, tuple) else (item, False))
        parsed = parse_stat_line(text)
        if parsed is not None:
            if current is not None:
                stat, old, new = parsed
                out.append({"brawler_id": current, "stat": stat, "from": old, "to": new,
                            "patch": patch})
            continue
        head = re.split(r"\s[-–—:]\s", text.strip().lstrip("•-* "), maxsplit=1)[0]
        key = _norm(head)
        if key in ids:
            current = ids[key]
        elif heading or (len(text.split()) <= 3 and not re.search(r"\d", text)):
            # Another heading, or a short name-like line we can't resolve (a typo such as
            # "Grey"): end the brawler, so its bullets are never credited to the one before.
            current = None
    return out
