"""Local, pseudonymous inventory history from the daily panel's existing requests.

Each gzip member is a complete JSON line for one visit. These records contain
ownership, never an observation of which item was equipped.
"""
from __future__ import annotations

import gzip
import hmac
import json
import os
import secrets
import zlib
from pathlib import Path
from typing import BinaryIO


def positive(x) -> int | None:
    return x if type(x) is int and x > 0 else None


def _ids(items) -> list[int] | None:
    """A partial list must never look like a constrained inventory."""
    if not isinstance(items, list):
        return None
    ids = set()
    for item in items:
        i = positive(item.get("id")) if isinstance(item, dict) else None
        if i is None or i in ids:
            return None
        ids.add(i)
    return sorted(ids)


def _buffies(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out = {}
    for key, alias in (("gadget", "gadget"), ("star_power", "starPower"),
                       ("hypercharge", "hyperCharge")):
        value = raw.get(alias, raw.get(key))
        if type(value) is bool and raw.get(key, value) is value:
            out[key] = value
    return out


def ownership(player: dict) -> dict:
    """Keep all IDs, including unknown gears. Null and [] have different meanings."""
    result = {}
    seen = set()
    for b in player.get("brawlers") or []:
        if not isinstance(b, dict) or not positive(b.get("id")):
            continue
        bid = str(b["id"])
        if bid in seen:
            result.pop(bid, None)  # ambiguous brawler, even if later repeated again
            continue
        seen.add(bid)
        hc = _ids(b.get("hyperCharges"))
        result[bid] = {
            "power": positive(b.get("power")),
            "gd": _ids(b.get("gadgets")),
            "sp": _ids(b.get("starPowers")),
            "gr": _ids(b.get("gears")),
            "hc": None if hc is None else bool(hc),
            "bf": _buffies(b.get("buffies")),
        }
    return result


def _load_key(path: Path) -> bytes:
    """The panel lock serializes creation. Never silently re-key existing history."""
    key = path.parent / ".inventory-key"
    if not key.exists() and not (path.exists() and path.stat().st_size):
        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(secrets.token_bytes(32))
    data = key.read_bytes()
    if len(data) != 32:
        raise ValueError("invalid panel inventory key")
    return data


def _repair_incomplete_tail(f: BinaryIO) -> None:
    """Only discard a final interrupted gzip member. CRC errors fail closed.

    Stream one pass at startup under the panel lock. Each decompressed member
    is discarded immediately, avoiding a full history in RAM.
    """
    f.seek(0)
    while chunk := f.read(65536):
        start = f.tell() - len(chunk)
        decoder = zlib.decompressobj(31)
        while True:
            decoder.decompress(chunk)
            if decoder.eof:
                f.seek(-len(decoder.unused_data), os.SEEK_CUR)
                break
            chunk = f.read(65536)
            if not chunk:
                f.truncate(start)
                print("removed interrupted final panel inventory record", flush=True)
                return


class InventoryWriter:
    """One writer for a pass, protected by the existing panel lock."""

    def __init__(self, path: Path):
        self.key = _load_key(path)
        self.file = open(path, "a+b", opener=lambda name, flags: os.open(name, flags, 0o600))
        try:
            _repair_incomplete_tail(self.file)
        except Exception:
            self.file.close()
            raise

    def append(self, visit: dict, items: dict, games: list) -> None:
        tag = hmac.digest(self.key, visit["tag"].encode(), "sha256")[:16].hex()
        row = {"schema": 1, "tag": tag, "ts": visit["ts"], "b": items,
               "games": games}
        line = json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
        member = gzip.compress(line.encode(), compresslevel=4, mtime=0)
        self.file.write(member)
        self.file.flush()

    def close(self) -> None:
        self.file.close()
