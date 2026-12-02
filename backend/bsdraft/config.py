"""Runtime configuration loaded from .env (API token, player tag, crawler tuning).

Importing this requires `pydantic-settings` (see backend/requirements.txt). The
pure-data reference layer deliberately does NOT import this, so it can run without
installing dependencies.
"""
from __future__ import annotations

import re
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

from bsdraft.constants import REPO_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Secrets
    brawlstars_api_token: str = ""
    player_tag: str = ""

    # Crawler tuning
    crawl_rate_limit_per_sec: float = 5.0
    crawl_seed_countries: str = "global,US,DE,KR,BR,JP"
    crawl_ranked_only: bool = True
    # Re-scan a known player once their last fetch is older than this many hours, to pick up
    # ranked games played since (the API only exposes a player's last ~25 battles). 0 disables
    # re-scanning — each player is fetched at most once.
    crawl_revisit_hours: float = 12.0

    # Cloud serving / live refresh
    # URL of the published matches dataset (GitHub Release asset, gzipped). When set, the API
    # syncs it at startup and every `refresh_seconds`, rebuilding draft stats with no restart.
    data_url: str = ""
    # URL of the published win-prob model (winprob.npz Release asset). When set, the API syncs
    # it alongside the dataset and hot-swaps the reloaded model in without a restart — so a
    # retrain (e.g. after a balance shift) rolls out live instead of waiting for a redeploy.
    model_url: str = ""
    # URL of the published precomputed current-balance-era stats (stats.json.gz Release asset).
    # When set, the API LOADS it instead of rebuilding in memory. The home machine builds +
    # publishes it; see scripts/export_stats.py. An artifact from an older era is rejected.
    # Unset = rebuild the current era locally (capped, below).
    stats_url: str = ""
    # URL of the one-off Ranked-archive stats (stats_archive.json.gz Release asset, built once at
    # home by scripts/export_archive_stats.py from the 11.5M-game archive). The API MERGES it
    # into the live stats above at load and on every hot-swap, discounted to the live recency
    # clock (stats_store.merge_stats). A missing, stale-era or invalid archive logs a warning
    # and serves live-only. Read it through `archive_url`:
    #   unset (default) -> the stats_archive.json.gz beside a GitHub-Release STATS_URL, so the
    #                      host needs no extra env var (Render did not pick one up from the
    #                      Blueprint on 2026-12-02);
    #   ""              -> off: the rollback switch (set ARCHIVE_STATS_URL="" on the host);
    #   any URL         -> that URL.
    archive_stats_url: Optional[str] = None
    # URL of the published player-rank index (rank_index.npz Release asset; the legacy
    # rank_index.json.gz also loads — the loader dispatches on content). When set, the API only
    # ever LOADS the tag->Ranked-tier lookup (~66 MB peak at 3M tags for the npz), degrading to
    # an empty index on failure — it never falls back to building the ~3M-entry dict in memory
    # (~200 MB, the 512 MB OOM). The home machine builds + publishes it (see
    # scripts/export_rank_index.py). Unset = build locally from the matches (home/dev only).
    rank_index_url: str = ""
    # URL of the published meta-drift report (meta_report.json Release asset, a few KB). When
    # set, /api/meta SERVES it instead of recomputing drift over the full match dataset (two
    # streaming passes — minutes per data change on a small cloud CPU, which times out the
    # frontend's meta banner). The crawler writes + publishes it after each cycle's meta check
    # (see scripts/collect.py). Unset = compute locally from the matches.
    meta_report_url: str = ""
    # URL of the published per-item win-rate table (itemstats.json.gz Release asset). When set,
    # /api/loadout serves DATA-DRIVEN gadget/star-power picks (single-item-owner inference over the
    # matches x ownership-profiles join) instead of the effect heuristic, falling back to the
    # heuristic per item where the sample is thin. The home machine builds + publishes it (see
    # scripts/export_itemstats.py, which needs the collected profiles). Unset = heuristic only.
    itemstats_url: str = ""
    # Home-only ownership crawl used to build itemstats.json.gz. Keep the batch bounded so the
    # hourly crawler steadily accumulates coverage instead of profiling every historical tag at once.
    itemstats_profile_limit: int = 500
    itemstats_profile_recent_days: float = 35.0
    itemstats_profile_revisit_days: float = 21.0
    refresh_seconds: int = 600  # re-sync interval in seconds (0 disables the refresh loop)
    # Comma-separated allowed CORS origins. "*" allows any (fine for the read-only meta API).
    # Lock this to your site's origin on the roster host you expose via the tunnel, e.g.
    # CORS_ORIGINS=https://brawlstars-draft-tool.pages.dev
    cors_origins: str = "*"

    # Engine tuning
    stats_halflife_days: float = 21.0  # recency half-life (days) for empirical stats; <=0 disables decay
    # Cap the fallback empirical-stats build to the most recent N matches within the current
    # balance era (0 = all current-era matches). Bounds peak RAM on small hosts. The home
    # artifact builder uses the full active era; --all-eras is an explicit research/backtest
    # override in the exporter.
    stats_max_matches: int = 60000
    # The frontend re-polls the roster so a long session picks up newly unlocked/upgraded
    # brawlers. Serve a cached roster for this many seconds so that polling (and multiple
    # tabs) don't each hit the live Supercell API. Keep it well below the poll interval so a
    # poll still refreshes. 0 disables caching (every request fetches live).
    roster_ttl_seconds: int = 90

    @property
    def archive_url(self) -> str:
        """The archive stats URL in effect (see ``archive_stats_url``): explicit value if set
        (``""`` = off), else the sibling of a GitHub-Release ``stats_url``, else off."""
        if self.archive_stats_url is not None:
            return self.archive_stats_url.strip()
        m = re.fullmatch(r"(https://github\.com/[^/]+/[^/]+/releases/download/[^/]+/)stats\.json\.gz",
                         self.stats_url.strip())
        return m.group(1) + "stats_archive.json.gz" if m else ""

    @property
    def cors_origin_list(self):
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()] or ["*"]

    @property
    def seed_countries(self):
        return [c.strip() for c in self.crawl_seed_countries.split(",") if c.strip()]

    @property
    def normalized_player_tag(self):
        """Player tag without a leading '#', uppercased (API path form)."""
        return self.player_tag.lstrip("#").strip().upper()


settings = Settings()
