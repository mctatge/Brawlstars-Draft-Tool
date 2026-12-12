"""Offline release-date and append guards. Only temporary manifests are written."""

from datetime import date
import json
from pathlib import Path
import sys

import pytest

from bsdraft.collect import patch_era as era
from bsdraft.data.balance_eras import current_balance_era, load_balance_eras

TODAY = date(2026, 12, 12)
URL = "https://supercell.com/brawlstars/en/blog/game-updates/release-notes-december-2026/"
TITLE = "Release Notes December 2026"
FIXTURES = Path(__file__).parent / "fixtures" / "patchnotes"


def _html(**props):
    data = json.dumps({"props": {"pageProps": props}})
    return '<script id="__NEXT_DATA__" type="application/json">' + data + "</script>"


def article(*blocks, title=TITLE, published="2026-12-12"):
    return _html(title=title, publishDate=published, bodyCollection=list(blocks))


def block(title, *lines):
    content = []
    for value in lines:
        kind = "heading-3" if value.startswith("#") else "paragraph"
        marks = [{"type": "underline"}] if value == "Piper" else []
        content.append(
            dict(
                nodeType=kind, content=[dict(nodeType="text", value=value.lstrip("#"), marks=marks)]
            )
        )
    return dict(
        __typename="TextBlock",
        title=title,
        text={"json": {"nodeType": "document", "content": content}},
    )


def adjustment(header, *extra):
    return block(
        header, *extra, "⚖️ BALANCE CHANGES ⚖️", "Piper", "Health increased from 2500 to 2800"
    )


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "balance_eras.json"
    day = "2026-11-11"
    path.write_text(
        json.dumps(
            dict(
                version=1,
                current_era=day,
                eras=[dict(id=day, effective_from=day + "T00:00:00Z", note="Preserve this note.")],
            )
        )
    )
    return path


def inspect(manifest, *blocks, today=TODAY, title=TITLE, url=URL):
    return era.propose(article(*blocks, title=title), url, today=today, manifest=manifest)


def test_dated_rollouts_are_sorted_deduplicated_and_never_premature(manifest):
    result = inspect(
        manifest,
        adjustment("Maintenance - December 11th"),
        adjustment("Hotfix - 9 December 2026"),
        adjustment("Balance Changes - 2026-12-09"),
        adjustment("Maintenance - January 3"),
    )
    assert result["status"] == "propose"
    assert result["dates"] == ["2026-12-09", "2026-12-11"]
    assert result["proposed_era"] == "2026-12-11"
    assert result["future_dates"] == ["2027-01-03"]
    assert result["written"] is False
    assert current_balance_era(manifest).id == "2026-11-11"


def test_announcement_waits_for_the_explicit_effective_day(manifest):
    section = adjustment("Balance Changes", "These changes will go live on January 3rd, 2027.")
    before = inspect(manifest, section)
    assert before["status"] == "future" and before["dates"] == []
    on_day = inspect(manifest, section, today=date(2027, 1, 3))
    assert on_day["dates"] == ["2027-01-03"]
    assert on_day["fingerprint"] != before["fingerprint"]


@pytest.mark.parametrize(
    "header",
    [
        "Balance Changes",
        "Maintenance",
        "Maintenance - 12/10",
        "Maintenance - Dec 33",
        "Maintenance - December 2nd or 3rd",
        "Maintenance - March 3",
        "Maintenance - Dec 11st",
        "Balance Changes - upcoming",
        "Hotfix - December 2026",
        "Maintenance - Dec 11, 2027",
        "Upcoming Balance Changes - December 11",
    ],
)
def test_publication_date_does_not_resolve_ambiguous_or_absent_rollouts(manifest, header):
    result = inspect(manifest, adjustment(header))
    assert result["status"] == "review" and not result["dates"]


@pytest.mark.parametrize(
    "line",
    [
        "Effective December 10",
        "Effective date: Dec 10",
        "The changes take effect on December 10.",
        "These changes are postponed.",
        "Preview",
        "Expected on Dec 10",
        "We will deploy these updates December 10.",
        "Players receive the changes on 2026-12-10.",
        "These adjustments arrive on 12/10.",
    ],
)
def test_conflicts_block_even_a_different_clear_section(manifest, line):
    result = inspect(
        manifest,
        adjustment("Maintenance - December 9", line),
        adjustment("Maintenance - December 8"),
    )
    assert result["status"] == "review" and result["proposed_era"] is None


def test_no_guessing_year_from_the_clock_or_a_mismatched_slug(manifest):
    assert (
        inspect(manifest, adjustment("Maintenance - December 1"), title="Release Notes")["status"]
        == "review"
    )
    result = inspect(
        manifest, adjustment("Maintenance - December 1"), title="Release Notes December 2025"
    )
    assert result["status"] == "review"
    old = inspect(
        manifest,
        adjustment("Maintenance - December 1"),
        title="Release Notes December 2025",
        url=URL.replace("2026", "2025"),
    )
    assert old["status"] == "unchanged"


@pytest.mark.parametrize(
    "lines",
    [
        ("Bug fixes", "Piper", "Health increased by 150 due to a bug"),
        ("Balance Changes", "Piper", "Takes 100 damage from each cloud"),
        ("Balance Changes", "8-Bit", "Health increased"),
        ("NanoPower Balance Changes", "Piper - Buff", "Health increased by 100"),
        ("Balance Changes", "Piper", "Gadget cooldown decreased from 18 to 16"),
        ("Balance Changes", "Piper", "Gadget", "Cooldown decreased from 18 to 16"),
        ("Balance Changes", "Piper Gadget", "Cooldown decreased from 18 to 16"),
        ("Balance Changes", "Piper", "#Other changes", "Health increased from 2500 to 2800"),
        ("Balance Changes", "Piper", "BUG FIXES", "Health increased by 150"),
        ("NanoPower Balance Changes", "BUFFS", "Piper", "Health increased by 100"),
        ("Balance Changes", "Unknown character", "Health increased by 100"),
        ("Fixed an issue with a Gadget", "Piper", "Health increased from 2500 to 2800"),
    ],
)
def test_no_inheritance_across_unrelated_content(manifest, lines):
    result = inspect(manifest, block("Maintenance - December 11", *lines))
    assert result["status"] == "unchanged"


def test_no_date_inheritance_across_blocks(manifest):
    result = inspect(
        manifest, block("Maintenance - December 11", "Bug fixes"), adjustment("Balance Changes")
    )
    assert result["status"] == "review"


def test_no_date_inheritance_from_another_part_of_the_body(manifest):
    result = inspect(
        manifest,
        block(
            "Balance Changes",
            "Piper",
            "Health increased from 100 to 120",
            "#Skins",
            "Effective December 10",
        ),
    )
    assert result["status"] == "review"


def test_layout_warning_blocks_even_a_credible_hotfix(manifest):
    result = inspect(
        manifest, block("NEW Brawlers", "Unknown format"), adjustment("Maintenance - December 11")
    )
    assert result["layout_warning"] and result["status"] == "review"


@pytest.mark.parametrize(
    "month,expected",
    [
        ("june", ["2026-07-08"]),  # August 4 changed NanoPower only.
        ("february", ["2026-03-19", "2026-03-30"]),  # March 4 was only bug fixes.
    ],
)
def test_prior_living_pages(manifest, month, expected):
    manifest.write_text(manifest.read_text().replace("2026-11-11", "2026-01-01"))
    body = (FIXTURES / f"release_notes_{month}_2026.html").read_text()
    url = URL.replace("december", month).replace("game-updates", "release-notes")
    assert era.propose(body, url, today=TODAY, manifest=manifest)["dates"] == expected


@pytest.mark.parametrize(
    "url",
    [
        URL.replace("https", "http"),
        URL.replace("supercell.com", "sub.supercell.com"),
        URL.replace("supercell.com", "supercell.com@example.org"),
        URL + "?q=oops",
        URL + "#other",
        URL + "\n::error::",
        URL + "../other",
    ],
)
def test_untrusted_article_is_not_used(manifest, url):
    with pytest.raises(ValueError, match="Untrusted"):
        inspect(manifest, adjustment("Maintenance - Dec 10"), url=url)


def test_all_redirects_are_restricted_to_the_same_https_resource(monkeypatch):
    def fake_fetch(url, *, allowed_url):
        assert allowed_url(url.rstrip("/"))
        assert not allowed_url(url.replace("https://", "http://"))
        assert not allowed_url(url.replace("december", "july"))
        assert not allowed_url(url.replace("supercell.com", "elsewhere.example"))
        return "ok"

    monkeypatch.setattr(era.notes, "_fetch", fake_fetch)
    assert era._fetch(URL) == "ok"


def test_clean_append_preserves_prior_entries_and_is_idempotent(manifest, monkeypatch):
    original = manifest.read_bytes()
    info = inspect(manifest, adjustment("Maintenance - Dec 11"), adjustment("Maintenance - Dec 10"))
    monkeypatch.setattr(era.subprocess, "check_output", lambda cmd: b"")
    era._write(info, manifest, original, manifest.parent)
    assert info["written"] is True
    updated = json.loads(manifest.read_text())
    assert updated["eras"][0] == json.loads(original)["eras"][0]
    assert len(load_balance_eras(manifest)) == 3
    assert current_balance_era(manifest).id == "2026-12-11"
    assert updated["eras"][-1]["effective_from"] == "2026-12-11T00:00:00Z"
    assert inspect(manifest, adjustment("Maintenance - Dec 11"))["status"] == "unchanged"


def test_dirty_or_changed_checkout_is_rejected(manifest, monkeypatch):
    original = manifest.read_bytes()
    info = inspect(manifest, adjustment("Maintenance - Dec 11"))
    for git_status, previous in [(b" M other", original), (b"", b"stale")]:
        monkeypatch.setattr(era.subprocess, "check_output", lambda cmd: git_status)
        with pytest.raises(ValueError, match="clean"):
            era._write(info, manifest, previous, manifest.parent)
    assert manifest.read_bytes() == original and not info["written"]


def test_never_adjust_manually_conflicting_eras(manifest):
    manifest.write_text(manifest.read_text().replace("11-11T", "11-10T"))
    result = inspect(manifest, adjustment("Maintenance - Dec 11"))
    assert result["status"] == "review" and not result["dates"]


def test_one_fetch_pair_for_issue_and_era(manifest, monkeypatch, capsys, tmp_path):
    calls = []
    html = article(adjustment("Maintenance - December 10"))

    def fetch(url):
        calls.append(url)
        if url == era.notes.BLOG_INDEX_URL:
            return _html(articles=[dict(linkUrl=URL, title=TITLE, publishDate="2026-12-12")])
        assert url == URL
        return html

    monkeypatch.setattr(era, "_fetch", fetch)
    monkeypatch.setattr(era, "MANIFEST_PATH", manifest)
    target = tmp_path / "issue.md"
    monkeypatch.setattr(sys, "argv", ["patch_era", "--issue-body", str(target)])
    era.main()
    result = capsys.readouterr().out.splitlines()
    assert len(result) == 1 and calls == [era.notes.BLOG_INDEX_URL, URL]
    header = json.loads(result[0])
    parsed = era.notes.parse_release_notes(html, URL)
    assert header["notes_fingerprint"] == parsed.fingerprint
    assert target.read_text() == era.notes.render_issue(parsed)[1]
    assert not header["written"] and current_balance_era(manifest).id == "2026-11-11"


def test_issue_text_cannot_supply_manifest_fields(manifest, monkeypatch):
    text = "External text $(standalone) ::warning:: extra"
    section = adjustment("Maintenance - December 10", text)
    result = inspect(manifest, section)
    assert result["status"] == "propose" and text not in json.dumps(result)
    monkeypatch.setattr(era.subprocess, "check_output", lambda cmd: b"")
    era._write(result, manifest, manifest.read_bytes(), manifest.parent)
    assert text not in manifest.read_text()


def test_future_or_review_never_writes(manifest):
    original = manifest.read_bytes()
    for header in ("Maintenance", "Maintenance - December 29"):
        result = inspect(manifest, adjustment(header))
        era._write(result, manifest, original, manifest.parent)
        assert original == manifest.read_bytes()
