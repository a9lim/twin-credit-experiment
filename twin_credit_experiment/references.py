"""Pull markdown copies of an experiment's references.

The experiment lists its load-bearing papers in ``references/refs.yaml``
(committed); this tool fetches each one's HTML rendering and converts it to
markdown beside the manifest (gitignored — re-fetch, don't commit).

Run from the repository root::

    python -m twin_credit_experiment.references [--force] [SLUG-OR-ID ...]

Manifest format::

    references:
      - arxiv: "2604.22709"
        slug: ramji2026-thinking-without-words   # optional; derived if absent
        note: The substrate — Abstract-CoT itself.
      - url: https://transformer-circuits.pub/2024/crosscoders/index.html
        slug: anthropic2024-crosscoders          # required for url entries
        note: Original crosscoder writeup.

arXiv entries resolve metadata through the export API, then try the arXiv
HTML rendering and fall back to ar5iv. Requires pandoc on PATH
(``brew install pandoc`` / ``apt install pandoc``).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import html as _html
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree.ElementTree import Element

import requests
import yaml
from defusedxml import ElementTree as ET

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
USER_AGENT = "twin-credit-experiment-references/0.1 (mailto:mx@a9l.im)"
FETCH_DELAY_S = 3.0

PANDOC_ARGS = [
    "pandoc",
    "--from=html",
    "--to=gfm+tex_math_dollars-raw_html",
    "--wrap=none",
]


@dataclass
class Ref:
    slug: str | None
    note: str | None
    arxiv: str | None = None
    url: str | None = None
    # filled from the arXiv API
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    version: str | None = None

    def matches(self, key: str) -> bool:
        return key in {self.slug, self.arxiv}


def get_with_retries(
    url: str, *, params: dict | None = None, tries: int = 4
) -> requests.Response | None:
    """GET with backoff on 5xx/connection errors (arXiv 503s transiently).

    Returns None when every attempt failed at the connection level.
    """
    resp = None
    for attempt in range(tries):
        delay = 5 * (attempt + 1)
        try:
            resp = requests.get(
                url, params=params, headers={"User-Agent": USER_AGENT}, timeout=120
            )
            if resp.status_code < 500 and resp.status_code != 429:
                return resp
            reason: object = resp.status_code
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After", "")
                delay = int(retry_after) if retry_after.isdigit() else 30 * (attempt + 1)
        except requests.RequestException as exc:
            reason = exc
        if attempt < tries - 1:
            print(f"  .. {url}: {reason}, retrying in {delay}s", file=sys.stderr)
            time.sleep(delay)
    return resp


def load_manifest(path: Path) -> list[Ref]:
    raw = yaml.safe_load(path.read_text())
    refs = []
    for entry in raw.get("references", []):
        ref = Ref(
            slug=entry.get("slug"),
            note=entry.get("note"),
            arxiv=str(entry["arxiv"]) if "arxiv" in entry else None,
            url=entry.get("url"),
        )
        if not ref.arxiv and not ref.url:
            raise ValueError(f"manifest entry needs 'arxiv' or 'url': {entry}")
        if ref.url and not ref.arxiv and not ref.slug:
            raise ValueError(f"url entries need an explicit 'slug': {entry}")
        refs.append(ref)
    return refs


def fetch_arxiv_metadata(refs: list[Ref]) -> None:
    """Fill title/authors/year/version for all arXiv refs.

    One export-API call for the lot; the export host 503/429s in bad weather,
    so any ref left unfilled falls back to its arxiv.org /abs page meta tags.
    """
    ids = [r.arxiv for r in refs if r.arxiv]
    if not ids:
        return
    by_id: dict[str, Element] = {}
    resp = get_with_retries(
        ARXIV_API, params={"id_list": ",".join(ids), "max_results": len(ids)}, tries=2
    )
    if resp is not None and resp.ok:
        for entry in ET.fromstring(resp.text).findall(f"{ATOM}entry"):
            id_text = entry.findtext(f"{ATOM}id") or ""
            m = re.search(r"abs/([^v]+)(v\d+)?", id_text)
            if m:
                by_id[m.group(1)] = entry
    else:
        print("  .. export API unavailable, using /abs page metadata", file=sys.stderr)
    for ref in refs:
        if not ref.arxiv:
            continue
        entry = by_id.get(ref.arxiv)
        if entry is not None:
            ref.title = re.sub(r"\s+", " ", entry.findtext(f"{ATOM}title") or "").strip()
            ref.authors = [
                (a.findtext(f"{ATOM}name") or "").strip()
                for a in entry.findall(f"{ATOM}author")
            ]
            published = entry.findtext(f"{ATOM}published") or ""
            ref.year = int(published[:4]) if published[:4].isdigit() else None
            id_text = entry.findtext(f"{ATOM}id") or ""
            m = re.search(r"(v\d+)$", id_text)
            ref.version = m.group(1) if m else ""
        else:
            fetch_abs_metadata(ref)
            time.sleep(FETCH_DELAY_S)
        if not ref.slug:
            ref.slug = derive_slug(ref)


def fetch_abs_metadata(ref: Ref) -> None:
    """Fill metadata from the arxiv.org /abs page's citation_* meta tags."""
    resp = get_with_retries(f"https://arxiv.org/abs/{ref.arxiv}")
    if resp is None or not resp.ok:
        print(f"  !! no arXiv metadata for {ref.arxiv}", file=sys.stderr)
        return

    def metas(name: str) -> list[str]:
        return [
            _html.unescape(m)
            for m in re.findall(
                rf'<meta name="{name}" content="([^"]*)"', resp.text
            )
        ]

    titles = metas("citation_title")
    ref.title = re.sub(r"\s+", " ", titles[0]).strip() if titles else None
    # abs pages list authors "Last, First"; flip to match the API's format.
    ref.authors = [
        " ".join(reversed([p.strip() for p in a.split(",", 1)])) if "," in a else a
        for a in metas("citation_author")
    ]
    dates = metas("citation_date")
    ref.year = int(dates[0][:4]) if dates and dates[0][:4].isdigit() else None
    pdf_urls = metas("citation_pdf_url")
    m = re.search(r"(v\d+)$", pdf_urls[0]) if pdf_urls else None
    ref.version = m.group(1) if m else ""


def derive_slug(ref: Ref) -> str:
    surname = "unknown"
    if ref.authors:
        surname = re.sub(r"[^a-z]", "", ref.authors[0].split()[-1].lower()) or surname
    words = re.sub(r"[^a-z0-9 ]", "", (ref.title or "").lower()).split()
    stop = {"a", "an", "the", "of", "on", "in", "for", "and", "to", "with", "are", "is", "do"}
    kept = [w for w in words if w not in stop][:4]
    return f"{surname}{ref.year or ''}-{'-'.join(kept) or ref.arxiv}"


def html_candidates(ref: Ref) -> list[str]:
    if ref.url:
        return [ref.url]
    urls = []
    if ref.version:
        urls.append(f"https://arxiv.org/html/{ref.arxiv}{ref.version}")
    urls.append(f"https://arxiv.org/html/{ref.arxiv}")
    urls.append(f"https://ar5iv.labs.arxiv.org/html/{ref.arxiv}")
    return urls


def fetch_html(ref: Ref) -> tuple[str, str] | None:
    """Return (html, source_url) from the first candidate that works."""
    for url in html_candidates(ref):
        resp = get_with_retries(url)
        if resp is None:
            continue
        # ar5iv serves stub pages — no conversion, or one that died partway
        # ("Conversion to HTML had a Fatal error") — treat both as misses.
        if "ar5iv" in url and (
            not resp.ok
            or "ltx_page_main" not in resp.text
            or "had a Fatal error" in resp.text
        ):
            continue
        if resp.ok:
            return resp.text, url
    return None


def html_to_markdown(html: str) -> str:
    # LaTeXML wraps the paper in <article>; drop the surrounding site chrome.
    m = re.search(r"<article.*?</article>", html, re.DOTALL)
    if m:
        html = m.group(0)
    proc = subprocess.run(
        PANDOC_ARGS, input=html, capture_output=True, text=True, check=True
    )
    body = proc.stdout
    # Embedded data-URI figures can run to megabytes; keep only their alt text.
    body = re.sub(
        r"!\[([^\]]*)\]\(data:[^)]*\)",
        lambda m: f"*[embedded figure{': ' + m.group(1) if m.group(1) else ''} omitted]*",
        body,
    )
    # Collapse the >2 consecutive blank lines LaTeXML conversions produce.
    return re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"


def frontmatter(ref: Ref, source_url: str, content_note: str | None = None) -> str:
    lines = ["---"]
    if ref.title:
        lines.append(f'title: "{ref.title}"')
    if ref.authors:
        lines.append(f"authors: {', '.join(ref.authors)}")
    if ref.arxiv:
        lines.append(f"arxiv: {ref.arxiv}{ref.version or ''}")
    lines.append(f"source: {source_url}")
    lines.append(f"fetched: {_dt.datetime.now(_dt.UTC).date().isoformat()}")
    if content_note:
        lines.append(f"content: {content_note}")
    if ref.note:
        lines.append(f"note: {ref.note}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def abstract_markdown(ref: Ref) -> tuple[str, str] | None:
    """Abstract-only fallback from the /abs page, for papers with no HTML."""
    url = f"https://arxiv.org/abs/{ref.arxiv}"
    resp = get_with_retries(url)
    if resp is None or not resp.ok:
        return None
    m = re.search(r'<meta name="citation_abstract" content="([^"]*)"', resp.text)
    if not m:
        return None
    abstract = re.sub(r"\s+", " ", _html.unescape(m.group(1))).strip()
    body = (
        f"## Abstract\n\n{abstract}\n\n"
        f"*No HTML rendering of the full text was available; "
        f"see https://arxiv.org/pdf/{ref.arxiv}.*\n"
    )
    return body, url


def pull(refs_dir: Path, force: bool, only: list[str]) -> int:
    manifest = refs_dir / "refs.yaml"
    refs = load_manifest(manifest)
    if only:
        refs = [r for r in refs if any(r.matches(k) for k in only)]
    fetch_arxiv_metadata(refs)

    failures = 0
    fetched_any = False
    for ref in refs:
        out = refs_dir / f"{ref.slug}.md"
        if out.exists() and not force:
            print(f"  -- {out.name} exists, skipping (--force to refetch)")
            continue
        if fetched_any:
            time.sleep(FETCH_DELAY_S)
        fetched_any = True
        result = fetch_html(ref)
        content_note = None
        if result is not None:
            html, source_url = result
            try:
                body = html_to_markdown(html)
            except subprocess.CalledProcessError as exc:
                print(f"  !! {ref.slug}: pandoc failed: {exc.stderr[:200]}", file=sys.stderr)
                failures += 1
                continue
        else:
            fallback = abstract_markdown(ref) if ref.arxiv else None
            if fallback is None:
                print(f"  !! {ref.slug}: no HTML rendering found", file=sys.stderr)
                failures += 1
                continue
            body, source_url = fallback
            content_note = "abstract only — no HTML rendering of the full text"
        out.write_text(frontmatter(ref, source_url, content_note) + body)
        suffix = " (abstract only)" if content_note else ""
        print(f"  ok {out.name} ({len(body) // 1024} KB, from {source_url}){suffix}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch markdown copies of the papers in references/refs.yaml."
    )
    parser.add_argument(
        "only",
        nargs="*",
        metavar="SLUG-OR-ID",
        help="limit to these slugs or arXiv ids (default: all)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("."),
        help="experiment root or references/ directory (default: cwd)",
    )
    parser.add_argument("--force", action="store_true", help="refetch existing copies")
    args = parser.parse_args(argv)

    refs_dir = args.dir / "references" if (args.dir / "references").is_dir() else args.dir
    if not (refs_dir / "refs.yaml").exists():
        parser.error(f"no refs.yaml under {args.dir.resolve()}")
    return pull(refs_dir, args.force, args.only)


if __name__ == "__main__":
    sys.exit(main())
