"""Tavily-backed URL ranking and full-page text extraction for the Proponent."""

from __future__ import annotations

from tavily import TavilyClient

from socratic_config import MAX_CHARS_PER_EXTRACTED_SOURCE, SCHOLARLY_URL_HINTS


def authority_score(url: str) -> int:
    """Prefer PDFs and established scholarly / long-form venues."""
    u = url.lower()
    score = 0
    if ".pdf" in u or u.endswith(".pdf"):
        score += 8
    for hint in SCHOLARLY_URL_HINTS:
        if hint in u:
            score += 4
    return score


def ranked_urls_from_search(results: list[dict], *, limit_pool: int = 40) -> list[str]:
    seen: set[str] = set()
    ranked: list[tuple[int, int, str]] = []
    for i, row in enumerate(results):
        url = (row.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        ranked.append((authority_score(url), -i, url))
    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [u for _, _, u in ranked[:limit_pool]]


def ranked_urls_from_inversion_queries(
    tavily: TavilyClient,
    inversion_queries: list[str],
    *,
    per_query_max: int = 12,
) -> list[str]:
    """Merge Tavily search results from each inversion query; dedupe URLs; authority-rank."""
    seen: set[str] = set()
    merged: list[dict] = []
    for q in inversion_queries[:3]:
        q = q.strip()
        if not q:
            continue
        resp = tavily.search(
            q,
            search_depth="advanced",
            max_results=per_query_max,
            timeout=90.0,
        )
        for row in resp.get("results", []):
            url = (row.get("url") or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            merged.append(row)
    return ranked_urls_from_search(merged, limit_pool=40)


def truncate_extract(text: str) -> str:
    if len(text) <= MAX_CHARS_PER_EXTRACTED_SOURCE:
        return text
    return (
        text[:MAX_CHARS_PER_EXTRACTED_SOURCE]
        + "\n\n[... truncated for context limit ...]"
    )


def gather_full_text_via_extract(
    tavily: TavilyClient,
    ranked_urls: list[str],
    *,
    need: int = 5,
) -> list[tuple[str, str]]:
    """Use Tavily extract only (no search snippets) for full page content."""
    collected: list[tuple[str, str]] = []
    remaining = list(ranked_urls)
    while len(collected) < need and remaining:
        batch = remaining[:20]
        remaining = remaining[20:]
        resp = tavily.extract(
            urls=batch,
            extract_depth="advanced",
            format="markdown",
            timeout=120.0,
        )
        for row in resp.get("results", []):
            url = (row.get("url") or "").strip()
            raw = (row.get("raw_content") or row.get("content") or "").strip()
            if not url or not raw:
                continue
            if any(u == url for u, _ in collected):
                continue
            collected.append((url, truncate_extract(raw)))
            if len(collected) >= need:
                return collected
    return collected
