"""
How each chunk of the benchmark corpus is made from its public source.

- pool:       DefiLlama yields API: TVL, APY split, volume, 30-day mean, per pool, per day.
- docs:       protocol documentation read through Jina Reader, chunked by heading.
- governance: Snapshot proposals for each protocol's space.
- incident:   DefiLlama's hacks feed: date, technique, amount, description.

Every chunk has a stable id, listed with its SHA-256 in data/manifest.jsonl.
vecbench.fetch rebuilds the chunks from these builders and the manifest.
"""
from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime

LLAMA_POOLS = "https://yields.llama.fi/pools"
LLAMA_CHART = "https://yields.llama.fi/chart/{pool}"
LLAMA_HACKS = "https://api.llama.fi/hacks"
SNAPSHOT_GRAPHQL = "https://hub.snapshot.org/graphql"
JINA_READER = "https://r.jina.ai/"

SNAPSHOT_SPACES = {
    "aavedao.eth": "Aave v3",
    "uniswapgovernance.eth": "Uniswap v3",
    "comp-vote.eth": "Compound v3",
    "curve.eth": "Curve",
}


def _id(*parts: str) -> str:
    return ":".join(parts)


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def _usd(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"${x / 1e9:.2f}B" if x >= 1e9 else f"${x / 1e6:.1f}M"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}%"


# ── Pools ─────────────────────────────────────────────────────────────────────

def pool_text(protocol: str, meta: dict, point: dict, ts: int) -> str:
    name = meta["symbol"] + (f" {meta['poolMeta']}" if meta.get("poolMeta") else "")
    kind = "lending market" if protocol in ("Aave v3", "Compound v3") else "liquidity pool"
    lines = [
        f"{protocol} {name} {kind} on {meta['chain']}, daily snapshot for {_day(ts)}.",
        f"TVL {_usd(point.get('tvlUsd'))}. APY {_pct(point.get('apy'))}"
        f" (base {_pct(point.get('apyBase'))}, rewards {_pct(point.get('apyReward'))}).",
    ]
    if point.get("apyBase7d") is not None:
        lines.append(f"7-day base APY {_pct(point['apyBase7d'])}.")
    if point.get("il7d") is not None:
        lines.append(f"7-day impermanent loss {_pct(point['il7d'])}.")
    if point.get("volumeUsd1d") is not None:
        lines.append(f"24h volume {_usd(point['volumeUsd1d'])}.")
    if point.get("apyMean30d") is not None:
        lines.append(f"30-day mean APY {_pct(point['apyMean30d'])}.")
    lines.append(f"Exposure {meta.get('exposure', 'n/a')}, stablecoin {'yes' if meta.get('stablecoin') else 'no'}.")
    return " ".join(lines)


# ── Docs ──────────────────────────────────────────────────────────────────────

_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


def clean_markdown(md: str) -> tuple[str, str]:
    title = ""
    m = re.search(r"^Title:\s*(.+)$", md, re.MULTILINE)
    if m:
        title = m.group(1).strip()
    if "Markdown Content:" in md:
        md = md.split("Markdown Content:", 1)[1]
    md = _LINK.sub(r"\1", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return title, md.strip()


def chunk_markdown(md: str, max_chars: int = 1500) -> list[str]:
    """Split on headings, then pack sections up to max_chars; long sections split on paragraphs."""
    sections = re.split(r"\n(?=#{1,4} )", md)
    chunks, buf = [], ""
    for sec in sections:
        parts = [sec] if len(sec) <= max_chars else sec.split("\n\n")
        for part in parts:
            if len(buf) + len(part) + 2 > max_chars and buf:
                chunks.append(buf.strip()); buf = ""
            buf += part + "\n\n"
    if buf.strip():
        chunks.append(buf.strip())
    return [c[:max_chars * 2] for c in chunks if len(c) > 80]


def doc_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:10]


def doc_chunks(protocol: str, url: str, reader_output: str) -> dict[str, str]:
    """Chunk id -> text for one documentation page, as Jina Reader returned it."""
    title, md = clean_markdown(reader_output)
    if "not found" in title.lower() or "forbidden" in title.lower():
        return {}
    key = doc_key(url)
    # A short header gives every chunk its document context.
    return {_id("docs", key, str(i)): f"{protocol} documentation, {title}.\n\n{body}"
            for i, body in enumerate(chunk_markdown(md))}


# ── Governance ────────────────────────────────────────────────────────────────

_PROPOSALS = """query($ids: [String]) {
  proposals(first: 1000, where: {id_in: $ids}) {
    id title body state start end space { id } choices
  }
}"""


def proposal_chunk(p: dict) -> tuple[str, str]:
    """(chunk id, text) for one Snapshot proposal."""
    protocol = SNAPSHOT_SPACES[p["space"]["id"]]
    body = re.sub(r"\s+", " ", _LINK.sub(r"\1", p.get("body") or ""))[:1200]
    text = (f"{protocol} governance proposal on Snapshot ({p['space']['id']}): {p['title']}. "
            f"State {p['state']}, voting {_day(p['start'])} to {_day(p['end'])}. "
            f"Choices: {', '.join(p.get('choices') or [])}. {body}")
    return _id("gov", p["id"][:18]), text


# ── Incidents ─────────────────────────────────────────────────────────────────

def incident_chunk(h: dict) -> tuple[str, str]:
    """(chunk id, text) for one entry of DefiLlama's hacks feed."""
    chains = ", ".join(h.get("chain") or [])
    text = (f"Security incident: {h['name']} on {chains}, {_day(h['date'])}. "
            f"{h.get('classification', '')}: {h.get('technique', '')}. "
            f"Loss {_usd(h.get('amount'))}. {h['description']}")
    return _id("hack", re.sub(r'[^a-z0-9]+', '-', h['name'].lower()), _day(h["date"])), text
