"""Small HTML building blocks (status tiles, panels) styled for the Night console theme."""

from __future__ import annotations

import base64
from html import escape

import streamlit as st

LEVEL_COLORS = {"ok": "#6FCF97", "warn": "#F0A060", "down": "#E5737A", "empty": "#9EA1AC"}

CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 2rem; max-width: 1400px; }
[data-testid="stMainBlockContainer"] h1 { font-size: 2rem; font-weight: 500; letter-spacing: 0; }
.nc-sub { color: #9EA1AC; margin: -0.5rem 0 1rem; font-size: 0.875rem; }
.nc-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; }
.nc-tile { background: #15171D; border: 1px solid #23262F; border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 4px; }
.nc-tile.warn { border-color: #3A2F22; }
.nc-tile.down { border-color: #44262A; }
.nc-label { display: flex; align-items: center; gap: 8px; color: #9EA1AC; font-size: 0.8125rem; }
.nc-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.nc-value { font-size: 1.25rem; font-weight: 500; font-variant-numeric: tabular-nums; color: #E7E7EB; }
.nc-detail { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #9EA1AC; }
ul.nc-feed { list-style: none; margin: 0 !important; padding: 0 !important; font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }
.nc-feed li { display: grid; grid-template-columns: 40px minmax(0, 1fr) 68px 36px; gap: 12px; margin: 0; padding: 8px 0; border-bottom: 1px solid #20232C; }
.nc-feed li:last-child { border-bottom: 0; }
.nc-feed .t { color: #9EA1AC; }
.nc-feed .m { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.nc-feed .r { text-align: right; }
.nc-feed .hot { color: #F0A060; font-weight: 500; }
.nc-meter { display: grid; grid-template-columns: 84px minmax(0, 1fr) 64px; gap: 12px; align-items: center; margin: 8px 0; font-size: 0.875rem; }
.nc-meter .bar { height: 8px; background: #20232C; border-radius: 4px; }
.nc-meter .fill { height: 8px; background: #C9BBF5; border-radius: 4px; }
.nc-meter .v { font-family: 'IBM Plex Mono', monospace; text-align: right; }
.nc-meter .k { color: #A9ACB7; }
/* Narrow panel: drop the time (one batch shares it) to keep the merchant readable. */
.nc-feed-box { container-type: inline-size; }
@container (max-width: 300px) {
  .nc-feed li { grid-template-columns: minmax(0, 1fr) 68px 36px; }
  .nc-feed .t:first-child { display: none; }
}
/* Small laptops: tiles and metrics two by two, so no figure is cut. */
@media (min-width: 641px) and (max-width: 1300px) {
  [data-testid="stMainBlockContainer"] { padding-left: 2rem; padding-right: 2rem; }
  .nc-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .st-key-model-metrics [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  .st-key-model-metrics [data-testid="stColumn"] { flex: 1 1 calc(50% - 1rem); min-width: calc(50% - 1rem); }
}
.nc-note { color: #9EA1AC; font-size: 0.8rem; }
.nc-brand { display: flex; align-items: center; gap: 12px; padding: 4px 8px 12px; }
.nc-brand span { font-weight: 600; font-size: 1.2rem; color: #E7E7EB; }
</style>
"""


def inject_css() -> None:
    st.html(CSS)


SHIELD_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="26" height="26" viewBox="0 0 24 24" fill="none" '
    'stroke="#C9BBF5" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3l8 3v6c0 4.5-3.4 8-8 9-4.6-1-8-4.5-8-9V6l8-3z"/><path d="M9 12l2 2 4-4"/></svg>'
)
# st.html strips inline <svg>, so the icon goes in as an image.
SHIELD = (
    '<img width="26" height="26" alt="" src="data:image/svg+xml;base64,'
    + base64.b64encode(SHIELD_SVG.encode()).decode()
    + '">'
)


def brand(name: str) -> None:
    """Shield icon and app name, at the top of the sidebar."""
    st.html(f'<div class="nc-brand">{SHIELD}<span>{escape(name)}</span></div>')


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.html(f'<p class="nc-sub">{escape(subtitle)}</p>')


def tiles(items: list[dict]) -> None:
    """items: dicts with label, value, detail, and level ("ok" | "warn" | "down" | "empty") for a status.

    Only a tile with a level gets a status dot; plain counts have none.
    """
    parts = []
    for it in items:
        level = it.get("level")
        dot = f'<span class="nc-dot" style="background:{LEVEL_COLORS[level]}"></span>' if level else ""
        parts.append(
            f'<div class="nc-tile {level or ""}">'
            f'<span class="nc-label">{dot}{escape(it["label"])}</span>'
            f'<span class="nc-value">{escape(it["value"])}</span>'
            f'<span class="nc-detail">{escape(it["detail"])}</span>'
            "</div>"
        )
    st.html(f'<div class="nc-tiles">{"".join(parts)}</div>')


def feed(rows: list[dict], hot_from: float) -> None:
    """Latest transactions: time, merchant, amount, probability (orange at or above hot_from)."""
    items = []
    for r in rows:
        cls = "r hot" if r["probability"] >= hot_from else "r t"
        items.append(
            "<li>"
            f'<span class="t">{escape(r["time"])}</span>'
            f'<span class="m">{escape(r["merchant"])}</span>'
            f'<span class="r">{escape(r["amount"])}</span>'
            f'<span class="{cls}">{r["probability"]:.2f}</span>'
            "</li>"
        )
    st.html(f'<div class="nc-feed-box"><ul class="nc-feed">{"".join(items)}</ul></div>')


def meters(items: list[tuple[str, float | None, str]]) -> None:
    """Horizontal meters: (label, share between 0 and 1 or None, shown value)."""
    parts = []
    for label, share, shown in items:
        width = 0 if share is None else max(0.0, min(1.0, share)) * 100
        parts.append(
            f'<div class="nc-meter"><span class="k">{escape(label)}</span>'
            f'<div class="bar"><div class="fill" style="width:{width:.1f}%"></div></div>'
            f'<span class="v">{escape(shown)}</span></div>'
        )
    st.html("".join(parts))


def pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"
