#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "requests",
#     "numpy",
#     "pillow",
# ]
# ///
"""Build a local HTML review page from a bot.py dry-run log, to label photos for tuning.

Every photo that reached CLIP gets a tile: thumbnail, pixel score, CLIP probability, the
best-matching CLIP prompt, and a "document" checkbox pre-set to the bot's verdict. Correct the
checkboxes, then press Export to download labels.txt ("filename label assetId" per line).
Labels are kept in the browser's localStorage, so a reload keeps your work.

The page embeds the thumbnails, so it holds photos of your documents: keep it local.

Environment: IMMICH_URL, IMMICH_API_KEY.

Example:
    ./bot.py --dry-run --state /dev/null/none --since 2025-01-01T00:00:00Z --threshold 0.5 \\
        > review.log 2>&1
    ./review.py review.log review.html
"""

import argparse
import base64
import html
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests

from bot import STRONG_PIXEL, isDocument

LINE = re.compile(r"root:(?P<name>\S+) score=(?P<score>[\d.]+) clip=(?P<clip>[\d.]+) \S+ .*?"
                  r"(?: top='(?P<top>[^']*)')? id=(?P<id>[0-9a-f-]+)$")


@dataclass
class Photo:
    """One dry-run log line that reached CLIP."""
    name: str
    assetId: str
    score: float
    clip: float
    top: str
    thumb: str = ""  # data: URL


def parseLog(path: str) -> list[Photo]:
    """Return the photos CLIP scored, in log order. Lines without clip= are skipped."""
    photos = []
    for line in Path(path).read_text().splitlines():
        m = LINE.search(line.rstrip())
        if m:
            photos.append(Photo(m["name"], m["id"], float(m["score"]), float(m["clip"]),
                                m["top"] or ""))
    return photos


def group(p: Photo) -> str:
    """Name the review group a photo belongs to under the bot's default thresholds."""
    if isDocument(p.score, p.clip):
        return "filed"
    return "nearMiss" if p.clip >= 0.4 else "rejected"


GROUPS = [
    ("filed", "Would be filed",
     "Untick the ones that are not documents: these are false positives."),
    ("nearMiss", "Not filed, CLIP 0.4 or more",
     (f"Pixel score below {STRONG_PIXEL}, so CLIP must reach 0.8. "
      "Tick the real documents: these are misses.")),
    ("rejected", "Not filed, CLIP below 0.4", "Mostly not documents. Skim for misses."),
]


def fetchThumbs(photos: list[Photo], baseUrl: str, apiKey: str) -> None:
    """Fill in each photo's thumb as a data: URL; 8 downloads at a time."""
    session = requests.Session()

    def fetch(p: Photo) -> None:
        r = session.get(f"{baseUrl}/api/assets/{p.assetId}/thumbnail",
                        params={"size": "thumbnail"}, headers={"x-api-key": apiKey}, timeout=60)
        r.raise_for_status()
        mime = r.headers.get("content-type", "image/jpeg").split(";")[0]
        p.thumb = f"data:{mime};base64,{base64.b64encode(r.content).decode()}"

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, photos))


def tile(p: Photo, immichUrl: str) -> str:
    """Return the HTML for one photo tile."""
    checked = " checked" if isDocument(p.score, p.clip) else ""
    e = html.escape
    return (f'<figure data-name="{e(p.name)}" data-id="{p.assetId}">'
            f'<a href="{e(immichUrl)}/photos/{p.assetId}" target="_blank">'
            f'<img loading="lazy" src="{p.thumb}" alt="{e(p.name)}"></a>'
            f'<figcaption><b>{e(p.name)}</b>'
            f'<span>pixel {p.score:.2f} &middot; CLIP {p.clip:.3f}</span>'
            f'<span class="top">{e(p.top.removeprefix("a photo of "))}</span>'
            f'<label><input type="checkbox"{checked}> document</label></figcaption></figure>')


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Document classifier review</title>
<style>
body {{ font: 14px/1.4 system-ui, sans-serif; margin: 24px; color: #1d1d1f; background: #fafafa; }}
header {{ position: sticky; top: 0; background: #fafafa; padding: 8px 0 12px;
  border-bottom: 1px solid #ddd; z-index: 1; display: flex; gap: 16px; align-items: center; }}
h1 {{ font-size: 20px; margin: 0; }}
h2 {{ font-size: 16px; margin: 28px 0 4px; }}
p.note {{ margin: 0 0 12px; color: #555; }}
button {{ font: inherit; padding: 6px 14px; border-radius: 6px; border: 1px solid #888;
  background: #fff; cursor: pointer; }}
#changed {{ color: #555; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 12px; }}
figure {{ margin: 0; background: #fff; border: 2px solid #e2e2e2; border-radius: 8px;
  overflow: hidden; }}
figure.yes {{ border-color: #2e7d32; }}
figure.edited {{ box-shadow: 0 0 0 3px #f9a825; }}
img {{ width: 100%; height: 180px; object-fit: cover; display: block; background: #eee; }}
figcaption {{ padding: 6px 8px; display: flex; flex-direction: column; gap: 2px; font-size: 12px; }}
figcaption b {{ font-weight: 600; overflow-wrap: anywhere; }}
.top {{ color: #666; font-style: italic; }}
label {{ margin-top: 4px; font-size: 13px; cursor: pointer; }}
details > summary {{ cursor: pointer; font-size: 16px; font-weight: 600; margin: 28px 0 4px; }}
</style></head><body>
<header><h1>Document classifier review</h1>
<button id="export">Export labels.txt</button><span id="changed"></span></header>
<p class="note">Green border: marked as a document. Yellow ring: you changed the bot's verdict.
Click a photo to open it in Immich.</p>
{sections}
<script>
const KEY = "classifier-review-labels";
const saved = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const figs = [...document.querySelectorAll("figure")];
function paint(f) {{
  const box = f.querySelector("input");
  f.classList.toggle("yes", box.checked);
  f.classList.toggle("edited", box.checked !== box.defaultChecked);
}}
function count() {{
  const n = figs.filter(f => f.classList.contains("edited")).length;
  document.getElementById("changed").textContent = n + " changed from the bot's verdict";
}}
for (const f of figs) {{
  const box = f.querySelector("input");
  if (f.dataset.id in saved) box.checked = saved[f.dataset.id];
  paint(f);
  box.addEventListener("change", () => {{
    saved[f.dataset.id] = box.checked;
    localStorage.setItem(KEY, JSON.stringify(saved));
    paint(f); count();
  }});
}}
count();
document.getElementById("export").addEventListener("click", () => {{
  const text = figs
    .map(f => `${{f.dataset.name}} ${{f.querySelector("input").checked ? 1 : 0}} ${{f.dataset.id}}`)
    .join("\\n") + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {{type: "text/plain"}}));
  a.download = "labels.txt";
  a.click();
}});
</script></body></html>
"""


def buildPage(photos: list[Photo], immichUrl: str) -> str:
    """Return the review page HTML; the last group is collapsed because it is mostly noise."""
    sections = []
    for key, title, note in GROUPS:
        members = sorted((p for p in photos if group(p) == key), key=lambda p: -p.clip)
        body = (f'<p class="note">{html.escape(note)}</p><div class="grid">'
                + "".join(tile(p, immichUrl) for p in members) + "</div>")
        heading = f"{html.escape(title)} ({len(members)})"
        sections.append(f"<details><summary>{heading}</summary>{body}</details>"
                        if key == "rejected" else f"<h2>{heading}</h2>{body}")
    return PAGE.format(sections="\n".join(sections))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", help="bot.py dry-run log; needs lines with clip= and id=")
    parser.add_argument("out", help="HTML file to write")
    args = parser.parse_args()
    try:
        immichUrl, apiKey = os.environ["IMMICH_URL"].rstrip("/"), os.environ["IMMICH_API_KEY"]
    except KeyError as e:
        sys.exit(f"Environment variable {e} is not set; load .env and run again.")

    photos = parseLog(args.log)
    if not photos:
        sys.exit(f"No CLIP-scored lines with id= in {args.log}; run bot.py --dry-run with the "
                 "current code (older logs have no asset ids).")
    fetchThumbs(photos, immichUrl, apiKey)
    with open(args.out, "w") as f:
        f.write(buildPage(photos, immichUrl))
    counts = {key: sum(group(p) == key for p in photos) for key, _, _ in GROUPS}
    print(f"wrote {args.out}: {len(photos)} photos {counts}")


if __name__ == "__main__":
    main()
