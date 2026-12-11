#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "requests",
#     "numpy",
#     "pillow",
# ]
# ///
"""File specific Immich photos in Paperless, by asset id, skipping the classifier.

Use it for photos the bot will not reach on its own: documents it missed, or photos uploaded
before its start point. Each photo goes through the bot's own upload path (300 DPI, Immich
metadata fields, Slack post). It does not touch state.json, so it can run beside the cron bot.

Environment: IMMICH_URL, IMMICH_API_KEY, PAPERLESS_URL, PAPERLESS_TOKEN, SLACK_WEBHOOK_URL.

Example:
    ./fileassets.py ids.txt     # one asset id per line; anything after the id is ignored
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import requests

from bot import UploadError, processAsset, reportFailure
from clients import ImmichClient, PaperlessClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", help="file with one Immich asset id at the start of each line")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        env = {k: os.environ[k] for k in ("IMMICH_URL", "IMMICH_API_KEY", "PAPERLESS_URL",
                                          "PAPERLESS_TOKEN", "SLACK_WEBHOOK_URL")}
        lines = Path(args.ids).read_text().splitlines()
        ids = [line.split()[0] for line in lines if line.strip()]
    except KeyError as e:
        sys.exit(f"Environment variable {e} is not set; load .env and run again.")
    except OSError as e:
        sys.exit(f"Cannot read {args.ids}: {e}")

    immich = ImmichClient(env["IMMICH_URL"], env["IMMICH_API_KEY"])
    paperless = PaperlessClient(env["PAPERLESS_URL"], env["PAPERLESS_TOKEN"])
    filed = 0
    for n, assetId in enumerate(ids, 1):
        asset = immich.getAsset(assetId)
        if asset is None:
            logging.warning("%d/%d: asset %s is not in Immich; skipped", n, len(ids), assetId)
            continue
        try:
            processAsset(asset, immich, paperless, env["SLACK_WEBHOOK_URL"],
                         env["PAPERLESS_URL"])
            filed += 1
            logging.info("%d/%d: filed %s", n, len(ids), asset["originalFileName"])
        except (UploadError, requests.RequestException, RuntimeError) as e:
            reportFailure(asset, e, env["SLACK_WEBHOOK_URL"])
    logging.info("Filed %d of %d", filed, len(ids))


if __name__ == "__main__":
    main()
