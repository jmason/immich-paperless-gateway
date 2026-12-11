#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "requests",
#     "numpy",
#     "pillow",
#     "open_clip_torch",
#     "torch",
#     "torchvision",
# ]
#
# # CPU-only PyTorch: the default Linux wheels pull in gigabytes of unused CUDA libraries.
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# ///
"""Find newly uploaded Immich photos that look like documents, file them in Paperless-ngx,
and announce them in Slack.

Environment: IMMICH_URL, IMMICH_API_KEY, PAPERLESS_URL, PAPERLESS_TOKEN, SLACK_WEBHOOK_URL.

Examples:
    ./bot.py --dry-run --since 2026-12-01T00:00:00Z   # print scores only; tune --threshold
    ./bot.py --interval 300                           # poll forever
"""

import argparse
import fcntl
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, UTC
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import requests

from clients import ImmichClient, PaperlessClient, formatMessage, postToSlack
from documentness import scoreDocument

if TYPE_CHECKING:  # torch is imported only when CLIP is first needed
    from clipcheck import ClipClassifier

PAPERLESS_MIME_TYPES = {"image/jpeg", "image/png", "image/tiff", "image/webp", "image/gif",
                        "image/bmp"}
SEEN_LIMIT = 1000
RETRY_FOR = timedelta(hours=24)
STRONG_PIXEL = 0.75  # 3 of 4 pixel checks


def isDocument(pixelScore: float, clipProb: float, clipThreshold: float = 0.4,
               weakClipThreshold: float = 0.8) -> bool:
    """Decide from both scores. Pre-condition: the photo already passed --threshold.

    A strong pixel score needs CLIP >= clipThreshold; a weaker one (2 of 4 checks) needs
    CLIP >= weakClipThreshold. Measured on 776 hand-labelled 2025-2026 photos (93 documents):
    precision 86%, recall 95%. Over-filing is preferred: a stray document is easy to delete,
    a missed one is never seen. Looser thresholds gained at most 1 document per 13 false
    positives. Pixel >= 0.75 alone with CLIP >= 0.5 gave 93% and 74%: a fifth of real
    documents only pass 2 of the 4 pixel checks.

    Example:
        isDocument(0.5, 0.85)  # True
        isDocument(0.5, 0.70)  # False: weak pixel score needs CLIP >= 0.8
    """
    return clipProb >= (clipThreshold if pixelScore >= STRONG_PIXEL else weakClipThreshold)


class UploadError(Exception):
    """Paperless did not accept the upload, so nothing was filed and a retry is safe."""


def acquireLock(path: Path) -> TextIO | None:
    """Take an exclusive lock on path; return the open file to hold, or None if taken.

    The lock is released when the process exits, even after a crash. Cron starts the bot
    every minute, and a run that files a document waits minutes for Paperless OCR: without
    the lock, the next run would read the same state.json and upload the same photo again.
    """
    f = open(path, "w")  # noqa: SIM115 -- held open for the life of the process
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def loadState(path: Path, since: str | None) -> dict:
    """Return {'since': iso timestamp, 'seen': [asset ids], 'retry': {asset id: iso time}}.

    'retry' maps photos whose upload failed to the time of the first failure.
    First run without --since starts from now: existing photos are not back-filled.
    """
    state = (json.loads(path.read_text()) if path.exists()
             else {"since": since or datetime.now(UTC).isoformat(), "seen": []})
    state.setdefault("retry", {})  # state files from before retries existed
    return state


def isCameraPhoto(asset: dict) -> bool:
    """True when EXIF names a camera maker.

    Screenshots and downloaded images have no camera make, but they look like documents
    (white background, lines of text). ponytail: this also skips camera photos whose EXIF
    was stripped, e.g. ones received via WhatsApp.
    """
    return bool((asset.get("exifInfo") or {}).get("make"))


def immichMetadata(asset: dict, immichUrl: str) -> dict[str, tuple[str, object]]:
    """Return Paperless custom fields for an Immich asset: {name: (data type, value)}.

    Only fields Immich has a value for are included; the link is always there.

    Example:
        immichMetadata(asset, "https://immich.example.com")["Camera"]
        # ("string", "Google Pixel 7a")
    """
    exif = asset.get("exifInfo") or {}
    fields: dict[str, tuple[str, object]] = {
        "Immich photo": ("url", f"{immichUrl.rstrip('/')}/photos/{asset['id']}")}
    taken = asset.get("localDateTime") or exif.get("dateTimeOriginal")
    if taken:
        fields["Photo taken"] = ("date", taken[:10])
    camera = " ".join(v for v in (exif.get("make"), exif.get("model")) if v)
    if camera:
        fields["Camera"] = ("string", camera)
    place = ", ".join(v for v in (exif.get("city"), exif.get("state"), exif.get("country")) if v)
    if place:
        fields["Photo location"] = ("string", place)
    return fields


def processAsset(asset: dict, immich: ImmichClient, paperless: PaperlessClient,
                 slackUrl: str, paperlessUrl: str) -> None:
    """Upload one asset, wait for OCR and tagging, then post to Slack.

    Raises UploadError if Paperless did not accept the file (safe to retry), and
    RuntimeError or requests.RequestException for later failures (a retry could file the
    document twice).
    """
    name = asset["originalFileName"]
    try:
        if asset.get("originalMimeType") in PAPERLESS_MIME_TYPES:
            data = immich.downloadOriginal(asset["id"])
        else:
            # HEIC and similar: Paperless cannot read them, so send Immich's full-size JPEG.
            data = immich.downloadThumbnail(asset["id"], "fullsize")
            name = Path(name).stem + ".jpg"
        taskId = paperless.upload(name, data)
    except requests.RequestException as e:
        raise UploadError(str(e)) from e
    photoUrl = f"{immich.baseUrl}/photos/{asset['id']}"
    try:  # a heads-up only: a Slack hiccup must not stop the filing
        postToSlack(slackUrl, f":hourglass_flowing_sand: Submitted <{photoUrl}|{name}> to "
                              "Paperless; OCR and tagging in progress")
    except requests.RequestException as e:
        logging.warning("Could not post the in-progress message for %s: %s", name, e)
    docId = paperless.waitForDocumentId(taskId)
    try:
        paperless.setCustomFields(docId, immichMetadata(asset, immich.baseUrl))
    except requests.RequestException as e:  # the document is filed; metadata is a bonus
        logging.warning("Filed %s as document %s without Immich metadata: %s", name, docId, e)
    doc = paperless.getDocument(docId)
    postToSlack(slackUrl, formatMessage(doc, f"{paperlessUrl.rstrip('/')}/documents/{docId}",
                                        photoUrl))


def fileWithRetry(asset: dict, retry: dict[str, str], immich: ImmichClient,
                  paperless: PaperlessClient, slackUrl: str, paperlessUrl: str) -> None:
    """File one asset. On UploadError, keep it in retry (asset id -> first failure time).

    A photo leaves retry when it is filed, when it fails in a way a retry could duplicate,
    or after RETRY_FOR; Slack hears about it once, when the bot gives up. Example: Paperless
    restarts and answers 502 for two minutes; the next cron runs file the photo.
    """
    try:
        processAsset(asset, immich, paperless, slackUrl, paperlessUrl)
    except UploadError as e:
        now = datetime.now(UTC)
        firstFailure = datetime.fromisoformat(retry.setdefault(asset["id"], now.isoformat()))
        if now - firstFailure < RETRY_FOR:
            logging.warning("Upload of %s failed, will retry: %s", asset["originalFileName"], e)
            return
        reportFailure(asset, f"{e} (gave up after retrying since {firstFailure:%Y-%m-%d %H:%M})",
                      slackUrl)
    except (requests.RequestException, RuntimeError) as e:
        reportFailure(asset, e, slackUrl)
    retry.pop(asset["id"], None)


def retryFailedUploads(state: dict, statePath: Path, immich: ImmichClient,
                       paperless: PaperlessClient, slackUrl: str, paperlessUrl: str) -> None:
    """Try again every photo in state['retry']; save state after each one."""
    for assetId in list(state["retry"]):
        asset = immich.getAsset(assetId)
        if asset is None:
            logging.info("Asset %s is gone from Immich; dropping its retry", assetId)
            del state["retry"][assetId]
        else:
            fileWithRetry(asset, state["retry"], immich, paperless, slackUrl, paperlessUrl)
        statePath.write_text(json.dumps(state))


def reportFailure(asset: dict, error: object, slackUrl: str) -> None:
    """Log the failure and tell Slack"""
    logging.error("Asset %s (%s) failed: %s", asset["id"], asset["originalFileName"], error)
    try:
        postToSlack(slackUrl, f":warning: Could not file {asset['originalFileName']}: {error}")
    except requests.RequestException as slackError:
        logging.error("Slack post failed too: %s", slackError)


class LazyClip:
    """Loads the CLIP model on first use: it takes about 30 s and 600 MB, and most polls
    find no candidate at all."""

    def __init__(self) -> None:
        self.classifier: ClipClassifier | None = None

    def classify(self, imageBytes: bytes) -> tuple[float, str]:
        """Same as ClipClassifier.classify."""
        if self.classifier is None:
            logging.info("Loading CLIP model")
            from clipcheck import ClipClassifier  # imports torch: several seconds
            self.classifier = ClipClassifier()
        return self.classifier.classify(imageBytes)


def runOnce(args: argparse.Namespace, immich: ImmichClient, paperless: PaperlessClient,
            clip: LazyClip, slackUrl: str, paperlessUrl: str) -> None:
    """Score every image uploaded since the last run; file the document-like ones.

    Three stages, cheapest first: camera EXIF, pixel statistics, then CLIP on the few
    candidates left (about 5% of camera photos).

    A network error propagates, so the pass stops before 'since' moves past the photo;
    the next pass retries it. An unreadable image is logged and marked seen. Photos whose
    upload failed are retried first, for up to RETRY_FOR.
    """
    state = loadState(args.state, args.since)
    if not args.dryRun:
        retryFailedUploads(state, args.state, immich, paperless, slackUrl, paperlessUrl)
    for asset in immich.listImagesSince(state["since"]):
        if asset["id"] in state["seen"]:
            continue
        document = False
        if isCameraPhoto(asset):
            preview = immich.downloadThumbnail(asset["id"])
            try:
                verdict = scoreDocument(preview)
                clipProb, clipPrompt = None, None
                if verdict.score >= args.threshold:
                    clipProb, clipPrompt = clip.classify(preview)
            except OSError as e:
                logging.error("Cannot read image %s (%s): %s", asset["id"],
                              asset["originalFileName"], e)
            else:
                document = clipProb is not None and isDocument(
                    verdict.score, clipProb, args.clipThreshold, args.weakClipThreshold)
                logging.info("%s score=%.2f clip=%s %s %s%s id=%s", asset["originalFileName"],
                             verdict.score, None if clipProb is None else round(clipProb, 3),
                             "DOCUMENT" if document else "skip", verdict.features,
                             f" top='{clipPrompt}'" if clipPrompt else "", asset["id"])
        else:
            logging.info("%s not from a camera, skip", asset["originalFileName"])
        if args.dryRun:
            continue
        if document:
            fileWithRetry(asset, state["retry"], immich, paperless, slackUrl, paperlessUrl)
        state["since"] = asset["createdAt"]
        state["seen"] = (state["seen"] + [asset["id"]])[-SEEN_LIMIT:]
        args.state.write_text(json.dumps(state))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", type=Path, default=Path("state.json"))
    parser.add_argument("--since", help="ISO timestamp to start from (first run only)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="pixel score 0..1 needed before CLIP looks (default 0.5 = 2 of 4)")
    parser.add_argument("--clip-threshold", dest="clipThreshold", type=float, default=0.4,
                        help=f"CLIP probability needed to file a photo with pixel score "
                             f">= {STRONG_PIXEL} (default 0.4)")
    parser.add_argument("--weak-clip-threshold", dest="weakClipThreshold", type=float,
                        default=0.8, help=f"CLIP probability needed below pixel score "
                                          f"{STRONG_PIXEL} (default 0.8)")
    parser.add_argument("--dry-run", dest="dryRun", action="store_true",
                        help="print scores; upload nothing, post nothing, save no state")
    parser.add_argument("--interval", type=int, default=0,
                        help="seconds between polls; 0 means run once (for cron)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    for noisy in ("open_clip", "httpx", "httpx2", "huggingface_hub"):  # model-load chatter
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Dry runs write no state, so they need no lock and can run beside the cron job.
    lockPath = args.state.with_name(args.state.name + ".lock")
    lock = None if args.dryRun else acquireLock(lockPath)
    if not args.dryRun and lock is None:
        logging.info("Another run holds %s; exiting", lockPath)
        return

    try:
        env = {k: os.environ[k] for k in ("IMMICH_URL", "IMMICH_API_KEY", "PAPERLESS_URL",
                                          "PAPERLESS_TOKEN", "SLACK_WEBHOOK_URL")}
    except KeyError as e:
        sys.exit(f"Environment variable {e} is not set; export it and run again.")

    immich = ImmichClient(env["IMMICH_URL"], env["IMMICH_API_KEY"])
    paperless = PaperlessClient(env["PAPERLESS_URL"], env["PAPERLESS_TOKEN"])
    clip = LazyClip()
    while True:
        try:
            runOnce(args, immich, paperless, clip, env["SLACK_WEBHOOK_URL"],
                    env["PAPERLESS_URL"])
        except requests.RequestException as e:
            logging.error("Poll failed, will retry: %s", e)
        if not args.interval:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
