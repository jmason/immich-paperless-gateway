# immich-paperless-gateway

A bot that finds photos of documents in Immich, and files them in Paperless-ngx.

Take a photo of a letter, bill, form or receipt with your phone. Immich uploads it. The bot finds
it -- without any manual work -- and sends it to Paperless-ngx for OCR and auto-tagging.

You do not have to sort photos into an album. The bot looks at every new camera photo, and
decides by itself.

It posts to a Slack channel twice: once when Paperless accepts the photo, and again with the
title, tags and the first 500 characters of text when the document is filed.

## How it decides

Each new image goes through three checks. Each check is more expensive than the one before,
so the bot runs the next check only on the images that pass:

1. **Camera EXIF** (`bot.py`, `isCameraPhoto`): the photo must have a camera maker in its
   EXIF. This discards screenshots and downloaded images, which sometimes look like documents.

2. **Pixel statistics** (`documentness.py`): four checks on the preview image, worth one
   point each: a paper-white majority, low colour saturation, 1-25% dark "ink" pixels made of
   thin strokes, and alternating rows of text. A photo must score 2 of 4 (`--threshold 0.5`).
   About 14% of camera photos pass, at least for my camera roll.

3. **CLIP** (`clipcheck.py`): a local ViT-B-16 model compares the image with text prompts
   such as "a printed letter" or "a bill" and others such as "a computer screen", "a page in
   a book", "a restaurant menu" or "a museum label". The CLIP probability is the share the
   document prompts get. A photo with 3 or 4 pixel points is filed at CLIP 0.4 or more
   (`--clip-threshold`); one with only 2 points needs CLIP 0.8 (`--weak-clip-threshold`).
   The rule is `isDocument` in `bot.py`.

Why three stages: pixel statistics alone also accept pictures of statues, guidebook pages and
photos of screens. CLIP is accurate, but it is slow without a GPU. The pixel check keeps CLIP to
about one photo in seven.

The thresholds are configured to favour filing too much over missing documents: a stray document
is easy to delete in Paperless, while a missed one is never seen.

On 776 hand-labelled 2025-2026 photos (93 documents), the rule files 88 documents and 14
non-documents: precision 86%, recall 95%.

Before upload, the bot sets JPEGs to 300 DPI (`clients.py`, `setJpegDpi`). Phones write
72 DPI by default, and Paperless trusts it, so a 3000x4000 photo became a 42x55 inch PDF page.
`PAPERLESS_OCR_IMAGE_DPI` does not help: Paperless uses it only when an image has no DPI value
at all. The re-save keeps the original JPEG quantization tables, EXIF and colour profile.

It drops the short video that Google Pixel "motion photos" (`.MP.jpg`) carry after the image.

After Paperless files a document, the bot sets these custom fields from Immich (it creates
the fields on first use, and skips any Immich has no value for):

| Field          | Type | Example                                        |
|----------------|------|------------------------------------------------|
| Immich photo   | URL  | `https://immich.example.com/photos/<asset id>` |
| Photo taken    | date | 2024-11-12 (local date the photo was taken)    |
| Camera         | text | Google Pixel 7a                                |
| Photo location | text | Springfield, Illinois, USA                     |

The bot does not set the Paperless "created" date: Paperless reads that from the document
text, which is usually the date that matters. If setting the fields fails, the document stays
filed and the Slack post still goes out; the log gets a warning.

The bot runs no OCR itself -- Paperless does the OCR. (Immich's OCR data was tried as a filter,
but it misses rotated pages.)

## Setup

Dependencies: [uv](https://docs.astral.sh/uv/).

`bot.py` lists its Python dependencies inline (requests, numpy, pillow, open_clip_torch, CPU-only
torch), and uv installs them on the first run. The first run also downloads the CLIP weights,
about 600 MB, to `~/.cache/huggingface`.

Things you need to do:

1. In Immich, create an API key (Account Settings, API Keys) that can search and read assets.
2. In Paperless-ngx, create an API token (My Profile, API Auth Token).
3. (Optionally:) in Paperless-ngx, set the matching algorithm of the tags you want applied
   to "Auto". Paperless learns from the documents you have already tagged.
4. In Slack, create an incoming webhook for the channel and copy the URL.
5. Create `.env` next to `bot.py` and `chmod 600` it:

   ```
   IMMICH_URL=https://immich.example.com
   IMMICH_API_KEY=...
   PAPERLESS_URL=https://paperless.example.com
   PAPERLESS_TOKEN=...
   SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
   ```

## Usage

Load the environment first:

```
set -a; . ./.env; set +a
```

Show what the bot would file, without uploading, posting or saving state:

```
./bot.py --dry-run --state /dev/null/none --since 2026-11-01T00:00:00Z
```

Each image gets a log line with its pixel score, its CLIP probability and the decision.
When the pixel check passed, the line also shows the best-matching CLIP prompt, which tells
you what CLIP took a rejected document for:

```
INFO:root:PXL_20261210_132417784.jpg score=0.75 clip=0.992 DOCUMENT {...} top='a photo of a paper form'
```

The CLIP model loads only when the first candidate turns up, so a poll that finds no
candidate takes a few seconds and little memory.

Run once, for cron. The first run without `--since` starts from now and does not back-fill:

```
./bot.py
```

Back-fill from a date, then continue from where it stopped on later runs:

```
./bot.py --since 2025-01-01T00:00:00Z
```

Poll forever, every 5 minutes:

```
./bot.py --interval 300
```

File specific photos by Immich asset id, skipping the classifier, for documents the bot
missed or photos uploaded before its start point. It uses the same upload path (300 DPI,
metadata, Slack) and does not touch `state.json`:

```
./fileassets.py ids.txt     # one asset id per line
```

## Tuning the classifier

Build a review page from a dry run, correct the checkboxes, and export `labels.txt`:

```
./bot.py --dry-run --state /dev/null/none --since 2025-01-01T00:00:00Z > review.log 2>&1
./review.py review.log review.html
```

The page embeds thumbnails of your documents: keep it local. `.gitignore` excludes it,
`labels.txt`, the logs and `state.json`, because they name your photos.

## Deployment

The bot is safe to run every minute from cron. It locks `state.json.lock` (next to the state file)
while it runs. A run that finds a document waits several minutes for Paperless OCR. Without the
lock, the next cron runs would read the same `state.json` and upload the same photo again. With
it, they log "Another run holds ..." and exit at once. 

A run with nothing new takes about 8 seconds.

## State

`state.json` holds the upload time of the last image handled and the IDs of the last 1000
images seen. The bot saves it after each image, so you can stop the bot at any time. To
process everything again, delete `state.json` and run with `--since`.

Immich requests retry 4 times with backoff. If a download still fails, the pass stops at
that photo and the next pass starts from it again, so a network problem never skips a photo.

If Paperless does not accept an upload (for example a 502 while it restarts), the photo goes
into `retry` in `state.json` with the time of the first failure. Each run tries those photos
again first. After 24 hours the bot gives up and posts one Slack warning. Failures after
Paperless accepted the file (OCR timeout, a duplicate, a failed read-back) are reported once
and not retried, because a retry could file the document twice.

## Tests

```
uv run --no-project --with requests --with numpy --with pillow --with pytest pytest -q
```

Lint and type-check (settings in `pyproject.toml`):

```
uvx ruff check .
uvx mypy *.py
```

The tests cover the Paperless task parser, the Slack message, and the pixel scoring on
synthetic images. They do not load CLIP.

## Known limits

- Camera photos whose EXIF was stripped, for example photos received by WhatsApp, are
  skipped.

- The pixel "lines" check expects an upright page. A tilted page loses that point but can
  still pass on the other three.

- Paperless titles documents after the file name (`PXL_...`) unless a Paperless workflow
  renames them.

- CLIP still misses documents with big coloured blocks: most remaining misses have "a flyer
  or leaflet" as their best match, for example a phone bill photographed sideways.

- Immich can hold two different files under the same file name. If both look like
  documents, both are filed.

## License

Apache License 2.0. See `LICENSE`.
