import pytest

from clients import formatMessage, parseDocumentId


def testParseDocumentId() -> None:
    assert parseDocumentId({"related_document_ids": [158], "result_data": None}) == 158
    assert parseDocumentId({"related_document": "7"}) == 7
    assert parseDocumentId({"result": "Success. New document id 42 created"}) == 42
    with pytest.raises(RuntimeError):
        parseDocumentId({"result": "nope"})


def testFormatMessageTruncates() -> None:
    msg = formatMessage({"title": "Gas bill", "content": "x " * 1000, "tagNames": ["bill"]},
                        "https://p/documents/1", "https://i/photos/abc")
    assert "<https://p/documents/1|Gas bill>" in msg and msg.endswith("...")
    assert "<https://i/photos/abc|photo in Immich>" in msg
    assert "Tags: bill" in msg


def _png(arr) -> bytes:
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def testDocumentScores() -> None:
    import numpy as np

    from documentness import scoreDocument
    page = np.full((800, 600, 3), 245, dtype=np.uint8)
    for y in range(40, 760, 24):
        page[y:y + 8, 50:520] = 20
    scenery = np.random.default_rng(1).integers(0, 255, (800, 600, 3), dtype=np.uint8)
    assert scoreDocument(_png(page)).score == 1.0
    assert scoreDocument(_png(scenery)).score <= 0.5


def testSetJpegDpi() -> None:
    import io

    from PIL import Image

    from clients import setJpegDpi
    img = Image.new("RGB", (300, 400), "white")
    exif = img.getexif()
    exif[0x011A] = exif[0x011B] = 72  # what phones write
    exif[0x0110] = "Pixel 10a"        # Model: must survive
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif.tobytes())  # no dpi=: EXIF only, like a phone

    out = Image.open(io.BytesIO(setJpegDpi(buf.getvalue())))
    assert out.info["dpi"] == (300, 300)
    assert out.getexif()[0x011A] == 300 and out.getexif()[0x0110] == "Pixel 10a"
    assert out.size == (300, 400)
    png = io.BytesIO()
    img.save(png, "PNG")
    assert setJpegDpi(png.getvalue()) == png.getvalue()


def testFileWithRetry(monkeypatch) -> None:
    from datetime import UTC, datetime
    from typing import cast

    import bot
    from clients import ImmichClient, PaperlessClient
    # processAsset is stubbed out, so the clients are never used.
    noImmich, noPaperless = cast(ImmichClient, None), cast(PaperlessClient, None)
    sent: list[str] = []
    monkeypatch.setattr(bot, "reportFailure", lambda asset, error, url: sent.append(str(error)))
    asset = {"id": "a1", "originalFileName": "bill.jpg"}

    def uploadFails(*args: object) -> None:
        raise bot.UploadError("502 Bad Gateway")

    monkeypatch.setattr(bot, "processAsset", uploadFails)
    retry: dict[str, str] = {}
    bot.fileWithRetry(asset, retry, noImmich, noPaperless, "", "")
    assert "a1" in retry and not sent                     # first failure: queued, no Slack
    retry["a1"] = "2026-01-01T00:00:00+00:00"             # failing for longer than a day
    bot.fileWithRetry(asset, retry, noImmich, noPaperless, "", "")
    assert retry == {} and "gave up" in sent[0]           # dropped, Slack told once

    def taskFails(*args: object) -> None:
        raise RuntimeError("It is a duplicate")

    monkeypatch.setattr(bot, "processAsset", taskFails)
    bot.fileWithRetry(asset, retry, noImmich, noPaperless, "", "")
    assert retry == {} and "duplicate" in sent[1]         # after upload: never retried

    monkeypatch.setattr(bot, "processAsset", lambda *args: None)
    retry = {"a1": datetime.now(UTC).isoformat()}
    bot.fileWithRetry(asset, retry, noImmich, noPaperless, "", "")
    assert retry == {} and len(sent) == 2                 # success clears the retry


def testReviewParseLog(tmp_path) -> None:
    from review import group, parseLog
    log = tmp_path / "dry.log"
    log.write_text(
        "INFO:root:a.jpg score=0.00 clip=None skip {'p95': 1.0} id=11111111-aaaa\n"
        "INFO:root:Loading CLIP model\n"
        "INFO:root:PXL_1.MP.jpg score=0.75 clip=0.992 DOCUMENT {'p95': 160.0, 'lines': 3.0}"
        " top='a photo of a paper form' id=22222222-bbbb\n"
        "INFO:root:b.jpg score=0.50 clip=0.31 skip {'p95': 2.0} top='a photo of a map'"
        " id=33333333-cccc\n")
    photos = parseLog(str(log))
    assert [p.name for p in photos] == ["PXL_1.MP.jpg", "b.jpg"]   # clip=None skipped
    assert photos[0].assetId == "22222222-bbbb" and photos[0].top == "a photo of a paper form"
    assert [group(p) for p in photos] == ["filed", "rejected"]


def testImmichMetadata() -> None:
    from bot import immichMetadata
    pixel = {"id": "22f39ec8", "localDateTime": "2024-11-12T19:41:25.000Z",
             "exifInfo": {"make": "Google", "model": "Pixel 7a", "city": "Springfield",
                          "state": "Illinois", "country": "USA"}}
    assert immichMetadata(pixel, "https://immich.example.com/") == {
        "Immich photo": ("url", "https://immich.example.com/photos/22f39ec8"),
        "Photo taken": ("date", "2024-11-12"),
        "Camera": ("string", "Google Pixel 7a"),
        "Photo location": ("string", "Springfield, Illinois, USA")}
    bare = {"id": "e04b16dd", "exifInfo": None}           # retry path, no EXIF: link only
    assert immichMetadata(bare, "https://i") == {
        "Immich photo": ("url", "https://i/photos/e04b16dd")}


def testIsDocument() -> None:
    from bot import isDocument
    assert isDocument(0.75, 0.45)       # strong pixel score: CLIP 0.4 is enough
    assert not isDocument(0.75, 0.35)
    assert isDocument(0.5, 0.85)        # weak pixel score: CLIP must reach 0.8
    assert not isDocument(0.5, 0.7)
