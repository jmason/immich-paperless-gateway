"""Thin clients for Immich, Paperless-ngx and a Slack incoming webhook.

Pre-conditions: every URL is a base URL without a trailing path (https://host); tokens are valid.
"""

import io
import re
import time

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TIMEOUT = 60


class ImmichClient:
    """Lists new image assets and downloads them.

    Requests retry 4 times with backoff (2, 4, 8, 16 s) on connection resets, timeouts
    and 5xx: a full-library pass made about 5 failed downloads in 5,000 without this.
    Every call here is read-only, so retrying the search POST is safe.
    """

    def __init__(self, baseUrl: str, apiKey: str) -> None:
        self.baseUrl = baseUrl.rstrip("/")
        self.headers = {"x-api-key": apiKey}
        self.session = requests.Session()
        retry = Retry(total=4, backoff_factor=2, status_forcelist=(500, 502, 503, 504),
                      allowed_methods=None)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))

    def listImagesSince(self, since: str) -> list[dict]:
        """Return image asset dicts uploaded after the ISO timestamp, oldest upload first.

        Immich's "order" sorts by date taken, not upload date, so sort here: the caller
        saves the last createdAt as its resume point.
        """
        assets: list[dict] = []
        page: str | None = "1"
        while page:
            r = self.session.post(f"{self.baseUrl}/api/search/metadata", headers=self.headers,
                              json={"type": "IMAGE", "createdAfter": since, "order": "asc",
                                    "withExif": True, "size": 250, "page": int(page)},
                              timeout=TIMEOUT)
            r.raise_for_status()
            block = r.json()["assets"]
            assets += block["items"]
            page = block.get("nextPage")
        return sorted(assets, key=lambda a: a["createdAt"])

    def getAsset(self, assetId: str) -> dict | None:
        """Return the asset dict, or None if Immich no longer has it."""
        r = self.session.get(f"{self.baseUrl}/api/assets/{assetId}", headers=self.headers,
                             timeout=TIMEOUT)
        if r.status_code in (400, 404):  # Immich answers 400 for an unknown or deleted id
            return None
        r.raise_for_status()
        return r.json()

    def downloadThumbnail(self, assetId: str, size: str = "preview") -> bytes:
        """Return a JPEG rendition: size is 'preview' (about 1440px) or 'fullsize'."""
        r = self.session.get(f"{self.baseUrl}/api/assets/{assetId}/thumbnail",
                         params={"size": size}, headers=self.headers, timeout=TIMEOUT)
        r.raise_for_status()
        return r.content

    def downloadOriginal(self, assetId: str) -> bytes:
        """Return the original file bytes of an asset."""
        r = self.session.get(f"{self.baseUrl}/api/assets/{assetId}/original",
                         headers=self.headers, timeout=TIMEOUT)
        r.raise_for_status()
        return r.content


class PaperlessClient:
    """Uploads documents and reads back the OCR result."""

    def __init__(self, baseUrl: str, token: str) -> None:
        self.baseUrl = baseUrl.rstrip("/")
        self.headers = {"Authorization": f"Token {token}"}

    def upload(self, fileName: str, data: bytes) -> str:
        """Queue a document for consumption, with JPEGs set to 300 DPI; return the task id."""
        r = requests.post(f"{self.baseUrl}/api/documents/post_document/",
                          headers=self.headers,
                          files={"document": (fileName, setJpegDpi(data))},
                          timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    def waitForDocumentId(self, taskId: str, maxSeconds: int = 600) -> int:
        """Poll the task until done; return the new document id.

        Raises RuntimeError on task failure (including duplicates) or timeout.
        """
        deadline = time.monotonic() + maxSeconds
        while time.monotonic() < deadline:
            r = requests.get(f"{self.baseUrl}/api/tasks/", params={"task_id": taskId},
                             headers=self.headers, timeout=TIMEOUT)
            r.raise_for_status()
            body = r.json()
            tasks = body["results"] if isinstance(body, dict) else body  # 3.x pages; 2.x lists
            if tasks:
                task = tasks[0]
                status = task["status"].upper()  # 3.x lowercase; 2.x uppercase
                if status == "SUCCESS":
                    return parseDocumentId(task)
                if status in ("FAILURE", "REVOKED"):
                    detail = task.get("result_data") or task.get("result")
                    raise RuntimeError(f"Paperless task {taskId} failed: {detail}")
            time.sleep(5)
        raise RuntimeError(f"Paperless task {taskId} not finished after {maxSeconds}s")

    def customFieldId(self, name: str, dataType: str) -> int:
        """Return the id of the custom field called name, creating it with dataType if needed.

        dataType is a Paperless type such as "string", "url" or "date". Ids are cached for
        the life of this client.
        """
        if not hasattr(self, "fieldIds"):
            r = requests.get(f"{self.baseUrl}/api/custom_fields/", params={"page_size": 1000},
                             headers=self.headers, timeout=TIMEOUT)
            r.raise_for_status()
            self.fieldIds = {f["name"]: f["id"] for f in r.json()["results"]}
        if name not in self.fieldIds:
            r = requests.post(f"{self.baseUrl}/api/custom_fields/", headers=self.headers,
                              json={"name": name, "data_type": dataType}, timeout=TIMEOUT)
            r.raise_for_status()
            self.fieldIds[name] = r.json()["id"]
        return self.fieldIds[name]

    def setCustomFields(self, docId: int, values: dict[str, tuple[str, object]]) -> None:
        """Set custom fields on a document by name, creating missing fields.

        values maps field name to (Paperless data type, value), for example
        {"Camera": ("string", "Google Pixel 7a")}. Fields the document already has, for
        example from a Paperless workflow, are kept: PATCH replaces the whole list.
        """
        wanted = {self.customFieldId(name, dataType): value
                  for name, (dataType, value) in values.items()}
        r = requests.get(f"{self.baseUrl}/api/documents/{docId}/",
                         params={"fields": "custom_fields"}, headers=self.headers,
                         timeout=TIMEOUT)
        r.raise_for_status()
        merged = {f["field"]: f["value"] for f in r.json()["custom_fields"]} | wanted
        r = requests.patch(f"{self.baseUrl}/api/documents/{docId}/", headers=self.headers,
                           json={"custom_fields": [{"field": k, "value": v}
                                                   for k, v in merged.items()]},
                           timeout=TIMEOUT)
        r.raise_for_status()

    def getDocument(self, docId: int) -> dict:
        """Return the document with tag names under 'tagNames'."""
        r = requests.get(f"{self.baseUrl}/api/documents/{docId}/", headers=self.headers,
                         timeout=TIMEOUT)
        r.raise_for_status()
        doc = r.json()
        names = []
        for tagId in doc.get("tags", []):
            t = requests.get(f"{self.baseUrl}/api/tags/{tagId}/", headers=self.headers,
                             timeout=TIMEOUT)
            t.raise_for_status()
            names.append(t.json()["name"])
        doc["tagNames"] = names
        return doc


def setJpegDpi(data: bytes, dpi: int = 300) -> bytes:
    """Return the JPEG with its resolution set to dpi; other formats are returned unchanged.

    Phones write 72 DPI, which Paperless trusts: a 3000x4000 photo becomes a 42x55 inch PDF
    page. PAPERLESS_OCR_IMAGE_DPI only applies when an image has no DPI at all. At 300 DPI
    that photo is a 10x13 inch page.

    Sets both the JFIF density and the EXIF XResolution/YResolution, because phone JPEGs often
    have no JFIF header and readers then fall back to EXIF. quality="keep" reuses the original
    quantization tables, so the re-encode costs almost nothing in quality.

    Example:
        Image.open(io.BytesIO(setJpegDpi(phoneJpeg))).info["dpi"]  # (300.0, 300.0)
    """
    img = Image.open(io.BytesIO(data))
    if img.format != "JPEG":
        return data
    exif = img.getexif()
    exif[0x011A] = exif[0x011B] = dpi  # XResolution, YResolution
    exif[0x0128] = 2                   # ResolutionUnit: inches
    out = io.BytesIO()
    img.save(out, "JPEG", quality="keep", subsampling="keep", dpi=(dpi, dpi),
             exif=exif.tobytes(), icc_profile=img.info.get("icc_profile"))
    return out.getvalue()


def parseDocumentId(task: dict) -> int:
    """Extract the document id from a finished Paperless task dict.

    Paperless 3.x has related_document_ids; 2.x has related_document; older versions only say
    "Success. New document id 42 created" in result.
    """
    if task.get("related_document_ids"):
        return int(task["related_document_ids"][0])
    if task.get("related_document"):
        return int(task["related_document"])
    m = re.search(r"document id (\d+)", task.get("result") or "")
    if not m:
        raise RuntimeError(f"No document id in task: {task}")
    return int(m.group(1))


def formatMessage(doc: dict, docUrl: str, photoUrl: str, maxChars: int = 500) -> str:
    """Build the Slack text for a newly filed document, linking it and its Immich photo."""
    content = " ".join((doc.get("content") or "").split())
    if len(content) > maxChars:
        content = content[:maxChars] + "..."
    tags = ", ".join(doc.get("tagNames") or []) or "none"
    return (f":page_facing_up: New scanned document: <{docUrl}|{doc['title']}>"
            f" (<{photoUrl}|photo in Immich>)\n"
            f"Tags: {tags}\n>{content or '(no text found)'}")


def postToSlack(webhookUrl: str, text: str) -> None:
    """Post text to a Slack incoming webhook."""
    r = requests.post(webhookUrl, json={"text": text}, timeout=TIMEOUT)
    r.raise_for_status()
