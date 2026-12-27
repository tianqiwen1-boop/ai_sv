"""Bounded image ingestion and mandatory beta output identification (CPU only)."""
from __future__ import annotations

import io
from pathlib import Path
import ipaddress
import json
import re
import socket
import time
from urllib.parse import urlsplit

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin

from app.config import DownloadConfig
from app.errors import NonRetryableError
from app.task_deadline import remaining_budget_seconds


_TENCENT_COS_GUANGZHOU_BUCKET_HOST = re.compile(
    r"^[a-z0-9][a-z0-9-]{0,62}-[0-9]{5,20}\.cos\.ap-guangzhou\.myqcloud\.com$"
)
_OBSERVED_TENCENT_COS_SERVICE_ADDRESSES = frozenset(
    {ipaddress.ip_address("169.254.0.47")}
)


def _address_allowed_for_host(host: str, address: str) -> bool:
    parsed = ipaddress.ip_address(address)
    if parsed.is_global:
        return True
    # Tencent COS default bucket domains use smart DNS and resolve to private
    # or link-local service addresses from same-region CVMs. The hostname is
    # still an exact server allowlist entry and HTTPS certificate validation
    # remains mandatory. Never extend this exception to arbitrary hosts.
    if not _TENCENT_COS_GUANGZHOU_BUCKET_HOST.fullmatch(host):
        return False
    # Fail closed for RFC1918, shared, and metadata/link-local destinations.
    # The single exception is the COS service address observed and recorded by
    # the RC2 Dev preflight. A DNS change must be reviewed before deployment.
    return parsed in _OBSERVED_TENCENT_COS_SERVICE_ADDRESSES


def validate_image_url(url: str, allowed_hosts: list[str]) -> str:
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise NonRetryableError("IMAGE_URL_UNSAFE") from exc
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or parsed.username or parsed.password or port not in (None, 443) or not host:
        raise NonRetryableError("IMAGE_URL_UNSAFE")
    if host not in allowed_hosts:
        raise NonRetryableError("IMAGE_HOST_NOT_ALLOWED")
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise NonRetryableError("PROVIDER_UNAVAILABLE") from exc
    if not addresses or any(
        not _address_allowed_for_host(host, address[4][0]) for address in addresses
    ):
        raise NonRetryableError("IMAGE_URL_UNSAFE")
    return host


def fetch_image(
    url: str,
    cfg: DownloadConfig,
    *,
    source: bool = True,
    deadline_epoch: float | None = None,
) -> bytes:
    # Exact configured trusted storage hosts only; redirects and proxy inheritance are disabled.
    validate_image_url(url, cfg.allowed_source_hosts if source else cfg.allowed_result_hosts)
    session = requests.Session()
    session.trust_env = False
    started = time.monotonic()
    operation_budget = min(float(cfg.timeout_seconds), remaining_budget_seconds(deadline_epoch))
    connect_timeout = min(10.0, max(0.001, operation_budget / 2.0))
    read_timeout = max(0.001, operation_budget - connect_timeout)
    try:
        with session.get(
            url,
            timeout=(connect_timeout, read_timeout),
            stream=True,
            allow_redirects=False,
        ) as resp:
            if resp.status_code != 200:
                raise NonRetryableError("PROVIDER_UNAVAILABLE")
            if int(resp.headers.get("Content-Length", "0")) > cfg.max_bytes:
                raise NonRetryableError("IMAGE_TOO_LARGE")
            data = bytearray()
            for chunk in resp.iter_content(65536):
                remaining_budget_seconds(deadline_epoch)
                if time.monotonic() - started > operation_budget:
                    raise NonRetryableError("PROVIDER_TIMEOUT")
                data.extend(chunk)
                if len(data) > cfg.max_bytes:
                    raise NonRetryableError("IMAGE_TOO_LARGE")
            return bytes(data)
    except requests.Timeout as exc:
        raise NonRetryableError("PROVIDER_TIMEOUT") from exc
    except (requests.RequestException, ValueError) as exc:
        raise NonRetryableError("PROVIDER_UNAVAILABLE") from exc
    finally:
        session.close()


def normalize_image(data: bytes, cfg: DownloadConfig) -> bytes:
    """Provider/display RGB copy; do not use as the authoritative pattern source."""
    return _normalize_image(data, cfg, preserve_alpha=False)


def normalize_pattern_source(data: bytes, cfg: DownloadConfig) -> bytes:
    """Private conversion PNG; V2 retains oriented pixels without display resizing."""
    return _normalize_image(data, cfg, preserve_alpha=True)


def require_generated_content(data: bytes) -> None:
    """Reject spatially empty generated output before adding any preview label.

    Only use on normalized output, not input images or persisted drawings.
    Exact channel extrema preserve even a one-level, one-pixel difference and
    uniform-colour silhouettes whose shape is carried by alpha.
    """
    with Image.open(io.BytesIO(data)) as image:
        extrema = image.convert("RGBA").getextrema()
    if extrema[3][1] == 0 or all(low == high for low, high in extrema):
        raise NonRetryableError("PROVIDER_EMPTY_RESULT")


def _normalize_image(data: bytes, cfg: DownloadConfig, *, preserve_alpha: bool) -> bytes:
    policy = cfg.pattern_source_policy
    if preserve_alpha and policy not in {"PATTERN_SOURCE_RESIZE_V1", "PATTERN_SOURCE_PIXEL_EXACT_V2"}:
        raise NonRetryableError("PATTERN_SOURCE_POLICY_INVALID")
    pixel_exact = preserve_alpha and policy == "PATTERN_SOURCE_PIXEL_EXACT_V2"
    # A canonical V2 image must fit Java's compiler as well as worker ingestion.
    # Display max_dimension remains a thumbnail target, not the source geometry.
    byte_limit = min(cfg.max_bytes, 10 * 1024 * 1024) if pixel_exact else cfg.max_bytes
    pixel_limit = min(cfg.max_pixels, 16_000_000) if pixel_exact else cfg.max_pixels
    if not data or len(data) > byte_limit:
        raise NonRetryableError("IMAGE_TOO_LARGE")
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in {"JPEG", "PNG", "WEBP"} or getattr(original, "n_frames", 1) != 1:
                raise NonRetryableError("IMAGE_INVALID")
            width, height = original.size
            if (min(width, height) < 32 or width * height > pixel_limit
                    or (pixel_exact and max(width, height) > 8192)):
                raise NonRetryableError("IMAGE_TOO_LARGE")
            original.load()
            oriented = ImageOps.exif_transpose(original).convert("RGBA")
            if not pixel_exact:
                oriented.thumbnail((cfg.max_dimension, cfg.max_dimension), Image.Resampling.LANCZOS)
            if preserve_alpha:
                clean = Image.new("RGBA", oriented.size)
                clean.paste(oriented)
                # Fully transparent pixels cannot carry invisible source RGB data.
                clear = clean.getchannel("A").point(lambda alpha: 255 if alpha == 0 else 0)
                clean.paste((0, 0, 0, 0), mask=clear)
            else:
                clean = Image.new("RGB", oriented.size, "white")
                clean.paste(oriented, mask=oriented.getchannel("A"))
            out = io.BytesIO()
            clean.save(out, format="PNG")  # New object: no source EXIF, GPS, text chunks.
            if preserve_alpha and out.tell() > byte_limit:
                raise NonRetryableError("IMAGE_TOO_LARGE")
            return out.getvalue()
    except NonRetryableError:
        raise
    except Exception as exc:
        raise NonRetryableError("IMAGE_INVALID") from exc


def preview_label_font(size: int):
    font = Path(__file__).with_name("assets") / "ai-preview-label.ttf"
    try:
        return ImageFont.truetype(str(font), size=size)
    except OSError:
        raise RuntimeError("AI_PREVIEW_LABEL_FONT_UNAVAILABLE") from None


def label_preview(data: bytes, cfg: DownloadConfig, *, task_id: str, provider: str) -> bytes:
    clean = normalize_image(data, cfg)
    with Image.open(io.BytesIO(clean)) as image:
        width = max(96, image.width)
        short_edge = min(width, image.height)
        margin = max(6, short_edge // 50)
        font = preview_label_font(max(18, (short_edge * 9 + 99) // 100))
        label = "AI 生成"
        left, top, right, bottom = font.getbbox(label)
        ink_width, ink_height = right - left, bottom - top
        strip = ink_height + margin * 2
        result = Image.new("RGB", (width, image.height + strip), "#171717")
        result.paste(image, ((width - image.width) // 2, 0))
        ImageDraw.Draw(result).text(((width - ink_width) // 2 - left, image.height + margin - top),
                                    label, font=font, fill="white")
        info = PngImagePlugin.PngInfo()
        info.add_text("AIGC", json.dumps({"Label": "1", "ContentProducer": "Bean Pattern / " + provider,
            "ProduceID": task_id, "ReservedCode1": "AI_DESIGN_PREVIEW", "ContentPropagator": "Bean Pattern",
            "PropagateID": task_id, "ReservedCode2": ""}, ensure_ascii=False))
        info.add_text("Description", "AI GENERATED. AI_DESIGN_PREVIEW. Results are for reference only.")
        output = io.BytesIO()
        result.save(output, format="PNG", pnginfo=info)
        return output.getvalue()
