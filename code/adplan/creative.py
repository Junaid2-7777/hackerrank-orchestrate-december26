"""Creative inspection: images as-is, videos as timestamped frames (via ffmpeg)."""
from __future__ import annotations

import base64
import hashlib
import io
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .data import REPO_ROOT, Store

CACHE_DIR = REPO_ROOT / ".cache" / "frames"
MAX_SIDE = 768
MAX_FRAMES = 8
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".m4v"}


def _jpeg_block(data: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(data).decode("ascii")}}


def _shrink(data: bytes) -> bytes:
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def probe_duration(path: Path) -> float | None:
    if not shutil.which("ffprobe"):
        return None
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, timeout=60)
    try:
        return float(res.stdout.strip())
    except ValueError:
        return None


def frame_at(path: Path, seconds: float) -> bytes | None:
    """One JPEG frame at `seconds` from the start of the original video."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{path.name}|{seconds:.3f}|{MAX_SIDE}".encode()).hexdigest()[:20]
    cached = CACHE_DIR / f"{key}.jpg"
    if cached.exists():
        return cached.read_bytes()
    if not shutil.which("ffmpeg"):
        return None
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        capture_output=True, timeout=120)
    if res.returncode != 0 or not res.stdout:
        return None
    data = _shrink(res.stdout)
    cached.write_bytes(data)
    return data


def contact_sheet(frames: list[tuple[float, bytes]], cell: int = 360) -> bytes:
    """Tile frames into one JPEG, each labelled with its timestamp. Keeps a video to one image per call,
    which matters for endpoints that cap the number of images in a request."""
    tiles = []
    for t, data in frames:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img.thumbnail((cell, cell))
        tiles.append((t, img))
    cols = min(len(tiles), 4 if len(tiles) > 6 else 3)
    rows = -(-len(tiles) // cols)
    tw = max(im.width for _, im in tiles)
    th = max(im.height for _, im in tiles)
    label_h = 22
    sheet = Image.new("RGB", (cols * tw + (cols - 1) * 4, rows * (th + label_h) + (rows - 1) * 4), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:          # Pillow without sized default fonts
        font = ImageFont.load_default()
    for i, (t, im) in enumerate(tiles):
        x, y = (i % cols) * (tw + 4), (i // cols) * (th + label_h + 4)
        draw.rectangle([x, y, x + tw - 1, y + label_h - 1], fill="black")
        draw.text((x + 6, y + 3), f"#{i + 1}  {_stamp(t)}", fill="white", font=font)
        sheet.paste(im, (x, y + label_h))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _stamp(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}".rstrip("0").rstrip(".")


def inspect(store: Store, campaign_id: str, ad_id: str, start_s: float | None = None, end_s: float | None = None,
            frames: int | None = None) -> tuple[list[dict], dict]:
    """Content blocks showing the ad's creative, plus a small summary for the trace."""
    ad = store.ads.get(ad_id)
    if ad is None or ad["campaign_id"] != campaign_id:
        return [{"type": "text", "text": f"{ad_id} is not an ad of {campaign_id}."}], {"error": "unknown ad"}
    blocks: list[dict] = [{"type": "text", "text": f"{ad_id} [{ad['brand']}, {ad['ad_source']}] CTA: {ad['cta']}\nCopy: {ad['ad_copy']}"}]
    summary = {"ad_id": ad_id, "media": [], "frames": []}
    paths = store.media_paths(ad_id)
    if not paths:
        blocks.append({"type": "text", "text": "This ad has no image or video. It ran as text only."})
        return blocks, summary
    for path in paths:
        rel = path.relative_to(store.dataset).as_posix()
        summary["media"].append(rel)
        if not path.exists():
            blocks.append({"type": "text", "text": f"Media file {rel} is missing."})
            continue
        if path.suffix.lower() in VIDEO_SUFFIXES:
            duration = probe_duration(path)
            if duration is None:
                blocks.append({"type": "text", "text": f"Video {rel}: ffmpeg/ffprobe is not available, so frames cannot be shown."})
                continue
            lo = max(0.0, float(start_s) if start_s is not None else 0.0)
            hi = min(duration, float(end_s) if end_s is not None else duration)
            if hi <= lo:
                hi = min(duration, lo + 1.0)
            n = max(1, min(MAX_FRAMES, int(frames) if frames else 6))
            # Sample inside the window, away from the exact edges.
            times = [lo + (hi - lo) * (i + 0.5) / n for i in range(n)]
            blocks.append({"type": "text", "text": f"Video {rel}, duration {duration:.2f}s. Audio is not available to this tool. "
                                                   f"{n} frames from {_stamp(lo)} to {_stamp(hi)}, timestamps from the start of the original video:"})
            got = []
            for t in times:
                data = frame_at(path, t)
                if data is None:
                    blocks.append({"type": "text", "text": f"Frame at {_stamp(t)} could not be extracted."})
                    continue
                got.append((t, data))
                summary["frames"].append(round(t, 3))
            if got:
                listing = ", ".join(f"#{i + 1} at {_stamp(t)}" for i, (t, _) in enumerate(got))
                blocks.append({"type": "text", "text": f"One contact sheet, read left to right, top to bottom: {listing}."})
                blocks.append(_jpeg_block(contact_sheet(got)))
        else:
            blocks.append({"type": "text", "text": f"Image {rel}:"})
            blocks.append(_jpeg_block(_shrink(path.read_bytes())))
    return blocks, summary
