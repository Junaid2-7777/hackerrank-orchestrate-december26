"""Creative inspection: a single image as-is, a carousel as one labelled contact sheet of its cards (or up to
MAX_CARDS chosen cards at full size), videos as one contact sheet of timestamped frames (via ffmpeg). Every view
fits in one or a few images, which matters for endpoints that cap the images in a request."""
from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .data import REPO_ROOT, Store

CACHE_DIR = REPO_ROOT / ".cache" / "frames"
MAX_SIDE = 768
MAX_FRAMES = 8
DEFAULT_FRAMES = 6
MAX_CARDS = 3          # cards shown at full size in one call; the rest of a carousel is seen on its contact sheet
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".m4v"}

_CLOCK = re.compile(r"(?:(\d+):)?(\d+):(\d+(?:\.\d*)?)")
_SECONDS = re.compile(r"([-+]?\d+(?:\.\d*)?|[-+]?\.\d+)\s*(?:s|secs?|seconds?)?")


def parse_seconds(value, name: str) -> float | None:
    """A timestamp argument in seconds. Accepts numbers, "4.5", "4.5s" and clock times such as "0:04" or "00:03.250"."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number of seconds, got {value!r}")
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        clock, plain = _CLOCK.fullmatch(text), _SECONDS.fullmatch(text)
        if clock:
            hours, minutes, secs = clock.groups()
            seconds = int(hours or 0) * 3600 + int(minutes) * 60 + float(secs)
        elif plain:
            seconds = float(plain.group(1))
        else:
            raise ValueError(f"{name} must be a number of seconds or mm:ss, got {value!r}")
    else:
        raise ValueError(f"{name} must be a number of seconds, got {value!r}")
    if not math.isfinite(seconds):
        raise ValueError(f"{name} must be a finite number of seconds, got {value!r}")
    return seconds


def parse_frames(value) -> int:
    """How many frames to sample. Missing or 0 means the default; the result is clamped to 1..MAX_FRAMES by the caller."""
    if value is None or value == 0 or (isinstance(value, str) and not value.strip()):
        return DEFAULT_FRAMES
    if isinstance(value, bool):
        raise ValueError(f"frames must be a whole number from 1 to {MAX_FRAMES}, got {value!r}")
    try:
        number = float(value.strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"frames must be a whole number from 1 to {MAX_FRAMES}, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"frames must be a whole number from 1 to {MAX_FRAMES}, got {value!r}")
    return int(number) or DEFAULT_FRAMES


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
    try:
        res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=60)
        duration = float(res.stdout.strip())
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None
    return duration if math.isfinite(duration) and duration > 0 else None


def _readable_jpeg(data: bytes) -> bool:
    """Decode the whole image. Image.verify() passes a truncated JPEG; load() does not."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
        return True
    except Exception:  # noqa: BLE001 - PIL raises OSError, SyntaxError or ValueError for damaged files
        return False


def frame_at(path: Path, seconds: float) -> bytes | None:
    """One JPEG frame at `seconds` from the start of the original video.

    Frames are cached on disk. The cache is best effort: a damaged cached file is
    deleted and extracted again, and a new file is written under a temporary name
    and renamed, so an interrupted write never leaves a partial frame behind.
    """
    key = hashlib.sha1(f"{path.name}|{seconds:.3f}|{MAX_SIDE}".encode()).hexdigest()[:20]
    cached = CACHE_DIR / f"{key}.jpg"
    try:
        data = cached.read_bytes() if cached.exists() else None
    except OSError:
        data = None
    if data is not None:
        if _readable_jpeg(data):
            return data
        try:
            cached.unlink()
        except OSError:
            pass
    if not shutil.which("ffmpeg"):
        return None
    try:
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
            capture_output=True, timeout=120)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if res.returncode != 0 or not res.stdout:
        return None
    try:
        data = _shrink(res.stdout)
    except Exception:  # noqa: BLE001 - ffmpeg wrote something PIL cannot read
        return None
    tmp = cached.with_name(f"{cached.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        os.replace(tmp, cached)
    except OSError:     # another worker holds the file open (Windows) or the cache is not writable: keep the frame in memory
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return data


def parse_cards(value, count: int) -> list[int]:
    """Card numbers (1 = first) from a list, one number, or text such as "1, 3". Each must be a card of the ad."""
    if value is None or (isinstance(value, str) and not value.strip()) or value == []:
        return []
    if isinstance(value, str):
        value = [v for v in re.split(r"[\s,;]+", value.strip().strip("[]")) if v]
    if not isinstance(value, list):
        value = [value]
    cards = []
    for v in value:
        try:
            if isinstance(v, bool):
                raise ValueError
            number = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"cards must be card numbers from 1 to {count}, got {v!r}") from None
        if not math.isfinite(number) or number != int(number) or not 1 <= number <= count:
            raise ValueError(f"cards must be card numbers from 1 to {count}, got {v!r}")
        cards.append(int(number))
    cards = list(dict.fromkeys(cards))
    if len(cards) > MAX_CARDS:
        raise ValueError(f"at most {MAX_CARDS} cards can be shown at full size in one call, got {len(cards)}")
    return cards


def contact_sheet(frames: list[tuple[float | str, bytes]], cell: int = 360) -> bytes:
    """Tile frames into one JPEG. A float label is a timestamp ("#1  00:03.5"); a string label is written as given
    ("card 2 (...-02.jpg)"). Keeps a video or a carousel to one image per call, which matters for endpoints that cap
    the number of images in a request."""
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
        label = t if isinstance(t, str) else f"#{i + 1}  {_stamp(t)}"
        draw.text((x + 6, y + 3), label, fill="white", font=font)
        sheet.paste(im, (x, y + label_h))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _stamp(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}".rstrip("0").rstrip(".")


def _card_label(n: int, name: str, width: int = 30) -> str:
    short = name if len(name) <= width else "..." + name[-(width - 3):]
    return f"card {n} ({short})"


def inspect(store: Store, campaign_id: str, ad_id: str, start_s: float | None = None, end_s: float | None = None,
            frames: int | None = None, cards=None) -> tuple[list[dict], dict]:
    """Content blocks showing the ad's creative, plus a small summary for the trace.

    A video is one contact sheet of frames. An ad with several images (a carousel) is one contact sheet with each
    card labelled "card N (file)", or, with `cards`, those cards (at most MAX_CARDS) at full size. A single image is
    shown as it is."""
    ad = store.ads.get(ad_id)
    if ad is None or ad["campaign_id"] != campaign_id:
        return [{"type": "text", "text": f"{ad_id} is not an ad of {campaign_id}."}], {"error": "unknown ad"}
    try:
        start_s, end_s, frames = parse_seconds(start_s, "start_s"), parse_seconds(end_s, "end_s"), parse_frames(frames)
    except ValueError as exc:
        return [{"type": "text", "text": f"{exc}. Call inspect_creative again with start_s and end_s in seconds (e.g. 4.5) "
                                         f"and frames as a whole number."}], {"ad_id": ad_id, "error": str(exc)}
    blocks: list[dict] = [{"type": "text", "text": f"{ad_id} [{ad['brand']}, {ad['ad_source']}] CTA: {ad['cta']}\nCopy: {ad['ad_copy']}"}]
    summary = {"ad_id": ad_id, "media": [], "frames": []}
    paths = store.media_paths(ad_id)
    if not paths:
        blocks.append({"type": "text", "text": "This ad has no image or video. It ran as text only."})
        return blocks, summary
    stills = [p for p in paths if p.suffix.lower() not in VIDEO_SUFFIXES]
    try:
        chosen = parse_cards(cards, len(stills)) if len(stills) > 1 else []
    except ValueError as exc:
        return [{"type": "text", "text": f"{exc}. Call inspect_creative again without cards to see every card on one sheet."}], \
            {"ad_id": ad_id, "error": str(exc)}
    if len(stills) > 1:
        summary["cards"] = chosen or list(range(1, len(stills) + 1))
    carousel_done = False
    for path in paths:
        rel = path.relative_to(store.dataset).as_posix()
        summary["media"].append(rel)
        if len(stills) > 1 and path in stills:
            if not carousel_done:
                blocks += _carousel_blocks(store, stills, chosen)
                carousel_done = True
            continue
        if not path.exists():
            blocks.append({"type": "text", "text": f"Media file {rel} is missing."})
            continue
        if path.suffix.lower() in VIDEO_SUFFIXES:
            duration = probe_duration(path)
            if duration is None:
                blocks.append({"type": "text", "text": f"Video {rel}: ffmpeg/ffprobe is not available or could not read the file, "
                                                       "so frames cannot be shown."})
                continue
            lo = max(0.0, start_s if start_s is not None else 0.0)
            hi = min(duration, end_s if end_s is not None else duration)
            if hi <= lo:
                hi = min(duration, lo + 1.0)
            n = max(1, min(MAX_FRAMES, frames))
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


def _carousel_blocks(store: Store, stills: list[Path], chosen: list[int]) -> list[dict]:
    """A carousel: the chosen cards at full size, or every card on one labelled contact sheet."""
    names = [p.name for p in stills]
    if chosen:
        blocks: list[dict] = []
        for n in chosen:
            path = stills[n - 1]
            if not path.exists():
                blocks.append({"type": "text", "text": f"Card {n} ({names[n - 1]}) is missing."})
                continue
            blocks.append({"type": "text", "text": f"Card {n} of {len(stills)} ({names[n - 1]}):"})
            blocks.append(_jpeg_block(_shrink(path.read_bytes())))
        return blocks
    tiles, missing = [], []
    for n, path in enumerate(stills, 1):
        try:
            tiles.append((_card_label(n, path.name), _shrink(path.read_bytes())))
        except (OSError, ValueError):
            missing.append(f"card {n} ({path.name})")
    listing = "; ".join(f"card {n} = {name}" for n, name in enumerate(names, 1))
    text = (f"Carousel of {len(stills)} cards in one contact sheet, read left to right, top to bottom: {listing}. "
            f"Pass cards (up to {MAX_CARDS} numbers) to see cards at full size.")
    if missing:
        text += f" Could not be read: {', '.join(missing)}."
    blocks = [{"type": "text", "text": text}]
    if tiles:
        blocks.append(_jpeg_block(contact_sheet(tiles, cell=384)))
    return blocks
