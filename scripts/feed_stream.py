"""
Feed images into the image stream like a camera: one every few seconds.

    python scripts/feed_stream.py                                  the demo images, one every 3 s
    python scripts/feed_stream.py path/to/images --interval 1      any folder, subfolders included
    docker compose exec api python scripts/feed_stream.py          the same, inside the container

Images are copied, never moved. Start the stream on the Overview page to have
them filtered. Needs nothing but Python itself.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def drop(image: Path, inbox: Path) -> Path:
    """Copy an image into the inbox so that it only appears there once it is complete."""
    target, n = inbox / image.name, 1
    while target.exists():  # an image with this name is still waiting to be filtered
        target = inbox / f"{image.stem}_{n}{image.suffix}"
        n += 1
    part = target.with_name(target.name + ".part")  # the stream ignores this extension
    shutil.copyfile(image, part)
    part.rename(target)
    return target


def stream_hint(api: str) -> str | None:
    """What still has to be done before fed images are filtered, or None if all is well."""
    try:
        with urllib.request.urlopen(f"{api}/api/v2/stream/status", timeout=3) as response:
            state = json.load(response)["state"]
    except (OSError, ValueError, KeyError):
        return f"Could not reach the backend at {api}. Images will wait in the inbox."
    if state == "stopped":
        return "The stream is stopped. Images will wait in the inbox until you start it on the Overview page."
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Feed images into the image stream like a camera.")
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "data" / "demo" / "discovery_images",
                        help="folder of images, subfolders included (default: the demo images)")
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between images (default: 3)")
    parser.add_argument("--count", type=int, help="stop after this many images")
    parser.add_argument("--shuffle", action="store_true", help="random order instead of by name")
    parser.add_argument("--inbox", type=Path, default=ROOT / "data" / "stream" / "inbox", help=argparse.SUPPRESS)
    parser.add_argument("--api", default="http://localhost:8501", help="backend address (default: %(default)s)")
    args = parser.parse_args()

    images = sorted(p for p in args.source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        print(f"No images found in {args.source}")
        return 1
    if args.shuffle:
        random.shuffle(images)
    images = images[: args.count]
    args.inbox.mkdir(parents=True, exist_ok=True)

    hint = stream_hint(args.api)
    if hint:
        print(hint)
    print(f"Feeding {len(images)} images, one every {args.interval:g} s. Press Ctrl+C to stop.")
    fed = 0
    try:
        for i, image in enumerate(images):
            if i:
                time.sleep(args.interval)
            drop(image, args.inbox)
            fed += 1
            print(f"  {fed}/{len(images)}  {image.name}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    print(f"Fed {fed} images.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
