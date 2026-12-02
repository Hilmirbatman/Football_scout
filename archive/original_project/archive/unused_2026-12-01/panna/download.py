"""Cached downloads from the pannadata public release (github.com/peteowen1/pannadata, tag opta-latest).

Every file is downloaded once into $PANNA_CACHE/raw/ (default ~/.cache/pannadata/raw) and recorded in data/pannadata/sources.csv with its URL,
size, the release's 'updated_at' timestamp for that asset (the snapshot date), the local download time and a SHA-256.
A file is downloaded again only if refresh=True or the release has a newer version of the asset.

    python3 -m panna.download opta-manifest.parquet opta_lineups.parquet events_League_Two.parquet
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(HERE, "data", "pannadata")          # small, kept with the project: sources.csv, processed/
# Raw downloads and staged tables live OUTSIDE the project folder: the project sits in an iCloud-synced Desktop,
# where macOS offloads large files when the disk is full (reads then time out) and would upload gigabytes.
CACHE = os.environ.get("PANNA_CACHE", os.path.expanduser("~/.cache/pannadata"))
RAW = os.path.join(CACHE, "raw")
PROCESSED = os.path.join(CACHE, "processed")            # working copies of all outputs (read by the code)
EXPORT = os.path.join(ROOT, "processed")                # deliverable copies inside the project


def export(*paths: str) -> None:
    """Copy finished outputs from the cache into the project (data/pannadata/processed/)."""
    import shutil
    os.makedirs(EXPORT, exist_ok=True)
    for p in paths:
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(EXPORT, os.path.basename(p)))
SOURCES = os.path.join(ROOT, "sources.csv")
RELEASE_API = "https://api.github.com/repos/peteowen1/pannadata/releases/tags/opta-latest"
BASE = "https://github.com/peteowen1/pannadata/releases/download/opta-latest/"
UA = {"User-Agent": "dtu-02807-course-project"}


def release_assets(max_age_h: float = 6) -> dict:
    """Asset name -> {size, updated_at, url}; the API answer is cached for a few hours."""
    os.makedirs(ROOT, exist_ok=True)
    cache = os.path.join(ROOT, "release_assets.json")
    if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < max_age_h * 3600:
        return json.load(open(cache))
    with urllib.request.urlopen(urllib.request.Request(RELEASE_API, headers=UA), timeout=60) as r:
        d = json.load(r)
    assets = {a["name"]: {"size": a["size"], "updated_at": a["updated_at"], "url": a["browser_download_url"]}
              for a in d["assets"]}
    json.dump(assets, open(cache, "w"), indent=1)
    return assets


def _sources() -> pd.DataFrame:
    if os.path.exists(SOURCES):
        return pd.read_csv(SOURCES)
    return pd.DataFrame(columns=["file", "url", "bytes", "release_updated_at", "downloaded_at", "sha256"])


def fetch(name: str, refresh: bool = False, quiet: bool = False) -> str:
    """Local path of a release asset, downloading it only if it's not cached (or the release has a newer one)."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, name)
    src = _sources()
    have = src[src.file == name]
    if os.path.exists(path) and not refresh and len(have):
        return path
    a = release_assets().get(name)
    if a is None:
        raise FileNotFoundError(f"{name} is not in the release")
    t0 = time.time()
    tmp = path + ".part"
    h = hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(a["url"], headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
    if os.path.getsize(tmp) != a["size"]:
        raise IOError(f"{name}: got {os.path.getsize(tmp)} bytes, expected {a['size']}")
    os.replace(tmp, path)
    row = {"file": name, "url": a["url"], "bytes": a["size"], "release_updated_at": a["updated_at"],
           "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sha256": h.hexdigest()}
    src = pd.concat([src[src.file != name], pd.DataFrame([row])], ignore_index=True)
    src.to_csv(SOURCES, index=False)
    if not quiet:
        print(f"  downloaded {name} ({a['size'] / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
    return path


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(fetch(n))
