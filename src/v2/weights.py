"""Fetches the trained weights and the room lists on the first start, and checks every file before it is used.

They are files of a release on GitHub, made by scripts/v2_make_release.py. src/v2/weights.json says which files there are, how large they are
and what their SHA-256 is, so a damaged or exchanged file is never used."""

from __future__ import annotations

import hashlib
import json
import os
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi

FILES = Path(__file__).with_name("weights.json")
SERVER = "https://github.com/youssefzuaiter/FloorPlan-Diffusion/releases/download/weights-v2"
LICENCE = "They were trained on CubiCasa5K and carry its licence, CC BY-NC-SA 4.0: not for commercial use."


class FetchError(Exception):
    pass


def _trusted() -> ssl.SSLContext:
    """The certificates of this computer, and those of the package certifi: Python from python.org finds none on a new Mac."""
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    return context


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(folder: Path, names=None) -> dict[str, Path]:
    """{name: path} of these files (or all). Only what is missing or incomplete is downloaded; a complete file is recognised by its size."""
    files = {n: f for n, f in json.loads(FILES.read_text()).items() if names is None or n in names}
    missing = [n for n, f in files.items() if not (folder / n).exists() or (folder / n).stat().st_size != f["bytes"]]
    if missing:
        print(f"Downloading {sum(files[n]['bytes'] for n in missing) / 1e6:.0f} MB of trained weights to {folder}, only this once. {LICENCE}")
        folder.mkdir(parents=True, exist_ok=True)
    for name in missing:
        part = folder / f"{name}.part"
        try:
            with urllib.request.urlopen(f"{os.environ.get('FLOORPLAN_FILES', SERVER)}/{name}", timeout=30, context=_trusted()) as there, part.open("wb") as here:
                got = 0
                while block := there.read(1 << 20):
                    here.write(block)
                    got += len(block)
                    if sys.stdout.isatty():
                        print(f"\r  {name}: {100 * got / files[name]['bytes']:.0f} %", end="", flush=True)
            if sys.stdout.isatty():
                print()
            if _sha256(part) != files[name]["sha256"]:
                raise FetchError(f"{name} is not the file that was published, so it was not used. Please try again.")
            part.replace(folder / name)
        except OSError as e:
            raise FetchError(f"{name} could not be downloaded ({e}). Check the internet connection and start again.") from e
        finally:
            part.unlink(missing_ok=True)
    return {n: folder / n for n in files}
