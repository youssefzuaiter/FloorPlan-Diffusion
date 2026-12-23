"""Download CubiCasa5K into data/raw/ and check that it looks right.

The official GitHub repo (github.com/CubiCasa/CubiCasa5k) holds model code only; the
dataset itself is one archive on Zenodo. This script downloads it, checks the
published MD5, extracts it, and verifies the plan folders and split files.

Zenodo throttles each connection (~250 KB/s, measured 2026-10-07) and sometimes ends
a response early without an error. So the archive is fetched in fixed-size chunks
over several parallel HTTP Range requests, and each chunk resumes from wherever it
stopped. Rerunning after an interruption continues where it left off.

    python -m src.data.download_cubicasa                         # download, check, extract, verify
    python -m src.data.download_cubicasa --archive /path/to/cubicasa5k.zip   # use a local copy

License: CC BY-NC-SA 4.0 (non-commercial, share-alike). Cite Kalervo et al.,
"CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image
Analysis", SCIA 2019, in anything that uses the data.
"""

import argparse
import hashlib
import http.client
import shutil
import ssl
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import certifi  # installed with diffusers (via httpx)
except ImportError:
    certifi = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ARCHIVE_PATH = RAW_DIR / "cubicasa5k.zip"
DATASET_DIR = RAW_DIR / "cubicasa5k"  # top-level folder inside the archive

ARCHIVE_URL = "https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1"
ARCHIVE_MD5 = "0ce0b203d1e3c125b51087b219bd23b9"
ARCHIVE_BYTES = 5_469_495_706
EXPECTED_PLANS = 5000
SPLITS = ("train", "val", "test")

# Chunk boundaries depend only on this constant, so an interrupted download can be
# resumed with any number of connections.
CHUNK_BYTES = 128 * 2**20


class _Progress:
    """Thread-safe byte counter that prints every 5%."""

    def __init__(self, total: int, done: int):
        self.total, self.done = total, done
        self.next_report = (done * 20 // total + 1) * total // 20
        self.lock = threading.Lock()

    def add(self, n: int) -> None:
        with self.lock:
            self.done += n
            if self.done >= self.next_report:
                print(f"  {self.done / 1e9:.2f} / {self.total / 1e9:.2f} GB", flush=True)
                self.next_report += self.total // 20


def _fetch_range(url, part: Path, start: int, end: int, context, progress: _Progress, max_stalls: int) -> None:
    """Fill part with bytes [start, end) of url, appending to whatever it already holds."""
    size, stalls = end - start, 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            raise RuntimeError(f"{part} has {have} bytes, more than its range of {size}; delete it and rerun")
        if have == size:
            return
        before, error = have, "connection closed early"
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end - 1}"})
            with urllib.request.urlopen(request, timeout=60, context=context) as response:
                if response.status != 206:
                    raise RuntimeError(f"server ignored the Range request (HTTP {response.status})")
                with open(part, "ab") as f:
                    while chunk := response.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        progress.add(len(chunk))
        except (OSError, http.client.HTTPException) as e:
            error = str(e)
        if have >= size:
            continue  # re-checked at the top of the loop
        stalls = 0 if have > before else stalls + 1
        if stalls >= max_stalls:
            raise RuntimeError(f"{part.name}: no progress after {max_stalls} attempts ({error}); rerun to resume")
        time.sleep(5 * stalls)


def download(url: str, dest: Path, expected_bytes: int, connections: int = 8, max_stalls: int = 5) -> None:
    """Download url to dest as CHUNK_BYTES chunks over parallel Range requests, then join them."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The python.org macOS build doesn't read the system keychain, so the default
    # context has no CA certificates unless "Install Certificates" was run. certifi's
    # bundle works everywhere and keeps verification on.
    context = ssl.create_default_context(cafile=certifi.where() if certifi else None)
    starts = range(0, expected_bytes, CHUNK_BYTES)
    parts = [dest.with_name(f"{dest.name}.part-{i:03d}") for i in range(len(starts))]
    progress = _Progress(expected_bytes, sum(p.stat().st_size for p in parts if p.exists()))

    with ThreadPoolExecutor(connections) as pool:
        futures = [
            pool.submit(_fetch_range, url, part, start, min(start + CHUNK_BYTES, expected_bytes), context, progress, max_stalls)
            for part, start in zip(parts, starts)
        ]
        for future in futures:
            future.result()  # re-raises the first failure

    joined = dest.with_name(dest.name + ".joining")
    with open(joined, "wb") as out:
        for part in parts:
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out, 16 << 20)
    if joined.stat().st_size != expected_bytes:
        raise RuntimeError(f"joined file is {joined.stat().st_size} bytes, expected {expected_bytes}")
    joined.rename(dest)
    for part in parts:
        part.unlink()


def md5(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def extract(archive: Path, dest: Path) -> None:
    """Extract a zip archive, refusing member paths that would land outside dest."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in archive: {name}")
        zf.extractall(dest)


def read_split(dataset_dir: Path, split: str) -> list[Path]:
    """Plan folders listed in <split>.txt. Entries look like '/high_quality/1234/'."""
    lines = (dataset_dir / f"{split}.txt").read_text().split()
    return [dataset_dir / line.strip("/") for line in lines]


def verify(dataset_dir: Path, expected_plans: int = EXPECTED_PLANS) -> bool:
    """Check the plan count, the split files, and that every listed plan has its SVG and image."""
    if not dataset_dir.is_dir():
        print(f"not found: {dataset_dir}")
        return False
    svgs = [p for p in dataset_dir.rglob("model.svg") if "__MACOSX" not in p.parts]
    print(f"found {len(svgs)} plans (model.svg) under {dataset_dir}")
    ok = len(svgs) == expected_plans
    if not ok:
        print(f"  expected {expected_plans}")

    listed = set()
    for split in SPLITS:
        if not (dataset_dir / f"{split}.txt").exists():
            print(f"  missing split file {split}.txt")
            ok = False
            continue
        folders = read_split(dataset_dir, split)
        missing = [f for f in folders if not ((f / "model.svg").exists() and (f / "F1_scaled.png").exists())]
        overlap = listed.intersection(folders)
        listed.update(folders)
        print(f"  {split}: {len(folders)} plans, {len(missing)} missing files, {len(overlap)} also in an earlier split")
        for f in missing[:5]:
            print(f"    missing: {f}")
        ok = ok and not missing and not overlap
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, help="local copy of cubicasa5k.zip (skips the download)")
    parser.add_argument("--dest", type=Path, default=RAW_DIR, help="folder to extract into")
    parser.add_argument("--connections", type=int, default=8, help="parallel download connections")
    args = parser.parse_args()
    dataset_dir = args.dest / DATASET_DIR.name

    if dataset_dir.is_dir() and verify(dataset_dir):
        print("CubiCasa5K already in place.")
        return 0

    archive = args.archive.expanduser() if args.archive else ARCHIVE_PATH
    if not archive.exists():
        print(f"downloading {ARCHIVE_URL}\n  -> {archive} ({ARCHIVE_BYTES / 1e9:.2f} GB, {args.connections} connections)")
        download(ARCHIVE_URL, archive, ARCHIVE_BYTES, connections=args.connections)

    print(f"checking MD5 of {archive}")
    digest = md5(archive)
    if digest != ARCHIVE_MD5:
        print(f"  MD5 mismatch: got {digest}, expected {ARCHIVE_MD5}. Delete the archive and rerun.")
        return 1

    print(f"extracting -> {args.dest}")
    extract(archive, args.dest)
    if not verify(dataset_dir):
        return 1
    print(f"CubiCasa5K ready. The archive ({archive}) can be deleted to free {ARCHIVE_BYTES / 1e9:.1f} GB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
