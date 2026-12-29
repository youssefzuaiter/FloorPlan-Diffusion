"""Does the app work on this computer? Started by `python3 start.py --smoke-test`, also on GitHub's Windows, Linux and Mac computers.

Gets the weights (checked against their SHA-256), draws "3+1, 110 m²" with every file, and opens the page once. Ends with an error if anything fails.
On GitHub it uses the processor: the virtual Macs there have hardly any graphics memory."""

import os
import sys
import tempfile
import time
import urllib.request
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")  # shapely, about shapes of no size

import app_v2  # noqa: E402
from src.v2 import page, words  # noqa: E402


def main() -> int:
    start = time.monotonic()
    use = app_v2.own_or_fetched()
    planner = app_v2.Planner(use["ckpt"], "cpu" if os.environ.get("CI") else None, use["outline_ckpt"], use["keep_ckpt"], use["floors"])
    print(f"weights ready on {planner.device} after {time.monotonic() - start:.0f} s")
    text = "3+1, 110 m²"
    asked = words.understood(words.read(text, None), text, planner.usual_area, planner.area_range, False)
    assert asked["wish"]["bedroom"] == 3 and asked["area"] == 110, asked
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:  # Windows can't delete a file that is still open
        app_v2.OUTPUT_DIR = Path(folder)
        start = time.monotonic()
        made = app_v2.make(planner, asked["area"], asked["wish"], 7)
        assert made["plans"] and not any(p["title"].startswith("Not a valid") for p in made["plans"]), made["title"]
        for p in made["plans"]:
            for full in (True, False):
                assert all(Path(p["files"][full][kind]).stat().st_size > 1000 for kind in ("image", "pdf", "dxf", "glb")), p["files"][full]
        print(f"{len(made['plans'])} plans with pictures, sheets, CAD drawings and 3D models in {time.monotonic() - start:.0f} s")
        demo = app_v2.build_demo(planner, local=False)
        _, url, _ = demo.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True, theme=page.theme(), css=page.CSS, head=page.HEAD)
        with urllib.request.urlopen(url, timeout=30) as there:
            assert there.status == 200 and "Floor plan generator" in there.read().decode()
        demo.close()
    print("the page opens. Everything works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
