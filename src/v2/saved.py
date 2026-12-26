"""Plans someone wants to keep: a folder per plan with its pictures, drawings and models, and what the page says about it.

The newest 20 requests in outputs/app_v2 are kept, older ones are deleted (app_v2.py). A saved plan is a copy, so it stays."""

from __future__ import annotations

import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path

KINDS = {"image": "png", "glb": "glb", "dxf": "dxf", "pdf": "pdf", "blend": "blend"}


def paths(folder: Path, name: str) -> dict[bool, dict[str, str]]:
    """The files of a plan, with (True) and without (False) furniture."""
    return {full: {what: str(folder / f"{name}{'' if full else '_empty'}.{end}") for what, end in KINDS.items()} for full in (True, False)}


def is_saved(p: dict, folder: Path) -> bool:
    return (folder / p["id"]).exists() and not (folder / p["id"] / "removed").exists()


def save(p: dict, folder: Path) -> None:
    """Copies the plan. It appears in the folder in one step, so a half-written one is never shown."""
    if (folder / p["id"]).exists():  # saved before, and perhaps removed since
        (folder / p["id"] / "removed").unlink(missing_ok=True)
        return
    new = folder / f".{p['id']}.new"
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    for full, files in paths(new, "plan").items():
        for what, path in files.items():
            if Path(p["files"][full][what]).exists():  # the Blender file is only there if someone asked for it
                shutil.copyfile(p["files"][full][what], path)
    told = {k: v for k, v in p.items() if k not in ("files", "make", "before")} | {"saved": datetime.now().isoformat(timespec="seconds")}
    (new / "plan.json").write_text(json.dumps(told, default=float))
    (new / "plan.pickle").write_bytes(pickle.dumps(p["make"]))
    new.rename(folder / p["id"])


def remove(p: dict, folder: Path) -> None:
    """Only marked as removed: a click is quickly made, and the plan may still be open on the page with links to its files."""
    if (folder / p["id"]).exists():
        (folder / p["id"] / "removed").touch()


def load(folder: Path) -> list[dict]:
    """The saved plans, the newest first. One that can't be read is left out; its files stay where they are."""
    out = []
    for file in folder.glob("*/plan.json"):
        if file.parent.name.startswith(".") or (file.parent / "removed").exists():
            continue
        try:
            p = json.loads(file.read_text())
            p |= {"fits": {int(k): v for k, v in p["fits"].items()}, "files": paths(file.parent, "plan"), "make": None}
            assert Path(p["files"][True]["image"]).exists() and Path(p["files"][False]["image"]).exists()
        except (OSError, ValueError, KeyError, AssertionError):
            continue
        out.append(p)
    return sorted(out, key=lambda p: p["saved"], reverse=True)


def parts(p: dict) -> dict:
    """The plan itself, for a Blender file or to draw some of its rooms again. Only read when needed; written by `save` on this computer."""
    return p["make"] or pickle.loads((Path(p["files"][True]["image"]).parent / "plan.pickle").read_bytes())
