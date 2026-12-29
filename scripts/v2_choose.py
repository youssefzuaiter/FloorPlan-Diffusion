"""The plans the app shows for the drawings of scripts/v2_flaws.py, with the code in PYTHONPATH: as `several` in src/v2/request.py chooses them.

  PYTHONPATH=. python scripts/v2_choose.py FOLDER/drawn FOLDER/new.pickle

Then: PYTHONPATH=. python scripts/v2_choose_report.py FOLDER/old.pickle FOLDER/new.pickle"""

import inspect
import pickle
import sys
import time
import warnings
from pathlib import Path

import src.v2.request as request
from app_v2 import look

if __name__ == "__main__":
    warnings.filterwarnings("ignore")  # shapely, about shapes of no size
    request.SIDE_BY_SIDE = False  # the drawings are there already, and only those that are needed should count
    can, rows = inspect.signature(request.several).parameters, []
    for f in sorted(Path(sys.argv[1]).glob("*.pickle")):
        d, asked = pickle.loads(f.read_bytes()), []

        class Lists:
            def sample(self, area, rooms):
                asked.append(len(asked))
                return d["programs"][asked[-1]]

        more = {}
        if "repair" in can:
            from src.v2.adjust import improve
            more = {"repair": improve, "longer": len(d["programs"])}
        request.generate = lambda model, programs, seed, device: d["drawn"][len(asked) - len(programs):len(asked)]
        start = time.monotonic()
        plans = request.several(None, Lists(), d["area"], d["wish"], faults=look, **more)
        rows.append({"area": d["area"], "wish": d["wish"], "drawings": len(asked), "finish_s": time.monotonic() - start, "draw_s": d["draw_s"] * len(asked) / len(d["drawn"]),
                     "plans": [{k: p.get(k) for k in ("plan", "groups", "tries", "broken", "adjusted")} for p in plans]})
    Path(sys.argv[2]).write_bytes(pickle.dumps(rows))
