"""Starts the floor plan app with one command, also on a computer that has nothing for it yet:

    python3 start.py

The first time, this makes a folder .venv-app here, installs the packages in requirements-app.txt into it, and the app downloads its weights.
Nothing is installed outside this folder. Delete the folder to remove everything. Anything after start.py goes to app_v2.py, such as --port 7870.
With --smoke-test it draws one home, checks every file, and stops."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv-app"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
WANTED, DONE = HERE / "requirements-app.txt", VENV / "app-installed.txt"
# On Linux the usual PyTorch brings several GB for NVIDIA cards. Without such a card, the small one for the processor is enough.
SMALL = ["--extra-index-url", "https://download.pytorch.org/whl/cpu"] if sys.platform == "linux" and not shutil.which("nvidia-smi") else []


def main() -> int:
    if not (DONE.exists() and DONE.read_text() == WANTED.read_text()):
        if not PYTHON.exists():
            if sys.version_info < (3, 12):
                print(f"This needs Python 3.12 or newer, and this is {sys.version.split()[0]}. Get it from https://www.python.org/downloads/ and start again with it.")
                return 1
            print("First start: making a folder for the packages ...")
            subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
        print("Installing the packages, only this once. This takes a few minutes and 1.2 GB of disk space ...")
        if subprocess.run([str(PYTHON), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *SMALL, "-r", str(WANTED)]).returncode:
            print("Some packages could not be installed: the reason is above. Check the internet connection and start again.")
            return 1
        DONE.write_text(WANTED.read_text())
    if "--smoke-test" in sys.argv[1:]:
        return subprocess.run([str(PYTHON), str(HERE / "scripts" / "smoke_test.py")]).returncode
    print("Starting. Open http://127.0.0.1:7861 in your browser when it says ready. Stop it with Ctrl+C.")
    try:
        return subprocess.run([str(PYTHON), str(HERE / "app_v2.py"), *sys.argv[1:]]).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
