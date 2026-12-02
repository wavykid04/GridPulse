"""Backward-compatible entry point: ``python main.py [flags]`` == ``gridpulse run [flags]``.

Prefer ``gridpulse train`` + ``gridpulse score``; this shim keeps the original
flags working and trains then scores the same file, as the prototype did.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from gridpulse.cli import main

if __name__ == "__main__":
    sys.exit(main(["run", *sys.argv[1:]]))
