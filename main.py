"""Convenience entry point: ``python main.py <command> ...`` == ``gridpulse <command> ...``."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from gridpulse.cli import main

if __name__ == "__main__":
    sys.exit(main())
