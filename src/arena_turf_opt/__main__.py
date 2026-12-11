"""Package module entry point for `python3 -m arena_turf_opt`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
