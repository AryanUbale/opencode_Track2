"""Headless CLI entrypoint (same services as the FastAPI app)."""

from __future__ import annotations

import sys

from pid_factory.cli.pipeline import main

if __name__ == "__main__":
    sys.exit(main())
