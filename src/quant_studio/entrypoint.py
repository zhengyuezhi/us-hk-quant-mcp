"""Unified container entrypoint for Render Free (MCP) and Hugging Face Spaces (UI / MCP, 16GB RAM)."""
from __future__ import annotations

import os
import subprocess
import sys


def main() -> None:
    mode = os.environ.get("APP_MODE", "mcp").strip().lower()
    if mode in {"ui", "streamlit"}:
        port = os.environ.get("PORT", "7860").strip()
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/quant_studio/ui/Home.py",
            f"--server.port={port}",
            "--server.address=0.0.0.0",
            "--server.headless=true",
            "--server.enableCORS=false",
            "--server.enableXsrfProtection=false",
        ]
        raise SystemExit(subprocess.call(cmd))

    from quant_studio.api.mcp_server import main as run_mcp

    run_mcp()


if __name__ == "__main__":
    main()
