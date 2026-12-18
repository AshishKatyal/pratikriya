"""Command-line entry point.

    pratikriya                      start the app in your browser (runs locally, offline)
    pratikriya --port 8600          use another port
    pratikriya evaluate [options]   run the correction evaluation (see: pratikriya evaluate --help)
    pratikriya --version
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def run_app(port: int, open_browser: bool) -> int:
    from streamlit.web import cli as stcli

    app = Path(__file__).with_name("app.py")
    sys.argv = [
        "streamlit", "run", str(app),
        "--server.port", str(port),
        "--server.headless", "false" if open_browser else "true",
        "--server.address", "localhost",        # only this computer can open the app (keeps feedback private)
        "--server.maxUploadSize", "50",
        "--browser.gatherUsageStats", "false",  # never send usage data: Pratikriya stays offline
        "--theme.primaryColor", "#1565c0",
    ]
    return stcli.main()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "evaluate":
        from .evaluate import main as evaluate_main

        evaluate_main(argv[1:])
        return 0

    parser = argparse.ArgumentParser(prog="pratikriya", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8501, help="port for the local app (default 8501)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window automatically")
    parser.add_argument("--version", action="version", version=f"Pratikriya {__version__}")
    args = parser.parse_args(argv)
    return run_app(args.port, not args.no_browser)


if __name__ == "__main__":
    sys.exit(main())
