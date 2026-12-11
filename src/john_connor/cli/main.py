"""Argparse-based command line interface (no third-party CLI framework).

``run`` is the in-process entry point used by tests; ``main`` is the console entry point and
``python -m john_connor.cli`` delegates to it through ``__main__.py``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from john_connor import __version__
from john_connor.cli.commands import env as env_command

EXIT_OK = 0
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser with the global flags and every registered command."""
    parser = argparse.ArgumentParser(
        prog="jc",
        description="ATAQUE JOHN CONNOR — offline research platform command line interface.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="print the project version and exit",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="install the network guard for the duration of the command",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    env_command.configure(subparsers)
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI and return an exit code instead of raising ``SystemExit``."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_signal:
        code = exit_signal.code
        if isinstance(code, int):
            return code
        return EXIT_USAGE if code else EXIT_OK

    command: str | None = getattr(args, "command", None)
    if command == env_command.COMMAND_NAME:
        return env_command.execute(args)

    parser.print_usage(sys.stderr)
    sys.stderr.write("jc: a command is required (try 'jc --help')\n")
    return EXIT_USAGE


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point."""
    return run(argv)
