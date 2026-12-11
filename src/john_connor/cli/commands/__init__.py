"""CLI command implementations.

Each module exposes ``configure(subparsers)`` to register its argparse surface, ``execute(args,
context) -> dict`` to run the command and return a JSON-serializable payload, and ``render_text``
to render that payload for a human terminal. Expected failures are raised as typed ``JCError``
instances and mapped to exit codes by :mod:`john_connor.cli.main`; commands never call
``sys.exit`` themselves. ``env`` is the one exception: it owns its transport because it predates
this skeleton and keeps its exact output contract.
"""

from __future__ import annotations

import argparse

__all__ = ["add_json_flag"]


def add_json_flag(parser: argparse.ArgumentParser) -> None:
    """Accept ``--json`` on a subcommand parser without clobbering the global flag.

    ``default=argparse.SUPPRESS`` means a subparser that is not given ``--json`` leaves the value
    parsed from the top-level parser untouched, so ``jc --json db status`` and
    ``jc db status --json`` agree. :func:`john_connor.cli.main.run` additionally scans the raw
    tokens, which is what makes ``jc --json env`` work even though ``env`` declares its own flag.
    """
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        dest="json",
        help="emit the command result as JSON on stdout",
    )
