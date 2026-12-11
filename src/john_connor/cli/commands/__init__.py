"""CLI command implementations.

Each module exposes ``configure(subparsers)`` to register its argparse surface and
``execute(args) -> int`` to run it without raising for expected failures.
"""
