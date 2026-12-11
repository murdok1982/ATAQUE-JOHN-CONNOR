"""Argparse-based command line interface (no third-party CLI framework).

``run`` is the in-process entry point used by tests; ``main`` is the console entry point and
``python -m john_connor.cli`` delegates to it through ``__main__.py``.

Transport contract
------------------
* Every command returns a JSON-serializable ``dict``. With ``--json`` (accepted before or after the
  subcommand, and on every nested action) that exact dict is written to stdout as JSON. Without it,
  the command's ``render_text`` produces a compact human summary.
* Failures are raised, never printed, by the command modules. This module is the single place that
  maps an exception to an exit code and to an output envelope:

  =======================  =====
  Outcome                  Code
  =======================  =====
  success                    0
  other ``JCError``          1
  usage / bad invocation     2
  ``NotFoundError``          3
  ``ConflictError``          4
  ``SecurityViolation``      5
  unexpected exception      70
  =======================  =====

  The error envelope is ``{"error": {"code", "message", "details"}}`` on stderr; an unexpected
  exception never prints a traceback unless ``JC_LOG_TRACEBACKS=1``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections.abc import Callable, Sequence
from typing import Any, Final, NoReturn, cast

from john_connor import __version__
from john_connor.cli.commands import db as db_command
from john_connor.cli.commands import env as env_command
from john_connor.cli.commands import keys as keys_command
from john_connor.cli.commands import models as models_command
from john_connor.cli.context import (
    USAGE_ERROR_CODE,
    CliContext,
    UsageError,
    error_to_dict,
)
from john_connor.core.errors import (
    ConflictError,
    JCError,
    NotFoundError,
    SecurityViolation,
)

__all__ = [
    "EXIT_CONFLICT",
    "EXIT_ERROR",
    "EXIT_NOT_FOUND",
    "EXIT_OK",
    "EXIT_SECURITY",
    "EXIT_UNEXPECTED",
    "EXIT_USAGE",
    "build_parser",
    "exit_code_for",
    "main",
    "run",
]

EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_USAGE: Final[int] = 2
EXIT_NOT_FOUND: Final[int] = 3
EXIT_CONFLICT: Final[int] = 4
EXIT_SECURITY: Final[int] = 5
EXIT_UNEXPECTED: Final[int] = 70

#: One renderer per command module; each takes the command's payload and returns text.
Renderer = Callable[[dict[str, Any]], str]


class _ArgumentParser(argparse.ArgumentParser):
    """Parser whose ``error`` raises instead of calling ``sys.exit``.

    Subparsers inherit this class, so an unknown command, an unknown flag or a missing required
    action all surface as :class:`UsageError` and share one exit/output path. ``--help`` and
    ``--version`` still use argparse's own ``SystemExit(0)`` path, which :func:`run` converts to a
    success code.
    """

    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser with the global flags and every registered command."""
    parser = _ArgumentParser(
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
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="json",
        help="emit every command result as JSON on stdout",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    env_command.configure(cast("argparse._SubParsersAction[argparse.ArgumentParser]", subparsers))
    db_command.configure(subparsers)
    models_command.configure(subparsers)
    keys_command.configure(subparsers)
    return parser


def exit_code_for(exc: BaseException) -> int:
    """Map an exception to the documented CLI exit code."""
    if isinstance(exc, NotFoundError):
        return EXIT_NOT_FOUND
    if isinstance(exc, ConflictError):
        return EXIT_CONFLICT
    if isinstance(exc, SecurityViolation):
        return EXIT_SECURITY
    if isinstance(exc, JCError):
        return EXIT_ERROR
    return EXIT_UNEXPECTED


def run(argv: Sequence[str] | None = None, *, context: CliContext | None = None) -> int:
    """Execute the CLI and return an exit code instead of raising ``SystemExit``.

    Args:
        argv: Argument tokens; defaults to ``sys.argv[1:]``.
        context: Optional pre-built context. A supplied context is *not* closed by this call, so
            tests can reuse one across invocations; an internally created context is always closed.

    Returns:
        The process exit code documented in the module docstring.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in tokens
    parser = build_parser()
    parsed = _parse(parser, tokens, json_mode=json_mode)
    if isinstance(parsed, int):
        return parsed
    args = parsed

    # ``env`` declares its own ``--json`` with a real default; the raw-token scan keeps
    # ``jc --json env`` working without changing that command's behaviour.
    if json_mode:
        args.json = True

    command: str | None = getattr(args, "command", None)
    if command is None:
        _emit_usage_error(
            parser,
            UsageError("a command is required (try 'jc --help')"),
            json_mode=json_mode,
        )
        return EXIT_USAGE
    if command == env_command.COMMAND_NAME:
        return env_command.execute(args)
    return _run_command(parser, command, args, context=context, json_mode=json_mode)


def _parse(
    parser: argparse.ArgumentParser,
    tokens: list[str],
    *,
    json_mode: bool,
) -> argparse.Namespace | int:
    """Parse ``tokens``, returning a namespace or an exit code for usage/help/version."""
    try:
        return parser.parse_args(tokens)
    except UsageError as exc:
        _emit_usage_error(parser, exc, json_mode=json_mode)
        return EXIT_USAGE
    except SystemExit as signal:
        return _signal_exit_code(signal)


def _run_command(
    parser: argparse.ArgumentParser,
    command: str,
    args: argparse.Namespace,
    *,
    context: CliContext | None,
    json_mode: bool,
) -> int:
    """Build the context, dispatch the command and map every outcome to an exit code."""
    owned = context is None
    active = CliContext() if context is None else context
    try:
        payload, renderer = _dispatch(command, args, active)
    except UsageError as exc:
        _emit_usage_error(parser, exc, json_mode=json_mode)
        return EXIT_USAGE
    except JCError as exc:
        _emit_failure(exc, json_mode=json_mode)
        return exit_code_for(exc)
    except Exception as exc:  # the CLI boundary must never leak a traceback
        _emit_failure(exc, json_mode=json_mode)
        if _tracebacks_enabled():
            traceback.print_exc()
        return EXIT_UNEXPECTED
    else:
        _emit_payload(payload, renderer, json_mode=json_mode)
        return EXIT_OK
    finally:
        if owned:
            active.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point."""
    return run(argv)


def _dispatch(
    command: str,
    args: argparse.Namespace,
    context: CliContext,
) -> tuple[dict[str, Any], Renderer]:
    """Run the selected command and return its payload plus the human renderer."""
    if command == db_command.COMMAND_NAME:
        return db_command.execute(args, context), db_command.render_text
    if command == models_command.COMMAND_NAME:
        return models_command.execute(args, context), models_command.render_text
    if command == keys_command.COMMAND_NAME:
        return keys_command.execute(args, context), keys_command.render_text
    raise UsageError(f"unknown command: {command!r} (try 'jc --help')")


def _signal_exit_code(signal: SystemExit) -> int:
    code = signal.code
    if isinstance(code, int):
        return code
    return EXIT_OK if not code else EXIT_USAGE


def _emit_payload(payload: dict[str, Any], renderer: Renderer, *, json_mode: bool) -> None:
    if json_mode:
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return
    rendered = renderer(payload)
    sys.stdout.write(rendered if rendered.endswith("\n") else f"{rendered}\n")


def _emit_failure(exc: BaseException, *, json_mode: bool) -> None:
    error = error_to_dict(exc)
    if json_mode:
        sys.stderr.write(json.dumps({"error": error}, indent=2, ensure_ascii=False) + "\n")
        return
    sys.stderr.write(f"jc: error: {error['message']} ({error['code']})\n")


def _emit_usage_error(
    parser: argparse.ArgumentParser,
    exc: UsageError,
    *,
    json_mode: bool,
) -> None:
    if json_mode:
        payload = {
            "error": {
                "code": USAGE_ERROR_CODE,
                "message": str(exc),
                "details": {},
            }
        }
        sys.stderr.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return
    sys.stderr.write(parser.format_usage())
    sys.stderr.write(f"jc: error: {exc}\n")


def _tracebacks_enabled() -> bool:
    """Whether an unexpected traceback may be printed (``JC_LOG_TRACEBACKS=1``)."""
    return os.environ.get("JC_LOG_TRACEBACKS", "").strip() == "1"
