"""``jc env`` — capture, render and persist the environment manifest.

The command is transport-agnostic: it writes to ``sys.stdout``/``sys.stderr`` so tests can drive
``run()`` in-process, and it never imports the scientific stack. ``--offline`` installs a socket
guard for the duration of the collection and records ``offline_verified=True`` in the manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NoReturn

from john_connor.core.platform_info import (
    EnvironmentManifest,
    collect_environment,
    manifest_digest,
    manifest_to_dict,
)

COMMAND_NAME = "env"
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_OFFLINE_VIOLATION = 4
EXIT_IO_ERROR = 1

_GUARDED_SOCKET_ATTRIBUTES = ("socket", "create_connection", "getaddrinfo", "gethostbyname")
_MEMORY_UNITS = (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024))


@contextmanager
def offline_socket_guard(attempts: list[str] | None = None) -> Iterator[None]:
    """Block outbound network primitives for the duration of the block.

    ``socket.socket``, ``socket.create_connection``, ``socket.getaddrinfo`` and
    ``socket.gethostbyname`` are replaced with functions that raise ``RuntimeError`` and record
    the attempted operation in ``attempts`` when a list is supplied. The originals are restored
    unconditionally, so the guard is safe to nest and to use in long-lived test processes.
    """
    originals: dict[str, Any] = {name: getattr(socket, name) for name in _GUARDED_SOCKET_ATTRIBUTES}

    def _blocked_socket(*_args: object, **_kwargs: object) -> NoReturn:
        _record_attempt(attempts, "socket")
        raise RuntimeError("offline mode: socket.socket is blocked")

    def _blocked_create_connection(*_args: object, **_kwargs: object) -> NoReturn:
        _record_attempt(attempts, "create_connection")
        raise RuntimeError("offline mode: socket.create_connection is blocked")

    def _blocked_getaddrinfo(*_args: object, **_kwargs: object) -> NoReturn:
        _record_attempt(attempts, "getaddrinfo")
        raise RuntimeError("offline mode: socket.getaddrinfo is blocked")

    def _blocked_gethostbyname(*_args: object, **_kwargs: object) -> NoReturn:
        _record_attempt(attempts, "gethostbyname")
        raise RuntimeError("offline mode: socket.gethostbyname is blocked")

    guards: dict[str, Any] = {
        "socket": _blocked_socket,
        "create_connection": _blocked_create_connection,
        "getaddrinfo": _blocked_getaddrinfo,
        "gethostbyname": _blocked_gethostbyname,
    }
    try:
        for name, guard in guards.items():
            setattr(socket, name, guard)
        yield
    finally:
        for name, original in originals.items():
            setattr(socket, name, original)


def _record_attempt(attempts: list[str] | None, operation: str) -> None:
    if attempts is not None:
        attempts.append(operation)


def format_bytes(value: int) -> str:
    """Human-readable byte size using binary units, with one decimal for large values."""
    for unit, factor in _MEMORY_UNITS:
        if value >= factor:
            return f"{value / factor:.1f} {unit}"
    return f"{value} B"


def render_manifest_text(manifest: EnvironmentManifest) -> str:
    """Render a concise human table for terminal use."""
    rows: tuple[tuple[str, str], ...] = (
        ("OS", f"{manifest.os_name} {manifest.os_version}".strip()),
        ("Kernel", manifest.kernel),
        ("Machine", manifest.machine),
        (
            "CPU",
            f"{manifest.cpu.model} "
            f"({manifest.cpu.physical_cores} physical / {manifest.cpu.logical_cores} logical)",
        ),
        (
            "Memory",
            f"{format_bytes(manifest.memory.total_bytes)} total / "
            f"{format_bytes(manifest.memory.available_bytes)} available",
        ),
        ("Python", f"{manifest.python.version} ({manifest.python.implementation})"),
        ("Executable", manifest.python.executable),
        ("uv", manifest.uv_version or "unavailable"),
        ("Lockfile", manifest.lockfile_sha256 or "unavailable"),
        ("Packages", f"{len(manifest.packages)} installed"),
        ("Offline", "verified" if manifest.offline_verified else "not asserted"),
        ("Captured", manifest.captured_at),
        ("Manifest sha256", manifest_digest(manifest)),
    )
    width = max(len(label) for label, _ in rows)
    lines = [f"ATAQUE JOHN CONNOR — environment manifest ({COMMAND_NAME})", ""]
    lines.extend(f"{label:<{width}}  {value}" for label, value in rows)
    return "\n".join(lines) + "\n"


def render_manifest_json(manifest: EnvironmentManifest) -> str:
    """Render the manifest as pure, parseable JSON with a trailing newline."""
    return json.dumps(manifest_to_dict(manifest), indent=2) + "\n"


def write_manifest_json(path: Path, manifest: EnvironmentManifest) -> Path:
    """Write the manifest atomically to ``path``, creating parent directories as needed.

    The payload is written to a sibling temporary file, flushed and fsynced, then moved with
    ``os.replace`` so a reader never observes a partially written manifest.
    """
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    payload = render_manifest_json(manifest)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)
    return path


def configure(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach the ``env`` subcommand to the CLI parser."""
    parser = subparsers.add_parser(
        COMMAND_NAME,
        help="capture the environment manifest",
        description="Capture OS, CPU, memory, Python, uv, lockfile and package facts.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the manifest as pure JSON instead of the human table",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        default=None,
        help="write the JSON manifest to PATH (parents created, atomic replace)",
    )
    parser.add_argument(
        "--root",
        metavar="PATH",
        default=None,
        help="project root containing requirements.lock (defaults to the repository root)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=argparse.SUPPRESS,
        help="install the socket guard while collecting and mark offline_verified=True",
    )


def execute(args: argparse.Namespace) -> int:
    """Run the ``env`` command against a parsed argparse namespace."""
    root_argument: str | None = getattr(args, "root", None)
    root = Path(root_argument).expanduser() if root_argument else None
    if root is not None and not root.is_dir():
        sys.stderr.write(f"jc env: --root is not a directory: {root}\n")
        return EXIT_USAGE

    offline = bool(getattr(args, "offline", False))
    attempts: list[str] = []
    try:
        if offline:
            with offline_socket_guard(attempts):
                manifest = collect_environment(root=root, offline_verified=True)
        else:
            manifest = collect_environment(root=root)
    except RuntimeError as error:
        sys.stderr.write(f"jc env: offline violation: {error}\n")
        return EXIT_OFFLINE_VIOLATION

    json_output = bool(getattr(args, "json", False))
    rendered = render_manifest_json(manifest) if json_output else render_manifest_text(manifest)

    out_argument: str | None = getattr(args, "out", None)
    written: Path | None = None
    if out_argument:
        written = Path(out_argument).expanduser()
        try:
            write_manifest_json(written, manifest)
        except OSError as error:
            sys.stderr.write(f"jc env: cannot write manifest to {written}: {error}\n")
            return EXIT_IO_ERROR

    sys.stdout.write(rendered)
    if written is not None:
        if json_output:
            sys.stderr.write(f"jc env: manifest written to {written}\n")
        else:
            sys.stdout.write(f"\nmanifest written to {written}\n")
    return EXIT_OK
