#!/usr/bin/env python3
"""Verify the pinned offline environment and emit a reproducible manifest.

Run through ``scripts/py``::

    scripts/py scripts/verify_env.py --offline
    scripts/py scripts/verify_env.py --offline --out artifacts/env-manifest.json

The script always collects the manifest inside the socket guard, so any attempted network call
is recorded and reported. It asserts the exact package set pinned by the architecture contract,
asserts the permanently forbidden packages are absent, and exits ``1`` with a precise diff list
when the environment deviates. Exit ``0`` means the environment matches the contract.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from john_connor.cli.commands.env import (  # noqa: E402 - path bootstrap must precede import
    offline_socket_guard,
    render_manifest_json,
    write_manifest_json,
)
from john_connor.core.platform_info import (  # noqa: E402 - path bootstrap must precede import
    EnvironmentManifest,
    collect_environment,
    manifest_digest,
)

EXPECTED_PACKAGES: dict[str, str] = {
    "torch": "2.15.0",
    "transformers": "5.25.0",
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "fastapi": "0.166.0",
    "pydantic": "2.14.4",
    "safetensors": "0.8.0",
    "cryptography": "50.0.2",
    "pytest": "9.2.0",
}

FORBIDDEN_PACKAGES: tuple[str, ...] = (
    "scikit-learn",
    "matplotlib",
    "plotly",
    "umap-learn",
    "pandas",
)

EXIT_OK = 0
EXIT_FAILURE = 1


def collect_guarded(root: Path) -> tuple[EnvironmentManifest, list[str]]:
    """Collect the manifest with the socket guard active, returning any blocked attempts."""
    attempts: list[str] = []
    with offline_socket_guard(attempts):
        manifest = collect_environment(root=root, offline_verified=True)
    return manifest, attempts


def check_manifest(manifest: EnvironmentManifest, attempts: Sequence[str]) -> list[str]:
    """Return ordered contract violations; an empty list means the environment is valid."""
    problems: list[str] = []
    installed = {package.name.lower(): package.version for package in manifest.packages}

    for name, expected in EXPECTED_PACKAGES.items():
        found = installed.get(name.lower())
        if found is None:
            problems.append(f"missing package: {name}=={expected}")
        elif found != expected:
            problems.append(f"version mismatch: {name} expected {expected}, found {found}")

    for name in FORBIDDEN_PACKAGES:
        found = installed.get(name.lower())
        if found is not None:
            problems.append(f"forbidden package installed: {name}=={found}")

    for operation in attempts:
        problems.append(f"network attempt blocked during collection: socket.{operation}")

    if not manifest.offline_verified:
        problems.append("manifest.offline_verified is False; the offline guard was not applied")
    if not manifest.packages:
        problems.append("package inventory is empty; importlib.metadata returned no distributions")
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_env.py",
        description="Assert the pinned offline package set and emit the environment manifest.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="accepted for compatibility; collection is always socket-guarded",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the manifest as pure JSON instead of the human summary",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        default=None,
        help="write the manifest JSON to PATH (parents created, atomic replace)",
    )
    parser.add_argument(
        "--root",
        metavar="PATH",
        default=str(ROOT),
        help="project root containing requirements.lock (defaults to the repository root)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code instead of raising on expected failures."""
    args = build_parser().parse_args(argv)
    root = Path(args.root).expanduser()
    if not root.is_dir():
        print(f"[verify_env] root is not a directory: {root}", file=sys.stderr)
        return EXIT_FAILURE

    try:
        manifest, attempts = collect_guarded(root)
    except RuntimeError as error:
        print(f"[verify_env] offline guard blocked collection: {error}", file=sys.stderr)
        return EXIT_FAILURE

    problems = check_manifest(manifest, attempts)

    written: Path | None = None
    if args.out:
        written = Path(args.out).expanduser()
        try:
            write_manifest_json(written, manifest)
        except OSError as error:
            print(f"[verify_env] cannot write manifest to {written}: {error}", file=sys.stderr)
            return EXIT_FAILURE

    if args.json:
        sys.stdout.write(render_manifest_json(manifest))
    else:
        print(f"[verify_env] root={root}")
        print(
            f"[verify_env] offline_verified={manifest.offline_verified} "
            f"network_attempts={len(attempts)} packages={len(manifest.packages)}"
        )
        print(f"[verify_env] manifest_sha256={manifest_digest(manifest)}")
        if written is not None:
            print(f"[verify_env] manifest written to {written}")

    if problems:
        print(
            f"[verify_env] FAIL: {len(problems)} contract violation(s):",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"[verify_env]   - {problem}", file=sys.stderr)
        return EXIT_FAILURE

    if not args.json:
        print(
            f"[verify_env] OK: {len(EXPECTED_PACKAGES)} pinned packages present, "
            f"{len(FORBIDDEN_PACKAGES)} forbidden packages absent, no network attempt"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
