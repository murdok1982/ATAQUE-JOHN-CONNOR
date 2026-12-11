"""ATAQUE JOHN CONNOR — local research platform for latent AI communication and defense.

The package is intentionally split into a scientific laboratory and an independent defensive
engine. This module exposes only project-level metadata; importing it performs no I/O and
initializes no model runtime.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

PROJECT_NAME = "ATAQUE JOHN CONNOR"
PROJECT_CODENAME = "BEYOND THE PROMPT"
PROTOCOL_NAME = "JCLP"
SUBSYSTEMS: tuple[str, ...] = ("research_lab", "defense_engine")

try:
    __version__ = version("john-connor")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.1.0"

__all__ = [
    "PROJECT_CODENAME",
    "PROJECT_NAME",
    "PROTOCOL_NAME",
    "SUBSYSTEMS",
    "__version__",
]
