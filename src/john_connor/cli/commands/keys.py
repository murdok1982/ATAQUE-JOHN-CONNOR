"""``jc keys`` — create and list local Ed25519 signing keys.

The command never returns private key material: :meth:`KeyMetadata.to_dict` carries the private
PEM *path* (so an auditor can check its mode) but not a single byte of its contents. Key names are
validated by :func:`john_connor.provenance.keys.validate_key_name` before any path is joined, and a
second ``init`` for the same name is a conflict rather than an overwrite.
"""

from __future__ import annotations

import argparse
from typing import Any

from john_connor.cli.commands import add_json_flag
from john_connor.cli.context import CliContext, UsageError

COMMAND_NAME = "keys"

_ACTIONS: tuple[tuple[str, str], ...] = (
    ("init", "generate a new Ed25519 key pair"),
    ("list", "list existing key pairs (public metadata only)"),
)


def configure(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Attach ``keys init`` and ``keys list`` to the CLI parser."""
    parser = subparsers.add_parser(
        COMMAND_NAME,
        help="manage local signing keys",
        description="Create Ed25519 signing keys under the private key directory, or list them.",
    )
    add_json_flag(parser)
    actions = parser.add_subparsers(dest="keys_action", metavar="ACTION", required=True)

    init = actions.add_parser(
        "init",
        help=_ACTIONS[0][1],
        description="Generate one Ed25519 key pair; refuses to overwrite an existing name.",
    )
    init.add_argument("name", metavar="NAME", help="lowercase key slug (a-z, 0-9, '_' or '-')")
    add_json_flag(init)

    list_parser = actions.add_parser(
        "list",
        help=_ACTIONS[1][1],
        description="List public key metadata; private files are never opened.",
    )
    add_json_flag(list_parser)


def execute(args: argparse.Namespace, context: CliContext) -> dict[str, Any]:
    """Run one ``keys`` action and return its JSON-serializable payload."""
    action = getattr(args, "keys_action", None)
    manager = context.key_manager
    if action == "init":
        return manager.init(args.name).to_dict()
    if action == "list":
        keys = [metadata.to_dict() for metadata in manager.list()]
        return {"keys": keys, "count": len(keys)}
    raise UsageError("jc keys: an action is required (init or list)")


def render_text(payload: dict[str, Any]) -> str:
    """Render a ``keys`` payload without ever echoing private material."""
    if "keys" in payload:
        keys: list[dict[str, Any]] = payload["keys"]
        if not keys:
            return "no keys registered"
        columns = ("NAME", "KEY ID", "CREATED")
        rows = [(str(key["name"]), str(key["key_id"]), str(key["created_at"])) for key in keys]
        widths = [
            max(len(column), *(len(row[index]) for row in rows))
            for index, column in enumerate(columns)
        ]
        lines = ["  ".join(column.ljust(widths[index]) for index, column in enumerate(columns))]
        lines.extend(
            "  ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in rows
        )
        return "\n".join(lines)
    details = (
        ("name", str(payload["name"])),
        ("key id", str(payload["key_id"])),
        ("public", str(payload["public_pem_path"])),
        ("private", str(payload["private_pem_path"])),
        ("created", str(payload["created_at"])),
    )
    width = max(len(label) for label, _ in details)
    return "\n".join(f"{label:<{width}}  {value}" for label, value in details)
