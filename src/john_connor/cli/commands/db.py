"""``jc db`` — inspect or apply the forward-only schema migrations.

``db status`` is strictly read-only: it reads ``schema_migrations`` and never creates the ledger.
``db migrate`` applies pending migrations transactionally (the runner owns that contract) and then
reports the resulting version. Both commands return the same top-level vocabulary so a script can
poll ``current`` regardless of which action it ran.
"""

from __future__ import annotations

import argparse
from typing import Any

from john_connor.cli.commands import add_json_flag
from john_connor.cli.context import CliContext, UsageError

COMMAND_NAME = "db"

_ACTIONS: tuple[tuple[str, str], ...] = (
    ("status", "report the schema version and any pending migrations"),
    ("migrate", "apply every pending migration"),
)


def configure(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Attach ``db status`` and ``db migrate`` to the CLI parser."""
    parser = subparsers.add_parser(
        COMMAND_NAME,
        help="inspect or apply schema migrations",
        description="Read the schema version, or apply pending forward-only migrations.",
    )
    add_json_flag(parser)
    actions = parser.add_subparsers(dest="db_action", metavar="ACTION", required=True)
    for name, help_text in _ACTIONS:
        action = actions.add_parser(name, help=help_text, description=help_text)
        add_json_flag(action)


def execute(args: argparse.Namespace, context: CliContext) -> dict[str, Any]:
    """Run one ``db`` action and return its JSON-serializable payload."""
    action = getattr(args, "db_action", None)
    database = str(context.settings.db_path)
    if action == "status":
        status = context.migration_runner().status()
        return {"database": database, **status.to_dict()}
    if action == "migrate":
        runner = context.migration_runner()
        report = runner.migrate()
        status = runner.status()
        return {
            "database": database,
            "applied": report.applied,
            "skipped": report.skipped,
            "applied_versions": list(report.applied_versions),
            "current": report.current,
            "latest": status.latest,
            "pending": list(status.pending),
            "up_to_date": status.is_up_to_date,
        }
    raise UsageError(
        "jc db: an action is required (status or migrate); pass it as 'jc db <action>'"
    )


def render_text(payload: dict[str, Any]) -> str:
    """Render one ``db`` payload as a compact key/value summary."""
    pending = payload.get("pending") or []
    pending_text = ", ".join(str(version) for version in pending) if pending else "none"
    applied = payload.get("applied")
    lines = [
        f"database   {payload['database']}",
        f"schema     {payload['current']} / {payload['latest']}",
        f"pending    {pending_text}",
    ]
    if isinstance(applied, int):
        versions = payload.get("applied_versions") or []
        suffix = f": {', '.join(str(version) for version in versions)}" if versions else ""
        lines.append(f"applied    {applied} migration(s) this run{suffix}")
        skipped = payload.get("skipped")
        if isinstance(skipped, int):
            lines.append(f"skipped    {skipped} already applied")
    else:
        lines.append(f"applied    {len(applied or [])} migration(s)")
    lines.append(f"up to date {'yes' if payload.get('up_to_date') else 'no'}")
    return "\n".join(lines)
