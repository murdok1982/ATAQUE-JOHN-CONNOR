"""``jc models`` — ingest, list and show registered checkpoints.

The command is a thin adapter over :class:`john_connor.models.registry.ModelRegistry`: it validates
nothing itself, because the registry already enforces path containment, safetensors-only loading,
derived provenance and idempotency. What the CLI adds is the pagination envelope
(``{"data": [...], "meta": {total, limit, offset}}``, matching ``ARCHITECTURE.md §4``), the
``ID_OR_NAME`` disambiguation for ``show``, and a flat, script-stable record projection.
"""

from __future__ import annotations

import argparse
import re
from typing import Any, Final

from john_connor.cli.commands import add_json_flag
from john_connor.cli.context import CliContext, UsageError
from john_connor.models.entities import ModelRecord

COMMAND_NAME = "models"

_CANONICAL_UUID_RE: Final[re.Pattern[str]] = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)

_ACTIONS: tuple[tuple[str, str], ...] = (
    ("ingest", "fingerprint a local checkpoint and register it"),
    ("list", "list registered checkpoints with pagination"),
    ("show", "show one checkpoint by id or name"),
)


def configure(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Attach ``models ingest|list|show`` to the CLI parser."""
    parser = subparsers.add_parser(
        COMMAND_NAME,
        help="register and query local checkpoints",
        description="Fingerprint local safetensors checkpoints and query the registry.",
    )
    add_json_flag(parser)
    actions = parser.add_subparsers(dest="models_action", metavar="ACTION", required=True)

    ingest = actions.add_parser(
        "ingest",
        help=_ACTIONS[0][1],
        description="Validate, fingerprint and register one checkpoint under the model root.",
    )
    ingest.add_argument("path", metavar="PATH", help="checkpoint directory or .safetensors file")
    ingest.add_argument("--name", default=None, metavar="NAME", help="explicit registry slug")
    ingest.add_argument("--notes", default=None, metavar="TEXT", help="human caveat for reports")
    add_json_flag(ingest)

    list_parser = actions.add_parser(
        "list",
        help=_ACTIONS[1][1],
        description="List registered checkpoints, newest page first.",
    )
    list_parser.add_argument("--limit", type=int, default=50, metavar="N", help="page size")
    list_parser.add_argument("--offset", type=int, default=0, metavar="N", help="page offset")
    list_parser.add_argument(
        "--provenance",
        default=None,
        metavar="STATUS",
        help="exact provenance filter: UNKNOWN, EXPERIMENTAL, DECLARED or VERIFIED",
    )
    add_json_flag(list_parser)

    show = actions.add_parser(
        "show",
        help=_ACTIONS[2][1],
        description="Show one checkpoint by canonical UUID or by registry name.",
    )
    show.add_argument("identifier", metavar="ID_OR_NAME", help="canonical UUID or registry slug")
    add_json_flag(show)


def execute(args: argparse.Namespace, context: CliContext) -> dict[str, Any]:
    """Run one ``models`` action and return its JSON-serializable payload."""
    action = getattr(args, "models_action", None)
    if action == "ingest":
        context.ensure_schema()
        record = context.container.registry.ingest(
            args.path,
            name=getattr(args, "name", None),
            notes=getattr(args, "notes", None),
        )
        return model_to_dict(record)
    if action == "list":
        context.ensure_schema()
        records, total = context.container.registry.list_models(
            limit=args.limit,
            offset=args.offset,
            provenance=getattr(args, "provenance", None),
        )
        return {
            "data": [model_to_dict(record) for record in records],
            "meta": {"total": total, "limit": args.limit, "offset": args.offset},
        }
    if action == "show":
        context.ensure_schema()
        identifier: str = args.identifier
        registry = context.container.registry
        record = (
            registry.get_model(identifier)
            if _CANONICAL_UUID_RE.fullmatch(identifier) is not None
            else registry.get_by_name(identifier)
        )
        return model_to_dict(record)
    raise UsageError("jc models: an action is required (ingest, list or show)")


def model_to_dict(record: ModelRecord) -> dict[str, Any]:
    """Project a registry record onto flat, stable, JSON-safe keys."""
    architecture = record.architecture
    fingerprint = record.fingerprint
    return {
        "id": record.id,
        "name": record.name,
        "architecture": architecture.architecture,
        "family": architecture.family,
        "model_type": architecture.model_type,
        "hidden_size": architecture.hidden_size,
        "num_layers": architecture.num_layers,
        "vocab_size": architecture.vocab_size,
        "num_attention_heads": architecture.num_attention_heads,
        "num_key_value_heads": architecture.num_key_value_heads,
        "intermediate_size": architecture.intermediate_size,
        "dtype": architecture.dtype.value,
        "num_experts": architecture.num_experts,
        "experts_per_tok": architecture.experts_per_tok,
        "weights_digest": fingerprint.weights_digest,
        "config_digest": fingerprint.config_digest,
        "param_count": fingerprint.param_count,
        "tensor_count": fingerprint.tensor_count,
        "file_size_bytes": fingerprint.file_size_bytes,
        "source_path": record.source_path,
        "source_kind": record.source_kind.value,
        "provenance_status": record.provenance_status.value,
        "provenance_manifest_id": record.provenance_manifest_id,
        "notes": record.notes,
        "created_at": record.created_at.isoformat(),
    }


def render_text(payload: dict[str, Any]) -> str:
    """Render a ``models`` payload: a table for ``list``, key/value lines otherwise."""
    if "data" in payload:
        return _render_list(payload)
    rows: tuple[tuple[str, str], ...] = (
        ("name", str(payload["name"])),
        ("id", str(payload["id"])),
        ("architecture", str(payload["architecture"])),
        ("params", f"{payload['param_count']:,}"),
        ("tensors", f"{payload['tensor_count']:,}"),
        ("weights", str(payload["weights_digest"])),
        ("provenance", str(payload["provenance_status"])),
        ("source", str(payload["source_path"])),
    )
    width = max(len(label) for label, _ in rows)
    lines = [f"{label:<{width}}  {value}" for label, value in rows]
    notes = payload.get("notes")
    if notes:
        lines.append(f"{'notes':<{width}}  {notes}")
    return "\n".join(lines)


def _render_list(payload: dict[str, Any]) -> str:
    records: list[dict[str, Any]] = payload["data"]
    meta = payload["meta"]
    header = (
        f"{meta['total']} model(s) registered, showing {len(records)} from offset {meta['offset']}"
    )
    if not records:
        return f"{header}\nno models registered"
    columns = ("NAME", "ID", "PARAMS", "PROVENANCE")
    rows = [
        (
            str(record["name"]),
            str(record["id"]),
            f"{record['param_count']:,}",
            str(record["provenance_status"]),
        )
        for record in records
    ]
    widths = [
        max(len(column), *(len(row[index]) for row in rows)) for index, column in enumerate(columns)
    ]
    lines = [
        header,
        "",
        "  ".join(column.ljust(widths[index]) for index, column in enumerate(columns)),
    ]
    lines.extend(
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in rows
    )
    return "\n".join(lines)
