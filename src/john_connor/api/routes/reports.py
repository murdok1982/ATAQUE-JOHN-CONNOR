"""Report endpoints: read a materialised run report, its figures and its manifest."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, status

from john_connor.api.deps import Role, get_container, require_role
from john_connor.api.schemas.common import ErrorEnvelope
from john_connor.api.schemas.experiments import ReportFigureResponse, ReportResponse
from john_connor.bootstrap import ServiceContainer
from john_connor.core.errors import NotFoundError, ValidationFailure

__all__ = ["router"]

router = APIRouter(tags=["reports"])

_RUN_ID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
_NOT_FOUND = {"model": ErrorEnvelope, "description": "No materialised report for this run."}
_UNPROCESSABLE = {"model": ErrorEnvelope, "description": "Invalid run id."}


def _report_dir(container: ServiceContainer, run_id: str) -> Any:
    return container.settings.data_dir / "reports" / run_id


@router.get(
    "/reports/{run_id}",
    response_model=ReportResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Read the Markdown report, metric JSON and SVG figures of one run (auditor).",
)
def get_report(
    run_id: Annotated[str, Path(pattern=_RUN_ID_PATTERN)],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> ReportResponse:
    directory = _report_dir(container, run_id)
    report_path = directory / "report.md"
    metrics_path = directory / "metrics.json"
    if not report_path.is_file() or not metrics_path.is_file():
        raise NotFoundError("report not found", {"run_id": run_id})
    report_md = report_path.read_text(encoding="utf-8", errors="replace")
    try:
        metrics_raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationFailure("stored metrics JSON is malformed", {"run_id": run_id}) from exc
    if not isinstance(metrics_raw, dict):
        raise ValidationFailure("stored metrics JSON must be an object", {"run_id": run_id})
    figures: list[ReportFigureResponse] = []
    figures_dir = directory / "figures"
    if figures_dir.is_dir():
        for figure_path in sorted(figures_dir.glob("*.svg")):
            figures.append(
                ReportFigureResponse(
                    name=figure_path.stem,
                    svg=figure_path.read_text(encoding="utf-8", errors="replace"),
                )
            )
    return ReportResponse(
        run_id=run_id,
        report_md=report_md,
        metrics=metrics_raw,
        figures=figures,
    )


@router.get(
    "/reports/{run_id}/manifest",
    response_model=dict[str, Any],
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE,
    },
    summary="Read the canonical reproducibility manifest of one run (auditor).",
)
def get_report_manifest(
    run_id: Annotated[str, Path(pattern=_RUN_ID_PATTERN)],
    container: Annotated[ServiceContainer, Depends(get_container)],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> dict[str, Any]:
    manifest_path = _report_dir(container, run_id) / "manifest.json"
    if not manifest_path.is_file():
        raise NotFoundError("manifest not found", {"run_id": run_id})
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationFailure("stored manifest is malformed", {"run_id": run_id}) from exc
    if not isinstance(manifest, dict):
        raise ValidationFailure("stored manifest must be an object", {"run_id": run_id})
    return manifest
