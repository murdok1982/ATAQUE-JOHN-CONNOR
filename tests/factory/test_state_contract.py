"""Contract-level verification of the disk-backed factory state.

These tests guard the Spec-Driven Development invariants: the factory cannot claim progress
without a complete, internally consistent contract set. They perform file inspection only and
never touch the network.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FACTORY = ROOT / ".factory"

REQUIRED_DOCUMENTS = (
    "SPEC.md",
    "ARCHITECTURE.md",
    "SECURITY_MODEL.md",
    "RESEARCH_PROTOCOL.md",
    "TASKS.md",
    "ACCEPTANCE_CRITERIA.md",
    "SECURITY_AUDIT.md",
    "EXPERIMENT_LOG.md",
    "ITERATION_LOG.md",
    "DECISION_LOG.md",
    "ROADMAP.md",
    "ENVIRONMENT_AUDIT.md",
)

TEMPLATE_DOCUMENTS = ("SPEC.md", "ARCHITECTURE.md", "TASKS.md", "SECURITY_AUDIT.md")

PLACEHOLDER_MARKERS = (
    "[Nombre del Proyecto]",
    "[Funcionalidad",
    "lorem ipsum",
    "Lorem ipsum",
    "TBD",
    "TODO:",
)

AC_PATTERN = re.compile(r"\bAC-(\d{2})\b")
TASK_ENTRY = re.compile(
    r"^(?:-\s*\[[ x~!]\]\s*)?(?:\*\*)?(JC-\d{3})(?:\*\*)?[:\s]",
    re.MULTILINE,
)
DEPENDS_PATTERN = re.compile(r"Depends On:\**\s*(.+)", re.IGNORECASE)
RETRIES_PATTERN = re.compile(r"Retries:\**\s*`?(\d)/3`?", re.IGNORECASE)


def read(name: str) -> str:
    path = FACTORY / name
    assert path.is_file(), f"missing factory document: {path}"
    return path.read_text(encoding="utf-8")


@pytest.mark.unit
@pytest.mark.parametrize("name", REQUIRED_DOCUMENTS)
def test_required_document_exists_and_is_substantive(name: str) -> None:
    text = read(name)
    assert len(text) >= 1200, f"{name} is too short to be a real contract ({len(text)} bytes)"
    for marker in PLACEHOLDER_MARKERS:
        assert marker not in text, f"{name} still contains template placeholder {marker!r}"


@pytest.mark.unit
@pytest.mark.parametrize("name", TEMPLATE_DOCUMENTS)
def test_master_templates_are_preserved_for_provenance(name: str) -> None:
    path = FACTORY / "templates" / name
    assert path.is_file(), f"master template copy missing: {path}"
    assert len(path.read_text(encoding="utf-8")) > 500


@pytest.mark.unit
def test_acceptance_criteria_are_complete_and_cross_referenced() -> None:
    spec_acs = set(AC_PATTERN.findall(read("SPEC.md")))
    criteria_acs = set(AC_PATTERN.findall(read("ACCEPTANCE_CRITERIA.md")))
    assert len(spec_acs) >= 30, f"SPEC.md declares only {len(spec_acs)} acceptance criteria"
    missing_in_matrix = spec_acs - criteria_acs
    assert not missing_in_matrix, (
        f"ACs missing from ACCEPTANCE_CRITERIA.md: {sorted(missing_in_matrix)}"
    )
    orphan_in_matrix = criteria_acs - spec_acs
    assert not orphan_in_matrix, f"ACs declared only in matrix: {sorted(orphan_in_matrix)}"


@pytest.mark.unit
def test_acceptance_criteria_map_to_executable_checks() -> None:
    text = read("ACCEPTANCE_CRITERIA.md")
    rows = [line for line in text.splitlines() if re.match(r"^\|\s*\**AC-\d{2}\**\s*\|", line)]
    assert len(rows) >= 30, f"acceptance matrix has only {len(rows)} criterion rows"
    without_check = [
        line
        for line in rows
        if "tests/" not in line and "`" not in line and "script" not in line.lower()
    ]
    assert not without_check, f"acceptance criteria without executable check: {without_check[:3]}"


@pytest.mark.unit
def test_backlog_is_structured_and_dependency_ordered() -> None:
    text = read("TASKS.md")
    for section in ("State Legend", "CIRCUIT BREAKER", "Retries"):
        assert section.lower() in text.lower(), f"TASKS.md lost mandatory section {section!r}"

    entries = list(TASK_ENTRY.finditer(text))
    assert len(entries) >= 25, f"only {len(entries)} tasks defined"

    task_ids = [match.group(1) for match in entries]
    assert len(task_ids) == len(set(task_ids)), "duplicate task identifiers in TASKS.md"

    known = set(task_ids)
    for index, match in enumerate(entries):
        end = entries[index + 1].start() if index + 1 < len(entries) else len(text)
        block = text[match.start() : end]
        assert RETRIES_PATTERN.search(block), f"{match.group(1)} is missing its Retries X/3 field"
        depends = DEPENDS_PATTERN.search(block)
        assert depends, f"{match.group(1)} is missing its Depends On field"
        for dependency in re.findall(r"JC-\d{3}", depends.group(1)):
            assert dependency in known, f"{match.group(1)} depends on unknown task {dependency}"
        assert "Verification" in block, f"{match.group(1)} has no verification command"


@pytest.mark.unit
def test_roadmap_covers_all_milestones() -> None:
    text = read("ROADMAP.md")
    for milestone in range(11):
        assert re.search(rf"\bM{milestone}\b", text), f"ROADMAP.md does not describe M{milestone}"
    assert "blocked" in text.lower(), "ROADMAP.md must state which milestones are blocked and why"


@pytest.mark.unit
def test_decisions_and_protocol_are_documented() -> None:
    decisions = read("DECISION_LOG.md")
    for adr in range(1, 9):
        assert f"ADR-{adr:03d}" in decisions, f"DECISION_LOG.md missing ADR-{adr:03d}"

    security = read("SECURITY_MODEL.md")
    assert "STRIDE" in security
    assert "ATLAS" in security
    assert "Ed25519" in security

    protocol = read("RESEARCH_PROTOCOL.md")
    assert "REFUTED" in protocol
    assert "baseline" in protocol.lower()
    assert "JCByteTokenizer" in protocol


@pytest.mark.unit
def test_environment_audit_matches_verified_host_facts() -> None:
    text = read("ENVIRONMENT_AUDIT.md")
    assert "abae5528c4467d53" in text, "model hash evidence missing"
    assert "CPU-only" in text
    assert "moe_v7" in text
    assert "moe_v8" in text
    assert "Python 3.12" in text or "3.12.16" in text


@pytest.mark.unit
def test_experiment_log_has_baseline_entry_without_fake_results() -> None:
    text = read("EXPERIMENT_LOG.md")
    assert "EL-000" in text
    lowered = text.lower()
    assert "experimental" in lowered or "observed" in lowered


@pytest.mark.unit
def test_dependency_manifest_respects_offline_capability() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for forbidden in ("scikit-learn", "matplotlib", "plotly", "umap-learn"):
        assert forbidden not in pyproject, f"forbidden offline-unavailable dependency: {forbidden}"
    assert re.search(r"^offline\s*=\s*true", pyproject, re.MULTILINE), (
        "uv offline mode must be locked on"
    )
    assert '"torch==' in pyproject
    assert '"transformers==' in pyproject


@pytest.mark.unit
def test_iteration_log_records_iteration_zero() -> None:
    text = read("ITERATION_LOG.md").lower()
    assert "iteration 0" in text or "iteración 0" in text
    assert "milestone 0" in text or "m0" in text
