"""Factory-state validator (JC-003).

Executable proof that the Spec-Driven Development contract set is internally consistent:
acceptance criteria, backlog identifiers, dependency edges, cited test suites and specification
references must all resolve. A factory that cannot validate its own state cannot claim progress.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FACTORY = ROOT / ".factory"

SUITE_DIRECTORIES = {
    "acceptance",
    "api",
    "contract",
    "e2e",
    "factory",
    "fixtures",
    "integration",
    "offline",
    "performance",
    "property",
    "regression",
    "reproducibility",
    "security",
    "unit",
}

AC = re.compile(r"\bAC-(\d{2})\b")
TASK_ENTRY = re.compile(
    r"^(?:-\s*\[[ x~!]\]\s*)?(?:\*\*)?(JC-\d{3})(?:\*\*)?[:\s]",
    re.MULTILINE,
)
TEST_PATH = re.compile(r"tests/([a-z_]+)/[A-Za-z0-9_./-]+\.py")
SPEC_REF = re.compile(r"`([A-Z_]+\.md)\s*§([0-9][0-9.,\s-]*)`")
SECTION_HEADER = re.compile(r"^#{2,4}\s*([0-9]+(?:\.[0-9]+)?)\.", re.MULTILINE)


def read_factory(name: str) -> str:
    return (FACTORY / name).read_text(encoding="utf-8")


def task_blocks() -> dict[str, str]:
    text = read_factory("TASKS.md")
    entries = list(TASK_ENTRY.finditer(text))
    blocks: dict[str, str] = {}
    for index, match in enumerate(entries):
        end = entries[index + 1].start() if index + 1 < len(entries) else len(text)
        blocks[match.group(1)] = text[match.start() : end]
    return blocks


@pytest.mark.factory
def test_acceptance_criteria_are_exactly_cross_referenced() -> None:
    spec = set(AC.findall(read_factory("SPEC.md")))
    rows = [
        line
        for line in read_factory("ACCEPTANCE_CRITERIA.md").splitlines()
        if re.match(r"^\|\s*\**AC-\d{2}\**\s*\|", line)
    ]
    matrix = [AC.findall(row)[0] for row in rows]
    assert len(spec) >= 30, f"SPEC.md declares only {len(spec)} criteria"
    assert len(matrix) == len(set(matrix)), "duplicate AC rows in ACCEPTANCE_CRITERIA.md"
    assert spec == set(matrix), {
        "missing_from_matrix": sorted(spec - set(matrix)),
        "orphan_in_matrix": sorted(set(matrix) - spec),
    }


@pytest.mark.factory
def test_task_identifiers_are_unique_and_complete() -> None:
    blocks = task_blocks()
    assert len(blocks) >= 25, f"only {len(blocks)} tasks defined"
    for task_id, block in blocks.items():
        for field in ("Owner:", "Depends On:", "Spec Ref:", "Verification:", "Retries:"):
            assert field in block, f"{task_id} missing {field}"
        assert re.search(r"Retries:\**\s*`?\d/3`?", block), f"{task_id} lacks Retries X/3"
        for dependency in re.findall(r"JC-\d{3}", block.split("Depends On:")[1].splitlines()[0]):
            assert dependency in blocks, f"{task_id} depends on unknown {dependency}"


@pytest.mark.factory
def test_cited_test_paths_use_declared_suite_directories() -> None:
    text = read_factory("ACCEPTANCE_CRITERIA.md") + read_factory("TASKS.md")
    cited = set(TEST_PATH.findall(text))
    assert cited, "no test paths cited by the contract"
    undeclared = sorted(cited - SUITE_DIRECTORIES)
    assert not undeclared, f"test paths in undeclared suites: {undeclared}"
    for suite in sorted(cited):
        assert (ROOT / "tests" / suite).is_dir(), f"declared suite directory missing: tests/{suite}"


@pytest.mark.factory
def test_specification_references_resolve() -> None:
    text = read_factory("TASKS.md")
    failures: list[str] = []
    for document, sections in SPEC_REF.findall(text):
        path = FACTORY / document if (FACTORY / document).is_file() else ROOT / document
        if not path.is_file():
            failures.append(f"missing document {document}")
            continue
        headers = {
            number.split(".")[0]
            for number in SECTION_HEADER.findall(path.read_text(encoding="utf-8"))
        }
        for token in re.split(r"[,.\s]+", sections):
            if not token:
                continue
            base = token.split("-")[0]
            if base.isdigit() and base not in headers:
                failures.append(f"{document} has no section {base}")
    assert not failures, sorted(set(failures))


@pytest.mark.factory
def test_every_acceptance_criterion_names_an_executable_check() -> None:
    lines = [
        line
        for line in read_factory("ACCEPTANCE_CRITERIA.md").splitlines()
        if re.match(r"^\|\s*\**AC-\d{2}\**\s*\|", line)
    ]
    assert len(lines) >= 30
    for line in lines:
        assert "tests/" in line, f"AC row without test path: {line[:90]}"


@pytest.mark.factory
def test_backlog_progress_counter_is_numeric() -> None:
    text = read_factory("TASKS.md")
    match = re.search(r"\*\*Progress:\*\*\s*`(\d+)\s*/\s*(\d+)`", text)
    assert match, "TASKS.md has no progress counter in the expected format"
    done, total = (int(value) for value in match.groups())
    assert total >= len(task_blocks()), "progress denominator smaller than the task catalogue"
    assert 0 <= done <= total
