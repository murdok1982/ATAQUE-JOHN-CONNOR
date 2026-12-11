"""Unit tests for the typed JCError hierarchy.

The stable error code is a public contract (API problem documents, CLI output, audit records), so
these tests pin every code, every HTTP status, the immutability of details and the problem schema.
"""

from __future__ import annotations

import json

import pytest

from john_connor.core.errors import (
    SEVERITIES,
    ArtifactRejected,
    CompatibilityError,
    ConfigurationError,
    ConflictError,
    IntegrityError,
    JCError,
    NotFoundError,
    PolicyDenied,
    ProtocolError,
    ResourceLimitError,
    SecurityViolation,
    ValidationFailure,
    error_class_for,
    error_from_code,
    is_jc_error,
    known_error_codes,
)

ERROR_CLASSES: tuple[type[JCError], ...] = (
    ConfigurationError,
    ValidationFailure,
    NotFoundError,
    ConflictError,
    SecurityViolation,
    PolicyDenied,
    IntegrityError,
    CompatibilityError,
    ResourceLimitError,
    ArtifactRejected,
    ProtocolError,
)

EXPECTED_CODES: tuple[tuple[type[JCError], str, int], ...] = (
    (JCError, "jc.error.internal", 500),
    (ConfigurationError, "jc.config.invalid", 500),
    (ValidationFailure, "jc.validation.failed", 422),
    (NotFoundError, "jc.resource.not_found", 404),
    (ConflictError, "jc.resource.conflict", 409),
    (SecurityViolation, "jc.security.violation", 403),
    (PolicyDenied, "jc.policy.denied", 403),
    (IntegrityError, "jc.integrity.mismatch", 422),
    (CompatibilityError, "jc.compatibility.incompatible", 422),
    (ResourceLimitError, "jc.resource.limit_exceeded", 413),
    (ArtifactRejected, "jc.artifact.rejected", 422),
    (ProtocolError, "jc.protocol.invalid", 400),
)


@pytest.mark.unit
@pytest.mark.parametrize(("error_class", "expected_code", "expected_status"), EXPECTED_CODES)
def test_codes_and_statuses_are_stable(
    error_class: type[JCError],
    expected_code: str,
    expected_status: int,
) -> None:
    error = error_class("something failed")
    assert error.code == expected_code
    assert error.http_status == expected_status
    assert isinstance(error, JCError)
    assert isinstance(error, Exception)


@pytest.mark.unit
def test_base_error_defaults_are_stable() -> None:
    assert JCError.code == "jc.error.internal"
    assert JCError.http_status == 500
    assert JCError.title == "Internal Error"


@pytest.mark.unit
def test_details_are_defensively_copied_and_deeply_frozen() -> None:
    source: dict[str, object] = {"attempt": 3, "nested": {"hostile": True}}
    error = ValidationFailure("bad payload", source)

    source["attempt"] = 99
    nested = source["nested"]
    assert isinstance(nested, dict)
    nested["hostile"] = False

    assert error.details["attempt"] == 3
    frozen_nested = error.details["nested"]
    assert frozen_nested["hostile"] is True  # type: ignore[index]

    with pytest.raises(TypeError):
        error.details["attempt"] = 4  # type: ignore[index]
    with pytest.raises(TypeError):
        frozen_nested["hostile"] = False  # type: ignore[index]


@pytest.mark.unit
def test_error_without_details_has_empty_mapping() -> None:
    error = ConflictError("already exists")
    assert dict(error.details) == {}
    assert error.to_problem()["details"] == {}


@pytest.mark.unit
def test_problem_document_schema_and_values() -> None:
    error = NotFoundError("model moe_v9 is not registered", {"model_id": "moe_v9"})
    problem = error.to_problem(request_id="req-0001")

    assert set(problem) == {
        "type",
        "title",
        "status",
        "code",
        "detail",
        "request_id",
        "details",
    }
    assert problem["type"] == "urn:john-connor:error:jc.resource.not_found"
    assert problem["title"] == "Not Found"
    assert problem["status"] == 404
    assert problem["code"] == "jc.resource.not_found"
    assert problem["detail"] == "model moe_v9 is not registered"
    assert problem["request_id"] == "req-0001"
    assert problem["details"] == {"model_id": "moe_v9"}
    json.dumps(problem)


@pytest.mark.unit
def test_problem_document_request_id_is_optional() -> None:
    problem = ValidationFailure("invalid").to_problem()
    assert problem["request_id"] is None


@pytest.mark.unit
def test_security_violation_carries_severity() -> None:
    violation = SecurityViolation("signature mismatch", {"key_id": "k-1"}, severity="CRITICAL")

    assert violation.severity == "CRITICAL"
    assert violation.http_status == 403
    assert violation.code == "jc.security.violation"
    assert violation.to_problem()["details"] == {"key_id": "k-1", "severity": "CRITICAL"}


@pytest.mark.unit
def test_security_violation_defaults_to_medium() -> None:
    assert SecurityViolation("unverified origin").severity == "MEDIUM"


@pytest.mark.unit
@pytest.mark.parametrize("severity", SEVERITIES)
def test_security_violation_accepts_every_declared_severity(severity: str) -> None:
    assert SecurityViolation("event", severity=severity).severity == severity  # type: ignore[arg-type]


@pytest.mark.unit
def test_security_violation_rejects_unknown_severity() -> None:
    with pytest.raises(ValidationFailure, match="severity"):
        SecurityViolation("event", severity="SEVERE")  # type: ignore[arg-type]


@pytest.mark.unit
def test_str_is_stable_and_leaks_no_traceback() -> None:
    error = IntegrityError("digest mismatch", {"expected": "aa"})
    rendered = str(error)

    assert rendered == "jc.integrity.mismatch: digest mismatch"
    assert "Traceback" not in rendered
    assert 'File "' not in rendered


@pytest.mark.unit
def test_empty_message_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ValidationFailure("   ")


@pytest.mark.unit
def test_error_from_code_returns_the_registered_class() -> None:
    for error_class in ERROR_CLASSES:
        rebuilt = error_from_code(error_class.code, "from registry")
        assert type(rebuilt) is error_class
        assert rebuilt.code == error_class.code
        assert rebuilt.message == "from registry"


@pytest.mark.unit
def test_error_from_code_uses_title_when_message_is_omitted() -> None:
    rebuilt = error_from_code("jc.policy.denied")
    assert rebuilt.message == PolicyDenied.title
    assert rebuilt.code == "jc.policy.denied"


@pytest.mark.unit
def test_error_from_code_passes_details() -> None:
    rebuilt = error_from_code("jc.validation.failed", "bad", details={"field": "hidden_size"})
    assert rebuilt.details["field"] == "hidden_size"


@pytest.mark.unit
def test_unknown_code_is_a_loud_programming_error() -> None:
    assert error_class_for("jc.unknown.code") is None
    with pytest.raises(KeyError, match="unknown"):
        error_from_code("jc.unknown.code")


@pytest.mark.unit
def test_registry_exposes_every_stable_code() -> None:
    codes = known_error_codes()
    assert isinstance(codes, frozenset)
    for error_class in ERROR_CLASSES:
        assert error_class.code in codes
        assert error_class_for(error_class.code) is error_class


@pytest.mark.unit
def test_is_jc_error_narrows_our_errors_only() -> None:
    assert is_jc_error(ConflictError("conflict"))
    assert is_jc_error(ValidationFailure("invalid"))
    assert not is_jc_error(ValueError("not ours"))
    assert not is_jc_error("jc.validation.failed")
