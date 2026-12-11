"""Unit tests for the frozen Result container."""

from __future__ import annotations

import pytest

from john_connor.core.errors import JCError, NotFoundError, ValidationFailure
from john_connor.core.result import Result


@pytest.mark.unit
def test_ok_carries_the_value_and_no_error() -> None:
    result = Result.ok(41)

    assert result.is_ok is True
    assert result.is_err is False
    assert result.value == 41
    assert result.err is None
    assert result.unwrap() == 41


@pytest.mark.unit
def test_ok_may_carry_none() -> None:
    result = Result.ok(None)

    assert result.is_ok is True
    assert result.unwrap() is None


@pytest.mark.unit
def test_fail_carries_the_error_and_no_value() -> None:
    error = NotFoundError("missing model", {"model_id": "moe_v9"})
    result = Result.fail(error)

    assert result.is_ok is False
    assert result.is_err is True
    assert result.err is error
    assert result.value is None


@pytest.mark.unit
def test_unwrap_raises_the_same_typed_error() -> None:
    error = ValidationFailure("bad shape", {"expected": [1, 64]})
    result = Result.fail(error)

    with pytest.raises(ValidationFailure) as captured:
        result.unwrap()

    assert captured.value is error
    assert captured.value.code == "jc.validation.failed"


@pytest.mark.unit
def test_unwrap_err_returns_the_error() -> None:
    error = NotFoundError("missing")
    assert Result.fail(error).unwrap_err() is error


@pytest.mark.unit
def test_unwrap_err_on_ok_raises_value_error() -> None:
    with pytest.raises(ValueError, match="ok Result"):
        Result.ok(1).unwrap_err()


@pytest.mark.unit
def test_unwrap_or_uses_default_only_on_failure() -> None:
    assert Result.ok(7).unwrap_or(0) == 7
    assert Result.fail(ValidationFailure("bad")).unwrap_or(0) == 0


@pytest.mark.unit
def test_map_transforms_ok_values() -> None:
    result = Result.ok(2).map(lambda value: value * 21)

    assert result.is_ok is True
    assert result.unwrap() == 42


@pytest.mark.unit
def test_map_short_circuits_on_failure_without_calling_the_function() -> None:
    error = ValidationFailure("bad")
    calls: list[int] = []

    def explode(value: int) -> int:
        calls.append(value)
        return value

    result = Result.fail(error).map(explode)

    assert calls == []
    assert result.is_err is True
    assert result.err is error


@pytest.mark.unit
def test_map_err_transforms_failures_only() -> None:
    original = ValidationFailure("bad input", {"field": "hidden_size"})
    transformed = Result.fail(original).map_err(
        lambda error: ValidationFailure(f"wrapped: {error.message}", {"cause": error.code})
    )

    assert transformed.is_err is True
    assert isinstance(transformed.err, ValidationFailure)
    assert transformed.err.message == "wrapped: bad input"
    assert transformed.err.details["cause"] == "jc.validation.failed"
    assert Result.ok(5).map_err(lambda error: error).unwrap() == 5


@pytest.mark.unit
def test_to_tuple_exposes_value_and_error() -> None:
    error = ValidationFailure("bad")
    assert Result.ok(3).to_tuple() == (3, None)
    assert Result.fail(error).to_tuple() == (None, error)


@pytest.mark.unit
def test_result_is_frozen() -> None:
    result = Result.ok(1)

    with pytest.raises(AttributeError):
        result._is_ok = False  # type: ignore[misc]


@pytest.mark.unit
def test_inconsistent_construction_is_rejected() -> None:
    error = ValidationFailure("bad")

    with pytest.raises(ValueError, match="successful Result"):
        Result(_is_ok=True, _error=error)
    with pytest.raises(ValueError, match="must carry a JCError"):
        Result(_is_ok=False)


@pytest.mark.unit
def test_repr_is_readable() -> None:
    assert repr(Result.ok(1)) == "Result.ok(1)"
    assert repr(Result.fail(ValidationFailure("bad"))).startswith("Result.fail(")


@pytest.mark.unit
def test_result_error_is_a_jc_error() -> None:
    result: Result[int] = Result.fail(NotFoundError("missing"))
    assert isinstance(result.err, JCError)
