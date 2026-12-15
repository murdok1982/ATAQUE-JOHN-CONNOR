"""Pre-allocation tensor denial-of-service guards (T-08, AC-29)."""

from __future__ import annotations

import resource

import pytest

from john_connor.defense.pipeline import PayloadTensorError, validate_tensor_declaration
from john_connor.models.fingerprint import TensorDosGuardError

pytestmark = pytest.mark.security


def _assert_guard(shape: list[int]) -> TensorDosGuardError:
    with pytest.raises(TensorDosGuardError) as caught:
        validate_tensor_declaration(shape, "float32")
    assert caught.value.details.get("reason") == "TENSOR_DOS_GUARD"
    assert "tensor_dos_guard" in caught.value.code
    return caught.value


@pytest.mark.security
def test_oversized_declaration_rejected_pre_allocation() -> None:
    """AC-29: 2,000,000,001 elements is rejected before any allocation, RSS growth < 32 MiB."""
    before_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for _ in range(1_000):
        error = _assert_guard([3, 1_000_000])
        assert error.details.get("max_elements") == 2_000_000
    after_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    growth_mib = max(0, after_kib - before_kib) / 1024.0
    assert growth_mib < 32.0


@pytest.mark.security
def test_negative_and_overflowing_shapes_rejected() -> None:
    _assert_guard([-1, 8])
    _assert_guard([0, 8])
    overflow = _assert_guard([1_000_000, 1_000_000, 1_000_000, 1_000_000])
    assert overflow.details.get("overflow") is True
    _assert_guard([1, 2, 3, 4, 5])
    _assert_guard([1_000_001, 1])
    _assert_guard([2**40, 2**40])


@pytest.mark.security
def test_declared_bytes_must_match_shape_and_ceiling() -> None:
    with pytest.raises(TensorDosGuardError):
        validate_tensor_declaration([4, 8], "float32", payload_bytes=5 * 1024 * 1024)
    with pytest.raises(PayloadTensorError):
        validate_tensor_declaration([4, 8], "float32", payload_bytes=4)
