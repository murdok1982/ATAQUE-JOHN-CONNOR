"""Unit tests for orthogonal Procrustes and its reflection policy (REQ-17, AC-13).

The analytic reference is exact: aligning ``X`` onto ``X @ Q`` for an orthogonal ``Q`` must return
``Q`` itself, because centring commutes with a right-multiplication by ``Q``. Tolerances:

- the rotation is recovered to ``1e-8`` and its orthogonality to ``1e-10`` (AC-13 figures), which is
  roughly four orders of magnitude above the round-off observed for double precision;
- ``det(R)`` is computed numerically, so the ``+1``/``-1`` assertions use ``abs=1e-12`` rather than
  an exact equality.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from john_connor.core.errors import ValidationFailure
from john_connor.representations.metrics import ProcrustesResult, procrustes

pytestmark = pytest.mark.unit

SEED = 20261211
FloatMatrix = NDArray[np.float64]


def _orthogonal(dim: int, seed: int, *, proper: bool) -> FloatMatrix:
    """Return an orthogonal matrix with ``det = +1`` (or ``-1`` when ``proper`` is False)."""
    rng = np.random.default_rng(seed)
    candidate = np.asarray(np.linalg.qr(rng.standard_normal((dim, dim)))[0])
    determinant = float(np.linalg.det(candidate))
    if (determinant > 0.0) != proper:
        candidate = candidate.copy()
        candidate[:, 0] = -candidate[:, 0]
    return candidate


def _source(n: int = 120, dim: int = 3, seed: int = SEED) -> FloatMatrix:
    """Return a full-rank source matrix with a non-zero column mean (centring is exercised)."""
    rng = np.random.default_rng(seed)
    return np.asarray(rng.standard_normal((n, dim)) + np.arange(1, dim + 1))


def test_orthogonal_recovery_and_reflection_policy() -> None:
    """AC-13: recover a known orthogonal map, and apply the documented reflection policy."""
    source = _source(dim=3)
    rotation = _orthogonal(3, SEED + 1, proper=True)
    target = source @ rotation

    result = procrustes(source, target)

    assert np.abs(result.rotation - rotation).max() < 1e-8
    assert np.linalg.norm(result.rotation.T @ result.rotation - np.eye(3)) < 1e-10
    assert result.residual < 1e-8
    assert result.scale == pytest.approx(1.0, abs=1e-12)
    assert result.reflected is False
    assert np.linalg.det(result.rotation) == pytest.approx(1.0, abs=1e-12)

    # An improper optimum is refused by default: the returned map stays a proper rotation.
    improper = _orthogonal(3, SEED + 2, proper=False)
    improper_target = source @ improper
    denied = procrustes(source, improper_target)
    allowed = procrustes(source, improper_target, allow_reflection=True)

    assert denied.reflected is False
    assert np.linalg.det(denied.rotation) == pytest.approx(1.0, abs=1e-12)
    assert denied.residual > 1.0

    assert allowed.reflected is True
    assert np.linalg.det(allowed.rotation) == pytest.approx(-1.0, abs=1e-12)
    assert np.abs(allowed.rotation - improper).max() < 1e-8
    assert allowed.residual < 1e-8

    # ``Y = -X`` in an odd dimension needs a reflection and is handled deterministically.
    negated_allowed = procrustes(source, -source, allow_reflection=True)
    assert np.abs(negated_allowed.rotation + np.eye(3)).max() < 1e-8
    assert negated_allowed.reflected is True
    assert negated_allowed.residual < 1e-8

    negated_denied = procrustes(source, -source)
    negated_denied_again = procrustes(source, -source)
    assert negated_denied.reflected is False
    assert np.linalg.det(negated_denied.rotation) == pytest.approx(1.0, abs=1e-12)
    assert negated_denied.residual > 1.0
    assert np.array_equal(negated_denied.rotation, negated_denied_again.rotation)
    assert negated_denied.residual == negated_denied_again.residual


def test_scale_and_translation_are_recovered() -> None:
    """A known similarity transform is recovered exactly under the documented convention.

    ``translation`` is ``mean(Y)`` in the centred parametrization
    ``align(X) = scale * (X - source_mean) @ R + translation``; the effective intercept in the
    original units is therefore ``translation - scale * source_mean @ R`` and must equal the
    injected offset.
    """
    source = _source(dim=4)
    rotation = _orthogonal(4, SEED + 3, proper=True)
    scale = 2.5
    offset = np.array([1.0, -2.0, 3.0, 4.0])
    target = scale * source @ rotation + offset

    result = procrustes(source, target)

    assert result.scale == pytest.approx(scale, rel=1e-12)
    assert np.allclose(result.translation, target.mean(axis=0), atol=1e-12)
    effective_intercept = result.translation - result.scale * (result.source_mean @ result.rotation)
    assert np.allclose(effective_intercept, offset, atol=1e-10)
    assert np.abs(result.rotation - rotation).max() < 1e-8
    assert result.residual < 1e-8
    assert np.allclose(result.transform(source), target, atol=1e-10)


def test_residual_is_monotone_in_the_noise_level() -> None:
    """The Frobenius residual grows with the perturbation it is supposed to measure."""
    source = _source(dim=5)
    rotation = _orthogonal(5, SEED + 4, proper=True)
    clean = source @ rotation
    rng = np.random.default_rng(SEED + 5)

    residuals = [
        procrustes(source, clean + level * rng.standard_normal(clean.shape)).residual
        for level in (0.0, 0.05, 0.5, 2.0)
    ]

    assert residuals[0] < 1e-8
    assert residuals[0] < residuals[1] < residuals[2] < residuals[3]


def test_rotation_is_orthogonal_for_any_rank_deficient_target() -> None:
    """Even when the target is degenerate the returned map stays orthogonal."""
    source = _source(dim=3, seed=SEED + 6)
    target = source.copy()
    target[:, 2] = 0.0

    result = procrustes(source, target, allow_reflection=True)

    assert np.linalg.norm(result.rotation.T @ result.rotation - np.eye(3)) < 1e-10
    assert np.abs(result.rotation @ result.rotation.T - np.eye(3)).max() < 1e-10
    assert np.isfinite(result.scale)
    assert result.scale >= 0.0


def test_procrustes_rejects_shape_mismatch_and_invalid_input() -> None:
    """Only isometric alignment of equally shaped matrices is in scope."""
    source = _source(dim=3)
    with pytest.raises(ValidationFailure, match="identical shapes"):
        procrustes(source, _source(n=120, dim=4, seed=SEED + 7))
    with pytest.raises(ValidationFailure, match="identical shapes"):
        procrustes(source, source[:-1])
    with pytest.raises(ValidationFailure, match="allow_reflection"):
        procrustes(source, source, allow_reflection="yes")  # type: ignore[arg-type]
    with pytest.raises(ValidationFailure, match="constant source"):
        procrustes(np.zeros((10, 2)), np.ones((10, 2)))
    with pytest.raises(ValidationFailure, match="non-finite"):
        procrustes(source, np.full(source.shape, np.nan))


def test_transform_validates_the_input_width() -> None:
    """``transform`` refuses a matrix whose width does not match the fitted rotation."""
    source = _source(dim=3)
    result = procrustes(source, _source(dim=3, seed=SEED + 8))

    with pytest.raises(ValidationFailure, match="aligned feature dimension"):
        result.transform(np.zeros((5, 2)))


def test_to_dict_is_json_friendly() -> None:
    """The fitted map is fully serializable for an adapter manifest."""
    source = _source(dim=2)
    payload = procrustes(source, source @ _orthogonal(2, SEED + 9, proper=True)).to_dict()

    assert payload["n_samples"] == 120
    assert isinstance(payload["rotation"], list)
    assert len(payload["rotation"]) == 2
    assert payload["reflected"] is False
    assert payload["residual"] < 1e-8


def test_result_is_frozen() -> None:
    """A result cannot be mutated after construction."""
    source = _source(dim=2)
    result: ProcrustesResult = procrustes(source, source)

    with pytest.raises(AttributeError):
        result.scale = 3.0  # type: ignore[misc]
