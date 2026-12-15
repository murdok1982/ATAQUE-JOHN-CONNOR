"""Application service for explicit, evidence-bounded semantic decoding (REQ-24).

The probe is fitted per request from persisted, digest-verified training representations supplied
by the caller. No hidden global decoder exists, and a missing/unknown representation is a typed
404 before any arithmetic. A decoder score is a ranked research observation, never ground truth
and never an authorization vote.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import safetensors.numpy as safetensors_numpy

from john_connor.core.errors import IntegrityError, ValidationFailure
from john_connor.decoding.probe import RidgeProbe
from john_connor.decoding.ranking import top_k_candidates

__all__ = ["DECODER_CAVEAT", "DecodeApplicationService"]

DECODER_CAVEAT: Final[str] = (
    "Ranked candidates are structural probe scores over synthetic/observed representations; "
    "they are not semantic ground truth, authorization evidence, or a claim of understanding."
)


class DecodeApplicationService:
    """Load verified representation artifacts and fit a pure ridge probe per request."""

    def __init__(self, *, representations: Any, artifacts: Any) -> None:
        self._representations = representations
        self._artifacts = artifacts

    def decode(
        self,
        *,
        representation_id: str,
        train_representation_ids: Sequence[str],
        labels: Sequence[int],
        top_k: int,
        alpha: float,
    ) -> dict[str, Any]:
        """Fit on the training set, score the query and return ranked candidates."""
        train = np.stack(
            [self._vector(identifier) for identifier in train_representation_ids],
            axis=0,
        )
        query = self._vector(representation_id).reshape(1, -1)
        if query.shape[1] != train.shape[1]:
            raise ValidationFailure(
                "query and training representations have different widths",
                {"query_width": int(query.shape[1]), "train_width": int(train.shape[1])},
            )
        probe = RidgeProbe(alpha=alpha, seed=0)
        probe.fit(train, list(labels))
        probabilities = probe.predict_proba(query)
        ranked = top_k_candidates(probabilities, probe.classes_, k=top_k)[0]
        return {
            "representation_id": representation_id,
            "candidates": [
                {
                    "class_label": int(item.class_label),
                    "score": float(item.score),
                    "rank": int(item.rank),
                }
                for item in ranked
            ],
            "n_train": int(train.shape[0]),
            "n_classes": len(probe.classes_),
            "note": DECODER_CAVEAT,
        }

    def _vector(self, representation_id: str) -> npt.NDArray[np.float64]:
        record = self._representations.get(representation_id)
        raw = self._artifacts.read_bytes(record.artifact_hash, verify=True)
        try:
            arrays = safetensors_numpy.load(raw)
        except Exception as exc:  # safetensors raises its own error type
            raise IntegrityError(
                "representation artifact is not a valid safetensors payload",
                {"representation_id": representation_id},
            ) from exc
        if not isinstance(arrays, dict) or "values" not in arrays:
            raise IntegrityError(
                "representation artifact has no 'values' tensor",
                {"representation_id": representation_id},
            )
        values = np.asarray(arrays["values"], dtype=np.float64)
        if values.size == 0 or not bool(np.isfinite(values).all()):
            raise IntegrityError(
                "representation artifact contains empty or non-finite values",
                {"representation_id": representation_id},
            )
        width = int(values.shape[-1])
        rows = values.reshape(-1, width)
        if rows.shape[0] > 1:
            return rows.mean(axis=0)
        return np.asarray(rows[0], dtype=np.float64)
