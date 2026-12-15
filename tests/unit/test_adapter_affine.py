"""Regression test for AC-17: dimension mismatch rejected before any artifact write."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from john_connor.adapters.affine import AffineAdapter
from john_connor.core.errors import CompatibilityError
from john_connor.storage.artifacts import ArtifactStore

pytestmark = pytest.mark.unit


def test_dim_mismatch_rejected_before_write(tmp_path: Path) -> None:
    """An adapter rejects a wrong-width matrix before any file enters the artifact store."""
    root = tmp_path / "artifacts"
    store = ArtifactStore(root)
    rng = np.random.default_rng(20261211)
    source = rng.standard_normal((32, 4))
    target = rng.standard_normal((32, 4))
    adapter = AffineAdapter(src_dim=4, dst_dim=4, seed=20261211)
    adapter.fit(source, target)
    with pytest.raises(CompatibilityError) as caught:
        adapter.transform(np.zeros((3, 5)))
    assert caught.value.details["reason"] == "DIM_MISMATCH"
    # No artifact/reference was created by the rejected call.
    assert not any(path.is_file() for path in root.rglob("*"))
    assert store.exists("0" * 64) is False
