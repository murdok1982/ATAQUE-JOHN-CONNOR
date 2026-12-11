"""Path-traversal and symlink resistance of the artifact store (AC-06, T-02).

The store's only input is a SHA-256 digest, so every hostile reference in this file must fail
validation *before* the filesystem is touched. The tests assert the typed error, the absence of
filesystem calls for malformed references, and that a symlink planted inside the store is refused
rather than followed.
"""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from john_connor.core.clock import FixedClock
from john_connor.storage.artifacts import ArtifactStore, PathResolutionError

pytestmark = pytest.mark.security

PAYLOAD = b"legit artifact"
FIXED_INSTANT = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)

HOSTILE_REFERENCES: tuple[str, ...] = (
    "../../etc/passwd",
    "../../../etc/passwd",
    "/etc/passwd",
    "/etc/shadow",
    "..%2f..%2fetc%2fpasswd",
    "..\\..\\etc\\passwd",
    "..\\..\\windows\\win.ini",
    "ab/cd/" + "0" * 64,
    "./" + "0" * 64,
    "0" * 64 + "/../../etc/passwd",
    "0" * 63,
    "0" * 65,
    "A" * 64,
    "Z" * 64,
    "g" * 64,
    "0" * 63 + "-",
    "0" * 64 + "\x00",
    "\x00" + "0" * 64,
    "",
    " ",
    ".",
    "..",
)


@pytest.fixture
def store(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / "artifacts", clock=FixedClock(FIXED_INSTANT))


def _make_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:  # exFAT and some sandboxes cannot express links
        pytest.skip(f"filesystem cannot create symlinks: {exc}")


def test_artifact_reference_cannot_escape_root(
    store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-06: traversal and absolute references are rejected before any filesystem access."""
    opened: list[str] = []
    real_open = os.open

    def spying_open(path: str | bytes, flags: int, *args: object, **kwargs: object) -> int:
        opened.append(os.fspath(path) if isinstance(path, (str, bytes)) else str(path))
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", spying_open)

    for hostile in ("../../etc/passwd", "/etc/passwd", "/etc/shadow", "..%2fetc%2fpasswd"):
        with pytest.raises(PathResolutionError):
            store.resolve(hostile)
        with pytest.raises(PathResolutionError):
            store.open(hostile)
        with pytest.raises(PathResolutionError):
            store.read_bytes(hostile)
        with pytest.raises(PathResolutionError):
            store.verify(hostile)
        with pytest.raises(PathResolutionError):
            store.exists(hostile)
        with pytest.raises(PathResolutionError):
            store.size(hostile)
        with pytest.raises(PathResolutionError):
            store.relative_path(hostile)

    assert opened == [], "a malformed reference must never reach os.open"

    ref = store.put_bytes(PAYLOAD, kind="dataset", media_type="application/octet-stream")
    assert store.read_bytes(ref.hash) == PAYLOAD
    assert store.resolve(ref.hash).is_relative_to(store.root)


@pytest.mark.parametrize("hostile", HOSTILE_REFERENCES)
def test_every_entry_point_rejects_malformed_reference(store: ArtifactStore, hostile: str) -> None:
    for call in (
        lambda: store.resolve(hostile),
        lambda: store.open(hostile),
        lambda: store.read_bytes(hostile),
        lambda: store.verify(hostile),
        lambda: store.exists(hostile),
        lambda: store.size(hostile),
        lambda: store.relative_path(hostile),
    ):
        with pytest.raises(PathResolutionError):
            call()

    assert list(store.root.iterdir()) == [store.root / ".tmp"]


@pytest.mark.parametrize("hostile", [None, 64, b"0" * 64, ["0" * 64]])
def test_non_string_reference_rejected(store: ArtifactStore, hostile: object) -> None:
    with pytest.raises(PathResolutionError):
        store.resolve(hostile)  # type: ignore[arg-type]
    with pytest.raises(PathResolutionError):
        store.exists(hostile)  # type: ignore[arg-type]


def test_uppercase_digest_is_rejected_not_normalized(
    store: ArtifactStore,
) -> None:
    with pytest.raises(PathResolutionError):
        store.relative_path("A" * 32 + "0" * 32)
    with pytest.raises(PathResolutionError):
        store.resolve("0" * 32 + "F" * 32)


def test_symlinked_artifact_is_never_followed(store: ArtifactStore, tmp_path: Path) -> None:
    secret = tmp_path / "outside-secret.txt"
    secret.write_bytes(b"SENSITIVE DATA OUTSIDE THE STORE")
    digest = hashlib.sha256(PAYLOAD).hexdigest()
    destination = store.root / digest[:2] / digest[2:4] / digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    _make_symlink(destination, secret)

    with pytest.raises(PathResolutionError):
        store.open(digest, verify=False)
    with pytest.raises(PathResolutionError):
        store.open(digest)
    with pytest.raises(PathResolutionError):
        store.read_bytes(digest)
    with pytest.raises(PathResolutionError):
        store.verify(digest)
    with pytest.raises(PathResolutionError):
        store.resolve(digest)
    with pytest.raises(PathResolutionError):
        store.size(digest)
    with pytest.raises(PathResolutionError):
        store.exists(digest)

    assert secret.read_bytes() == b"SENSITIVE DATA OUTSIDE THE STORE"


def test_symlinked_shard_directory_cannot_escape(store: ArtifactStore, tmp_path: Path) -> None:
    outside = tmp_path / "outside-shard"
    outside.mkdir()
    digest = hashlib.sha256(PAYLOAD).hexdigest()
    (outside / digest).write_bytes(PAYLOAD)
    shard = store.root / digest[:2]
    _make_symlink(shard, outside)

    with pytest.raises(PathResolutionError):
        store.open(digest, verify=False)
    with pytest.raises(PathResolutionError):
        store.read_bytes(digest)
    with pytest.raises(PathResolutionError):
        store.verify(digest)


@pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW"), reason="platform has no O_NOFOLLOW; guarded by symlink checks"
)
def test_open_uses_nofollow_flag(store: ArtifactStore, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = store.put_bytes(PAYLOAD, kind="dataset", media_type="application/octet-stream")
    observed: list[int] = []
    real_open = os.open

    def spying_open(path: str | bytes, flags: int, *args: object, **kwargs: object) -> int:
        observed.append(flags)
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", spying_open)

    with store.open(ref.hash) as handle:
        assert handle.read() == PAYLOAD

    assert observed, "open() must use os.open"
    assert all(flags & os.O_NOFOLLOW for flags in observed)


def test_hostile_reference_does_not_create_paths(store: ArtifactStore) -> None:
    before = sorted(store.root.rglob("*"))

    with pytest.raises(PathResolutionError):
        store.resolve("../../etc/passwd")
    with pytest.raises(PathResolutionError):
        store.resolve("ab/cd/" + "0" * 64)

    assert sorted(store.root.rglob("*")) == before
