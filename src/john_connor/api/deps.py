"""FastAPI dependencies: the service container, resolved settings and the capability gate.

There is no authentication layer by design: this is a local, single-user instrument and the security
boundary is the loopback interface plus OS file permissions (``ARCHITECTURE.md §6``). What the API
*does* enforce is a server-side capability gate, deny-by-default:

======================  ==========================================================
Role                    Capability
======================  ==========================================================
``auditor``             read-only: health, config, list/get models, fingerprints
``researcher``          read plus representation capture and analysis
``operator``            mutations: model ingest/delete, key administration
``admin``               every capability
======================  ==========================================================

The role arrives in the ``X-JC-Role`` header. An absent header resolves to ``auditor`` (read only),
an unrecognised value is rejected with 403 instead of being downgraded silently, and the gate runs
as a route dependency - before the handler and before any domain call - so the read-only role can
never mutate evidence. The header is a *local capability label*, not an identity credential: it is
only meaningful because no non-loopback client can reach the process.

Routes declare the minimum capability with :func:`require_role`; the resolved role is never read
from the request body, a query parameter or a signed payload.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Final

from fastapi import Depends, Header, Request

from john_connor.api.errors import RoleDeniedError, UnknownRoleError
from john_connor.bootstrap import ServiceContainer
from john_connor.config.settings import JCSettings

__all__ = [
    "DEFAULT_ROLE",
    "ROLE_HEADER",
    "Role",
    "get_container",
    "get_role",
    "get_settings",
    "require_role",
]


class Role(StrEnum):
    """Capability label of the caller, ordered from read-only to full control."""

    AUDITOR = "auditor"
    RESEARCHER = "researcher"
    OPERATOR = "operator"
    ADMIN = "admin"

    @property
    def rank(self) -> int:
        """Monotonic capability rank; a route requires the caller's rank to be at least its own."""
        return _ROLE_RANKS[self]


#: Capability ranks. The order is the contract; it is intentionally not derived from the enum order.
_ROLE_RANKS: Final[MappingProxyType[Role, int]] = MappingProxyType(
    {
        Role.AUDITOR: 0,
        Role.RESEARCHER: 1,
        Role.OPERATOR: 2,
        Role.ADMIN: 3,
    }
)

#: Header carrying the local capability label.
ROLE_HEADER: Final[str] = "X-JC-Role"

#: Role resolved when the header is absent.
DEFAULT_ROLE: Final[Role] = Role.AUDITOR

#: Longest header value accepted before the strict role lookup (bounded before comparison).
_MAX_ROLE_LENGTH: Final[int] = 32


def get_container(request: Request) -> ServiceContainer:
    """Return the process-wide service graph bound to the application lifespan.

    Raises:
        RuntimeError: The lifespan has not initialized the container; the error boundary turns this
            into an opaque 500 rather than serving an uninitialized process.
    """
    container = getattr(request.app.state, "container", None)
    if not isinstance(container, ServiceContainer):
        raise RuntimeError("service container is not initialized")
    return container


def get_settings(
    container: Annotated[ServiceContainer, Depends(get_container)],
) -> JCSettings:
    """Return the immutable settings the container was built with."""
    return container.settings


def get_role(
    x_jc_role: Annotated[str, Header(alias=ROLE_HEADER)] = "auditor",
) -> Role:
    """Resolve the capability label from ``X-JC-Role``.

    The value is trimmed and lower-cased once; anything outside the four documented roles is a
    :class:`~john_connor.api.errors.UnknownRoleError` (403), never a silent downgrade.

    Raises:
        UnknownRoleError: The header value is not a documented role.
    """
    candidate = x_jc_role.strip().lower()
    try:
        return Role(candidate)
    except ValueError:
        raise UnknownRoleError(
            "unknown role in the X-JC-Role header; use one of auditor, researcher, operator, admin",
            {"header": ROLE_HEADER, "value": candidate[:_MAX_ROLE_LENGTH]},
        ) from None


def require_role(minimum: Role) -> Callable[[Role], Role]:
    """Build the dependency that enforces at least ``minimum`` capability.

    Returns:
        A FastAPI dependency that resolves the caller's role and rejects an insufficient one with
        403 before the handler runs.
    """

    def dependency(role: Annotated[Role, Depends(get_role)]) -> Role:
        if role.rank < minimum.rank:
            raise RoleDeniedError(
                f"role {role.value} cannot perform this operation; {minimum.value} is required",
                {"required_role": minimum.value, "resolved_role": role.value},
            )
        return role

    return dependency
