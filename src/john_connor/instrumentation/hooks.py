"""Reversible diagnostic hooks with an explicit restore contract.

Instrumentation must be able to observe a module's forward pass (record an activation shape, time a
call, count invocations) without leaving anything behind. A leaked monkeypatch is a correctness
hazard in a scientific platform: it silently changes what a later experiment measures. This module
therefore offers one primitive - :class:`ReversibleHooks` - whose only guarantee is that detaching
restores *exactly* the attribute state that existed before attaching, and proves it after every
restore.

Diagnostic-only boundary
------------------------
A hook here is an observer: it receives the original callable and the call arguments, and its return
value *is* the module's return value. No provider or extractor path uses this module to inject
tensors into a layer, to alter weights, or to change a computation. The contract tests assert that
weights are bit-identical before and after a hooked forward pass.

Typed failures
--------------
Invalid attachment arguments raise :class:`ValidationFailure`; a restore that cannot reproduce the
original state raises :class:`HookRestoreError` after every *restorable* attachment has been undone,
so one broken module never leaves the rest patched. The context manager never masks an exception
raised by the body: a body failure propagates and the restore still runs in ``finally``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, Literal, Self

from john_connor.core.errors import JCError, ValidationFailure

__all__ = [
    "HookError",
    "HookFunction",
    "HookRestoreError",
    "ReversibleHooks",
]

#: ``hook(original, *args, **kwargs)`` - must return the module's return value unchanged.
HookFunction = Callable[..., Any]

_MAX_FAILURES_DETAIL: Final[int] = 8


class HookError(JCError):
    """Base class for instrumentation hook lifecycle failures."""

    code = "jc.instrumentation.hook_failed"
    http_status = 500
    title = "Instrumentation Hook Failed"


class HookRestoreError(HookError):
    """A hook could not be removed cleanly; the remaining hooks were still restored."""

    code = "jc.instrumentation.hook_restore_failed"
    http_status = 500
    title = "Instrumentation Hook Restore Failed"


def _owns_attribute(target: object, name: str) -> bool:
    """Return whether ``name`` lives in the instance dictionary (``False`` if there is none)."""
    try:
        return name in vars(target)
    except TypeError:
        return False


@dataclass(slots=True)
class _Attachment:
    """One reversible replacement of an attribute on a live object."""

    target: Any
    name: str
    original: HookFunction
    wrapper: HookFunction
    had_own_attribute: bool

    def restore(self) -> None:
        """Undo this attachment and verify the original attribute state is back.

        Raises:
            HookRestoreError: The attribute could not be restored or the restored state does not
                match the state observed at attach time.
        """
        try:
            if self.had_own_attribute:
                setattr(self.target, self.name, self.original)
            else:
                delattr(self.target, self.name)
        except (AttributeError, TypeError) as exc:
            raise HookRestoreError(
                "instrumentation hook could not be removed from its target",
                {
                    "reason": "RESTORE_REJECTED",
                    "name": self.name,
                    "target_type": type(self.target).__name__,
                    "exception": type(exc).__name__,
                },
            ) from exc

        if self.had_own_attribute:
            if getattr(self.target, self.name, None) is not self.original:
                raise HookRestoreError(
                    "restored attribute is not the original callable",
                    {
                        "reason": "RESTORE_MISMATCH",
                        "name": self.name,
                        "target_type": type(self.target).__name__,
                    },
                )
        elif _owns_attribute(self.target, self.name):
            raise HookRestoreError(
                "restore left a shadowing instance attribute behind",
                {
                    "reason": "RESTORE_LEAK",
                    "name": self.name,
                    "target_type": type(self.target).__name__,
                },
            )


class ReversibleHooks:
    """Attach diagnostic observers to module callables and always restore them.

    Usage::

        hooks = ReversibleHooks()
        with hooks:
            hooks.attach(module, "forward", lambda original, *a, **kw: original(*a, **kw))
            module(x)
        # ``module.forward`` is the original again, or HookRestoreError explains why not
    """

    def __init__(self) -> None:
        self._attachments: list[_Attachment] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        try:
            self.detach_all()
        except HookRestoreError:
            if exc_type is None:
                raise
            # A body exception is the primary failure: it must not be masked by restore noise.
        return False

    @property
    def is_active(self) -> bool:
        """Whether at least one hook is currently attached."""
        return bool(self._attachments)

    @property
    def attached(self) -> tuple[tuple[object, str], ...]:
        """``(target, attribute)`` pairs currently replaced, in attach order."""
        return tuple((attachment.target, attachment.name) for attachment in self._attachments)

    def attach(self, module: object, name: str, fn: HookFunction) -> None:
        """Replace ``module.<name>`` with an observer that delegates to ``fn``.

        Args:
            module: Any live object exposing a callable ``name`` attribute.
            name: Attribute to wrap (conventionally ``"forward"``).
            fn: ``fn(original, *args, **kwargs)``; its return value becomes the call result.

        Raises:
            ValidationFailure: The target is ``None``, ``name`` is not a callable attribute, ``fn``
                is not callable, or the same attribute is already attached.
        """
        if module is None:
            raise ValidationFailure(
                "hook target must be a live object",
                {"field": "module"},
            )
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValidationFailure(
                "hook attribute name must be a non-empty string",
                {"field": "name", "value": repr(name)},
            )
        if not callable(fn):
            raise ValidationFailure(
                "hook function must be callable",
                {"field": "fn", "value_type": type(fn).__name__},
            )
        original = getattr(module, name, None)
        if original is None or not callable(original):
            raise ValidationFailure(
                "hook attribute must exist and be callable",
                {"field": "name", "value": name, "target_type": type(module).__name__},
            )
        if any(
            attachment.target is module and attachment.name == name
            for attachment in self._attachments
        ):
            raise ValidationFailure(
                "this attribute already has an attached instrumentation hook",
                {"field": "name", "value": name, "target_type": type(module).__name__},
            )

        wrapper = _bind_wrapper(original=original, fn=fn, name=name)
        attachment = _Attachment(
            target=module,
            name=name,
            original=original,
            wrapper=wrapper,
            had_own_attribute=_owns_attribute(module, name),
        )
        setattr(module, name, wrapper)
        self._attachments.append(attachment)

    def detach_all(self) -> None:
        """Restore every attached attribute, newest first.

        Restoration is attempted for *all* attachments even when one fails, so a single hostile
        target cannot keep the rest of the process instrumented.

        Raises:
            HookRestoreError: At least one attachment could not be restored; the error names every
                failure that occurred, in restore order.
        """
        if not self._attachments:
            return
        attachments = self._attachments
        self._attachments = []
        failures: list[tuple[str, str, str]] = []
        for attachment in reversed(attachments):
            try:
                attachment.restore()
            except HookRestoreError as exc:
                reason = exc.details.get("reason")
                failures.append(
                    (
                        attachment.name,
                        type(attachment.target).__name__,
                        reason if isinstance(reason, str) else exc.code,
                    )
                )
        if failures:
            raise HookRestoreError(
                "one or more instrumentation hooks could not be restored",
                {
                    "reason": "HOOK_RESTORE_FAILED",
                    "failure_count": len(failures),
                    "failures": failures[:_MAX_FAILURES_DETAIL],
                },
            )


def _bind_wrapper(*, original: HookFunction, fn: HookFunction, name: str) -> HookFunction:
    """Build the replacement callable that forwards everything to ``fn``."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return fn(original, *args, **kwargs)

    functools.update_wrapper(wrapper, original)
    wrapper.__name__ = name
    return wrapper
