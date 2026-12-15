"""Safe text rendering helpers for decoded or payload-derived strings (REQ-50, UI-08).

Decoded text, labels and metadata are untrusted data. Any HTML/SVG rendering path must pass them
through :func:`escape_untrusted_text`; the dashboard uses DOM ``textContent`` instead of markup.
"""

from __future__ import annotations

import html
from typing import Final

__all__ = ["MAX_RENDERED_TEXT_LENGTH", "escape_untrusted_text"]

MAX_RENDERED_TEXT_LENGTH: Final[int] = 4096


def escape_untrusted_text(value: object, *, max_length: int = MAX_RENDERED_TEXT_LENGTH) -> str:
    """Return an HTML/SVG-escaped, bounded string for untrusted text.

    Quotes are escaped so the result is safe in attribute context as well as text nodes.
    """
    if not isinstance(value, str):
        value = str(value)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    return html.escape(value[:max_length], quote=True)
