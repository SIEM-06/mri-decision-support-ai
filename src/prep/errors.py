"""The one error type of the preparation step."""

from __future__ import annotations


class PrepError(ValueError):
    """The scans cannot be prepared. The message is Turkish because the user sees it.

    ``code`` is stable and meant for programs; the message may be reworded.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
