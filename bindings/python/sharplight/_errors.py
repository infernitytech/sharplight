"""Exceptions for the statuses of the C API (docs/c-api.md, "Errors")."""

from __future__ import annotations

import ctypes

from . import _native


class SharplightError(Exception):
    """A C API call failed. ``status`` is the C status code, ``status_name`` its name (``"invalid_argument"``, ...)."""

    status: int = 9

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        if status is not None:
            self.status = status

    @property
    def status_name(self) -> str:
        return _native.text(_native.lib().sharplight_status_name(self.status)) or "unknown"


class InvalidArgumentError(SharplightError, ValueError):
    """A NULL, unknown or malformed argument, an unknown device or provider, a stale handle."""

    status = 1


class AbiMismatchError(SharplightError):
    status = 2


class InvalidStateError(SharplightError):
    """Not allowed now: the model is not loaded, the engine is being destroyed, or called from a callback."""

    status = 3


class FileError(SharplightError, OSError):
    """A file or folder is missing, unreadable or not writable."""

    status = 4


class ModelUnsupportedError(SharplightError):
    """The model's format, architecture or weights are not supported, its file is damaged, or the model cannot do this task."""

    status = 5


class OutOfMemoryError(SharplightError, MemoryError):
    """The model does not fit, or the device or host is out of memory."""

    status = 6


class DeviceLostError(SharplightError):
    """The driver lost the device. ``Engine.restart_required()`` tells whether to reload the model or restart the process."""

    status = 7


class CancelledError(SharplightError):
    """Cancelled through a :class:`Cancellation` (or by an exception raised in a callback)."""

    status = 8


class InternalError(SharplightError):
    status = 9


_BY_STATUS: dict[int, type[SharplightError]] = {
    cls.status: cls
    for cls in (
        InvalidArgumentError,
        AbiMismatchError,
        InvalidStateError,
        FileError,
        ModelUnsupportedError,
        OutOfMemoryError,
        DeviceLostError,
        CancelledError,
        InternalError,
    )
}


def check(status: int, error: ctypes.c_char_p) -> None:
    """Raises the exception of a failed call and releases its message."""
    message = None
    if error.value is not None:
        message = error.value.decode("utf-8", "replace")
        _native.lib().sharplight_free(ctypes.cast(error, ctypes.c_void_p))
        error.value = None
    if status == 0:
        return
    cls = _BY_STATUS.get(status, SharplightError)
    raise cls(message or f"Sharplight call failed with status {status}", status)
