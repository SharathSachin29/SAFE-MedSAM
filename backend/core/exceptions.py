"""Typed domain exceptions mapped to standardized HTTP API errors."""

from __future__ import annotations


class SAFEMedSAMError(Exception):
    """Base error with explicit HTTP status code and machine-readable code."""

    def __init__(self, message: str, *, code: str = "internal_error", status_code: int = 500, detail: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.detail = detail or {}


class ValidationError(SAFEMedSAMError):
    def __init__(self, message: str, *, code: str = "invalid_request", detail: dict | None = None) -> None:
        super().__init__(message, code=code, status_code=400, detail=detail)


class NotFoundError(SAFEMedSAMError):
    def __init__(self, message: str, *, code: str = "not_found", detail: dict | None = None) -> None:
        super().__init__(message, code=code, status_code=404, detail=detail)


class CheckpointError(SAFEMedSAMError):
    def __init__(self, message: str, *, code: str = "checkpoint_error", status_code: int = 500, detail: dict | None = None) -> None:
        super().__init__(message, code=code, status_code=status_code, detail=detail)


class QueueBusyError(SAFEMedSAMError):
    def __init__(self, message: str, *, code: str = "queue_full", detail: dict | None = None) -> None:
        super().__init__(message, code=code, status_code=503, detail=detail)


class GPUMemoryError(SAFEMedSAMError):
    def __init__(self, message: str, *, code: str = "gpu_oom", detail: dict | None = None) -> None:
        super().__init__(message, code=code, status_code=503, detail=detail)


class InferenceError(SAFEMedSAMError):
    def __init__(self, message: str, *, code: str = "inference_error", detail: dict | None = None) -> None:
        super().__init__(message, code=code, status_code=500, detail=detail)


class PayloadTooLargeError(SAFEMedSAMError):
    def __init__(self, message: str, *, code: str = "payload_too_large", detail: dict | None = None) -> None:
        super().__init__(message, code=code, status_code=413, detail=detail)
