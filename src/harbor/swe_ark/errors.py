"""Typed error hierarchy for SWE-Ark ReleaseBundle verification and DevScape orchestration."""

from __future__ import annotations

from harbor.swe_harbor.errors import SWEHarborError


class SWEArkError(SWEHarborError):
    """Base error for SWE-Ark Stage 3 evaluation."""

    def __init__(self, message: str, *, code: str = "swe_ark_error") -> None:
        super().__init__(message, code=code)


class BundleIntegrityError(SWEArkError):
    """Raised when a ReleaseBundle v1 fails SHA-256 commitment, schema, symlink, or Git view verification."""

    def __init__(self, message: str, *, code: str = "bundle_integrity_error") -> None:
        super().__init__(message, code=code)
