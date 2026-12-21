"""Typed error hierarchy for SWE Harbor trust, freeze, transfer, and regrade boundaries."""

from __future__ import annotations


class SWEHarborError(Exception):
    """Base error for SWE Harbor control-plane and verification invariants."""

    def __init__(self, message: str, *, code: str = "swe_harbor_error") -> None:
        super().__init__(message)
        self.code = code


class TrustedConfigError(SWEHarborError):
    """Raised before launching any agent when protocol, capabilities, mounts, or start bindings are invalid."""

    def __init__(self, message: str, *, code: str = "trusted_config_error") -> None:
        super().__init__(message, code=code)


class FreezeIntegrityError(SWEHarborError):
    """Raised when workspace writer revocation, path validation, or submission freezing fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "freeze_integrity_error",
        is_agent_violation: bool = True,
    ) -> None:
        super().__init__(message, code=code)
        self.is_agent_violation = is_agent_violation


class ArtifactTransferError(SWEHarborError):
    """Raised when Hop-1 (host collection) or Hop-2 (separate verifier upload) diverges from the frozen manifest."""

    def __init__(self, message: str, *, code: str = "artifact_transfer_error") -> None:
        super().__init__(message, code=code)


class RegradeGuardError(SWEHarborError):
    """Raised when a recorded source trial fails pre-regrade identity, answer_fingerprint, or immutability checks."""

    def __init__(self, message: str, *, code: str = "regrade_guard_error") -> None:
        super().__init__(message, code=code)
