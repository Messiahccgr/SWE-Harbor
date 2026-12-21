"""SWE Harbor: Protocol-agnostic SWE evaluation harness for Terminal-Bench Harbor (`evalcraft-design.md` §6)."""

from harbor.swe_harbor.accounting import (
    AttemptAccountingSummary,
    reconcile_attempt_ledger,
)
from harbor.swe_harbor.contracts import (
    AnswerFingerprintInputs,
    AttemptContext,
    ExecutionGroupKind,
    ExecutionGroupSpec,
    ExecutionPlan,
    FrozenEntry,
    FrozenSubmissionManifest,
    GraderFingerprintInputs,
    GroupObservation,
    PreparedTrialMaterial,
    RepoFreezeSummary,
    StartRef,
    SubmissionRef,
    SWEProtocolBackend,
    SWEVerdict,
    TaskRef,
    TestInstanceOutcome,
    VerdictOutcome,
    compute_answer_fingerprint,
    compute_grader_fingerprint,
    map_verdict_to_harbor_result,
)
from harbor.swe_harbor.docker import SWEHarborDockerEnvironment
from harbor.swe_harbor.errors import (
    ArtifactTransferError,
    FreezeIntegrityError,
    RegradeGuardError,
    SWEHarborError,
    TrustedConfigError,
)
from harbor.swe_harbor.registry import (
    RegisteredAttemptRecord,
    TrustedControlStore,
    TrustedProtocolRegistry,
)
from harbor.swe_harbor.regrade_guard import (
    RegradeValidationReport,
    validate_regrade_source,
)
from harbor.swe_harbor.verifier import SWEHarborVerifier

__all__ = [
    "AnswerFingerprintInputs",
    "ArtifactTransferError",
    "AttemptAccountingSummary",
    "AttemptContext",
    "ExecutionGroupKind",
    "ExecutionGroupSpec",
    "ExecutionPlan",
    "FreezeIntegrityError",
    "FrozenEntry",
    "FrozenSubmissionManifest",
    "GraderFingerprintInputs",
    "GroupObservation",
    "PreparedTrialMaterial",
    "RegisteredAttemptRecord",
    "RegradeGuardError",
    "RegradeValidationReport",
    "RepoFreezeSummary",
    "SWEHarborDockerEnvironment",
    "SWEHarborError",
    "SWEHarborVerifier",
    "SWEProtocolBackend",
    "SWEVerdict",
    "StartRef",
    "SubmissionRef",
    "TaskRef",
    "TestInstanceOutcome",
    "TrustedConfigError",
    "TrustedControlStore",
    "TrustedProtocolRegistry",
    "VerdictOutcome",
    "compute_answer_fingerprint",
    "compute_grader_fingerprint",
    "map_verdict_to_harbor_result",
    "reconcile_attempt_ledger",
    "validate_regrade_source",
]
