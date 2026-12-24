"""SWE Harbor: Protocol-agnostic SWE evaluation harness for Terminal-Bench Harbor (`evalcraft-design.md` §6)."""

from harbor.swe_harbor.accounting import (
    AttemptAccountingSummary,
    reconcile_attempt_ledger,
)
from harbor.swe_harbor.agent_bundle import (
    AGENT_BUNDLE_CONTAINER_ROOT,
    ResolvedAgentBundle,
    pack_agent_bundle,
    resolve_agent_bundle,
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
from harbor.swe_harbor.docker import (
    SWEHarborDockerEnvironment,
    run_docker_network_preflight,
)
from harbor.swe_harbor.errors import (
    ArtifactTransferError,
    FreezeIntegrityError,
    RegradeGuardError,
    SWEHarborError,
    TrustedConfigError,
)
from harbor.swe_harbor.network import (
    BLOCKED_ALLOWLIST_DOMAINS,
    DEFAULT_EGRESS_SIDECAR_IMAGE,
    AgentNetworkMode,
    AgentNetworkPolicy,
    NetworkPreflightResult,
    validate_agent_network_policy,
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
    "AGENT_BUNDLE_CONTAINER_ROOT",
    "BLOCKED_ALLOWLIST_DOMAINS",
    "DEFAULT_EGRESS_SIDECAR_IMAGE",
    "AgentNetworkMode",
    "AgentNetworkPolicy",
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
    "NetworkPreflightResult",
    "PreparedTrialMaterial",
    "RegisteredAttemptRecord",
    "RegradeGuardError",
    "RegradeValidationReport",
    "RepoFreezeSummary",
    "ResolvedAgentBundle",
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
    "pack_agent_bundle",
    "reconcile_attempt_ledger",
    "resolve_agent_bundle",
    "run_docker_network_preflight",
    "validate_agent_network_policy",
    "validate_regrade_source",
]
