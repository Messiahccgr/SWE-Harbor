"""Protocol-agnostic contracts for SWE Harbor (`evalcraft-design.md` §6.1–§6.4).

Zero dataset-name branching and zero imports of `harbor.swe_ark`:
both `trinity/v1` (SWE-Ark) and future `rectify/v1` (SWE-Rectify) implement `SWEProtocolBackend`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harbor.models.task.config import ArtifactConfig
from harbor.models.verifier.result import VerifierResult
from harbor.swe_harbor.errors import FreezeIntegrityError

VerdictOutcome = Literal["resolved", "unresolved", "indeterminate"]
ExecutionGroupKind = Literal[
    "product_eval", "test_on_gold", "test_on_faulty_mutant", "joint_run"
]
TestInstanceOutcome = Literal["pass", "fail", "skip", "error"]
GroupExecStatus = Literal[
    "ok",
    "prep_failed",
    "build_failed",
    "cleanup_failed",
    "timeout",
    "infra_error",
    "aborted",
    "contradictory_report",
    "command_failed_without_failing_test",
    "unparsed_or_empty_report",
]
EvidenceMode = Literal["structured_report", "fixture_callback"]
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    return sha256_bytes(canonical_json_bytes(payload))


def tree_and_mode_digest(
    files: dict[str, bytes], modes: dict[str, str] | None = None
) -> str:
    mode_map = modes or {}
    payload = {
        k: [sha256_bytes(v), mode_map.get(k, "100644")]
        for k, v in sorted(files.items())
    }
    return canonical_sha256(payload)


def validate_safe_relpath(relpath: str, *, forbid_git: bool = True) -> str:
    """Validate canonical POSIX relative path without parent traversal, backslashes, or `.git` segments."""
    if (
        not isinstance(relpath, str)
        or not relpath
        or "\x00" in relpath
        or "\\" in relpath
    ):
        raise FreezeIntegrityError(
            f"Unsafe relative path: {relpath!r}", code="unsafe_relpath"
        )
    if relpath.startswith("/") or re.match(r"^[A-Za-z]:", relpath):
        raise FreezeIntegrityError(
            f"Absolute or drive path rejected: {relpath!r}", code="unsafe_relpath"
        )
    parts = PurePosixPath(relpath).parts
    if not parts or any(p in {"", ".", ".."} for p in parts):
        raise FreezeIntegrityError(
            f"Traversal segment rejected in path: {relpath!r}", code="unsafe_relpath"
        )
    if forbid_git and any(p.casefold() == ".git" for p in parts):
        raise FreezeIntegrityError(
            f"Reserved .git segment rejected in path: {relpath!r}",
            code="reserved_git_path",
        )
    if any(p.casefold() == ".swe_harbor_export" for p in parts):
        raise FreezeIntegrityError(
            f"Reserved export segment rejected in path: {relpath!r}",
            code="reserved_export_path",
        )
    norm = "/".join(parts)
    if norm != relpath:
        raise FreezeIntegrityError(
            f"Non-canonical relative path rejected: {relpath!r}",
            code="noncanonical_relpath",
        )
    return norm


def validate_tree_structure_and_symlinks(
    files: dict[str, bytes],
    modes: dict[str, str],
    *,
    max_entries: int = 50_000,
    max_total_bytes: int = 512 * 1024 * 1024,
) -> None:
    """Validate path safety, case/parent-prefix collisions, entry/size bounds, and component-wise symlink safety."""
    if len(files) > max_entries:
        raise FreezeIntegrityError(
            f"Tree entry count {len(files)} exceeds limit {max_entries}",
            code="entry_limit_exceeded",
        )
    seen_cf: set[str] = set()
    ancestors_cf: set[str] = set()
    total_bytes = 0
    symlinks: dict[str, bytes] = {}

    for rel, raw in sorted(files.items()):
        norm = validate_safe_relpath(rel, forbid_git=True)
        cf = norm.casefold()
        if cf in seen_cf:
            raise FreezeIntegrityError(
                f"Case-insensitive path collision: {norm!r}", code="case_collision"
            )
        seen_cf.add(cf)
        total_bytes += len(raw)
        if total_bytes > max_total_bytes:
            raise FreezeIntegrityError(
                f"Tree total bytes {total_bytes} exceeds limit {max_total_bytes}",
                code="byte_limit_exceeded",
            )
        mode = modes.get(rel) or modes.get(norm) or "100644"
        if mode not in {"100644", "100755", "120000"}:
            raise FreezeIntegrityError(
                f"Unsupported file mode {mode!r} on {norm!r}", code="invalid_file_mode"
            )
        if mode == "120000":
            symlinks[norm] = raw
        parts = PurePosixPath(norm).parts
        for idx in range(1, len(parts)):
            ancestors_cf.add(PurePosixPath(*parts[:idx]).as_posix().casefold())

    for rel in files:
        if rel.casefold() in ancestors_cf:
            raise FreezeIntegrityError(
                f"File or symlink path {rel!r} collides with parent directory prefix",
                code="prefix_parent_collision",
            )

    if symlinks:
        validate_symlink_graph_in_memory(symlinks)


def validate_symlink_graph_in_memory(symlinks: dict[str, bytes]) -> None:
    """Component-by-component POSIX symlink resolution check blocking escapes, `.git` jumps, and cycles."""
    targets: dict[str, list[str]] = {}
    for name, raw in sorted(symlinks.items()):
        validate_safe_relpath(name, forbid_git=True)
        if not raw or len(raw) > 4095 or raw.startswith(b"/") or b"\x00" in raw:
            raise FreezeIntegrityError(
                f"Unsafe symlink target on {name!r}", code="unsafe_symlink"
            )
        targets[name] = raw.decode("utf-8", errors="surrogateescape").split("/")

    for name, target in targets.items():
        stack = name.split("/")[:-1]
        pending = deque(target)
        hops = 1
        while pending:
            part = pending.popleft()
            if part in ("", "."):
                continue
            if part == "..":
                if not stack:
                    raise FreezeIntegrityError(
                        f"Symlink {name!r} escapes repository root",
                        code="unsafe_symlink_escape",
                    )
                stack.pop()
                continue
            if part.casefold() in {".git", ".swe_harbor_export"}:
                raise FreezeIntegrityError(
                    f"Symlink {name!r} targets reserved directory {part!r}",
                    code="unsafe_symlink_reserved",
                )
            linked = targets.get("/".join([*stack, part]))
            if linked is None:
                stack.append(part)
            else:
                hops += 1
                if hops > 40:
                    raise FreezeIntegrityError(
                        f"Symlink cycle or depth > 40 detected on {name!r}",
                        code="symlink_cycle",
                    )
                pending.extendleft(reversed(linked))


class AnswerFingerprintInputs(BaseModel):
    """All public/runtime conditions seen by the agent; any change requires re-answering (§6.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    task_version: str
    binding_id: str
    repo_start_digests: dict[str, str]
    git_view_digests: dict[str, str]
    readonly_companion_digests: dict[str, str] = Field(default_factory=dict)
    statement_digest: str
    public_inputs_digest: str
    materials_digest: str
    writable_roots: tuple[str, ...]
    allowed_roles: tuple[str, ...]
    exclusion_rules: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    agent_image_ref: str
    network_mode: str
    allowed_hosts: tuple[str, ...] = ()
    agent_bundle_sha256: str = ""
    agent_timeout_sec: float = 600.0
    agent_user: str = "agent"
    effective_task_digest: str = ""
    extra_instructions_digest: str = ""


class GraderFingerprintInputs(BaseModel):
    """All private verification conditions; changes permit regrading without re-running the agent (§6.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_id: str
    backend_version: str
    spec_digest: str
    overlay_digest: str
    controls_digest: str
    runtime_plan_digest: str
    parser_version: str
    verifier_image_ref: str
    effective_verifier_digest: str = ""


def compute_answer_fingerprint(inputs: AnswerFingerprintInputs) -> str:
    payload = inputs.model_dump(mode="json")
    if not payload.get("agent_bundle_sha256"):
        payload.pop("agent_bundle_sha256", None)
    return canonical_sha256(payload)


def compute_grader_fingerprint(inputs: GraderFingerprintInputs) -> str:
    return canonical_sha256(inputs.model_dump(mode="json"))


class FrozenEntry(BaseModel):
    """One file or symlink entry inside the control-plane frozen submission manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repo_alias: str
    relpath: str
    kind: Literal["file", "symlink"]
    mode: Literal["100644", "100755", "120000"]
    size: int = Field(ge=0)
    sha256: str
    link_target: str | None = None


class RepoFreezeSummary(BaseModel):
    """Per-writable-repository summary in `swe_harbor_frozen_manifest.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repo_alias: str
    container_root: str
    export_source_dir: str
    artifact_destination: str
    has_unmerged_git_index: bool = False
    unmerged_git_paths: tuple[str, ...] = ()
    entry_count: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    tree_digest: str


class FrozenSubmissionManifest(BaseModel):
    """Control-plane authoritative submission receipt produced after stopping all agent writers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    wire_version: Literal[1] = 1
    attempt_id: str
    trial_key: str
    protocol_id: str
    collection_generation: int = Field(default=1, ge=1)
    start_digests: dict[str, str]
    exclusion_rules: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    repos: tuple[RepoFreezeSummary, ...]
    entries: tuple[FrozenEntry, ...]
    decision_file_present: bool = False
    decision_file_sha256: str | None = None
    decision_file_size: int | None = None
    decision_payload: dict[str, Any] | None = None
    verified_agent_self_test: bool = False
    self_test_receipts: tuple[dict[str, Any], ...] = ()
    agent_exec_commands_digest: str = ""
    patch_submission_present: bool = False
    patch_file_sha256: str | None = None
    patch_file_size: int | None = None
    patch_repo_aliases: tuple[str, ...] = ()
    manifest_sha256: str

    @classmethod
    def build(
        cls,
        *,
        attempt_id: str,
        trial_key: str,
        protocol_id: str,
        collection_generation: int,
        start_digests: dict[str, str],
        exclusion_rules: dict[str, tuple[str, ...]],
        repos: tuple[RepoFreezeSummary, ...],
        entries: tuple[FrozenEntry, ...],
        decision_file_present: bool,
        decision_file_sha256: str | None,
        decision_payload: dict[str, Any] | None,
        decision_file_size: int | None = None,
        verified_agent_self_test: bool = False,
        self_test_receipts: tuple[dict[str, Any], ...] = (),
        agent_exec_commands_digest: str = "",
        patch_submission_present: bool = False,
        patch_file_sha256: str | None = None,
        patch_file_size: int | None = None,
        patch_repo_aliases: tuple[str, ...] = (),
    ) -> FrozenSubmissionManifest:
        norm_patch_aliases = tuple(sorted(set(patch_repo_aliases)))
        norm_receipts = tuple(copy.deepcopy(r) for r in self_test_receipts)
        body = {
            "wire_version": 1,
            "attempt_id": attempt_id,
            "trial_key": trial_key,
            "protocol_id": protocol_id,
            "collection_generation": collection_generation,
            "start_digests": dict(sorted(start_digests.items())),
            "exclusion_rules": {k: list(v) for k, v in sorted(exclusion_rules.items())},
            "repos": [r.model_dump(mode="json") for r in repos],
            "entries": [e.model_dump(mode="json") for e in entries],
            "decision_file_present": decision_file_present,
            "decision_file_sha256": decision_file_sha256,
            "decision_file_size": decision_file_size,
            "decision_payload": decision_payload,
            "verified_agent_self_test": verified_agent_self_test,
            "self_test_receipts": [dict(r) for r in norm_receipts],
            "agent_exec_commands_digest": agent_exec_commands_digest,
            "patch_submission_present": patch_submission_present,
            "patch_file_sha256": patch_file_sha256,
            "patch_file_size": patch_file_size,
            "patch_repo_aliases": list(norm_patch_aliases),
        }
        digest = canonical_sha256(body)
        return cls(
            attempt_id=attempt_id,
            trial_key=trial_key,
            protocol_id=protocol_id,
            collection_generation=collection_generation,
            start_digests=start_digests,
            exclusion_rules=exclusion_rules,
            repos=repos,
            entries=entries,
            decision_file_present=decision_file_present,
            decision_file_sha256=decision_file_sha256,
            decision_file_size=decision_file_size,
            decision_payload=decision_payload,
            verified_agent_self_test=verified_agent_self_test,
            self_test_receipts=norm_receipts,
            agent_exec_commands_digest=agent_exec_commands_digest,
            patch_submission_present=patch_submission_present,
            patch_file_sha256=patch_file_sha256,
            patch_file_size=patch_file_size,
            patch_repo_aliases=norm_patch_aliases,
            manifest_sha256=digest,
        )

    def verify_digest(self) -> bool:
        data = self.model_dump(mode="json")
        expected = data.pop("manifest_sha256")
        return canonical_sha256(data) == expected


class TaskRef(BaseModel):
    """Trusted reference to a frozen published task binding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_root_sha256: str
    release_id: str
    binding_id: str
    task_id: str
    task_version: str
    protocol_id: str
    required_capabilities: tuple[str, ...] = ()
    private_handle_key: str = ""


class StartRef(BaseModel):
    """Actual starting workspace `W` per repository, companion snapshots, and write authorization."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    repo_trees: dict[str, dict[str, bytes]]
    repo_modes: dict[str, dict[str, str]]
    repo_git_admin: dict[str, dict[str, bytes]] = Field(default_factory=dict)
    git_receipts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    readonly_companions: dict[str, dict[str, bytes]] = Field(default_factory=dict)
    readonly_companion_modes: dict[str, dict[str, str]] = Field(default_factory=dict)
    writable_repo_roots: dict[str, str] = Field(
        default_factory=lambda: {"primary": "/workspace"}
    )
    allowed_roles: tuple[str, ...] = ("product",)
    excluded_untracked_dirs: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    active_handoff_plan: dict[str, Any] | None = None
    handoff_receipt_sha256: str = ""
    agent_timeout_sec: float = 600.0
    agent_user: str = "agent"
    agent_network_mode: Literal["no-network", "allowlist"] = "no-network"
    agent_allowed_hosts: tuple[str, ...] = ()
    agent_bundle_sha256: str = ""
    effective_task_digest: str = ""
    effective_verifier_digest: str = ""
    extra_instructions_digest: str = ""

    @model_validator(mode="after")
    def _validate_agent_network_and_bundle(self) -> StartRef:
        from harbor.swe_harbor.network import validate_agent_network_policy

        policy = validate_agent_network_policy(
            self.agent_network_mode,
            self.agent_allowed_hosts,
            (),
            is_verifier=False,
            require_preflight_urls=False,
        )
        object.__setattr__(self, "agent_network_mode", policy.network_mode)
        object.__setattr__(self, "agent_allowed_hosts", policy.allowed_hosts)
        if self.agent_bundle_sha256 and not _HEX64_RE.fullmatch(
            self.agent_bundle_sha256
        ):
            raise ValueError(
                f"StartRef.agent_bundle_sha256 must be empty or a 64-hex SHA-256 digest, got {self.agent_bundle_sha256!r}"
            )
        return self


class PreparedTrialMaterial(BaseModel):
    """Output of `SWEProtocolBackend.prepare(task_ref, start_ref)`."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    task_ref: TaskRef
    public_instruction: str
    public_inputs: dict[str, bytes] = Field(default_factory=dict)
    submission_schema: dict[str, Any] = Field(default_factory=dict)
    artifact_configs: tuple[ArtifactConfig, ...]
    agent_image_ref: str
    verifier_image_ref: str
    verifier_private_token: str
    answer_fingerprint: str
    grader_fingerprint: str
    required_capabilities: tuple[str, ...] = ()


class AttemptContext(BaseModel):
    """Immutable context for one registered attempt passed to `plan` and `decide`."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    attempt_id: str
    trial_key: str
    task_ref: TaskRef
    start_ref: StartRef
    answer_fingerprint: str
    grader_fingerprint: str
    effective_grader_fingerprint: str = ""
    evidence_mode: EvidenceMode = "structured_report"
    run_generation: int = 1


class SubmissionRef(BaseModel):
    """Reconciled submission consumed by `plan`: strictly mutually exclusive `reconciled_tree` vs `patch`."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    submission_kind: Literal["reconciled_tree", "patch"] = "reconciled_tree"
    submission_sha256: str = Field(min_length=1)
    frozen_manifest_sha256: str = Field(min_length=1)
    repo_trees: dict[str, dict[str, bytes]] = Field(default_factory=dict)
    repo_modes: dict[str, dict[str, str]] = Field(default_factory=dict)
    unmerged_git_repos: tuple[str, ...] = ()
    decision: str | None = None
    rationale: str | None = None
    self_verified_noop: bool = False
    self_verification_evidence: str = ""
    verified_agent_self_test: bool = False
    self_test_receipts: tuple[dict[str, Any], ...] = ()
    # Reserved for SWE-Rectify (`rectify/v1`) patch replay mode (`M5`):
    unified_patch: str | None = None
    repo_patches: dict[str, str] = Field(default_factory=dict)
    patch_base_digests: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_submission_kind_exclusivity(self) -> SubmissionRef:
        if self.submission_kind == "reconciled_tree":
            if (
                self.unified_patch is not None
                or bool(self.repo_patches)
                or bool(self.patch_base_digests)
            ):
                raise ValueError(
                    "reconciled_tree SubmissionRef cannot carry unified_patch, repo_patches, or patch_base_digests"
                )
        else:
            if self.repo_trees or self.repo_modes:
                raise ValueError(
                    "patch SubmissionRef must not carry pre-populated repo_trees/repo_modes"
                )
            eff_patches = dict(self.repo_patches)
            if self.unified_patch is not None:
                if not self.unified_patch.strip():
                    raise ValueError(
                        "patch SubmissionRef requires a non-empty unified_patch"
                    )
                if (
                    "primary" in eff_patches
                    and eff_patches["primary"] != self.unified_patch
                ):
                    raise ValueError(
                        "Conflicting unified_patch and repo_patches['primary'] on patch SubmissionRef"
                    )
                eff_patches.setdefault("primary", self.unified_patch)
            if not eff_patches or any(
                not k or not v.strip() for k, v in eff_patches.items()
            ):
                raise ValueError(
                    "patch SubmissionRef requires non-empty unified patch bytes per target repo"
                )
            if set(eff_patches.keys()) != set(self.patch_base_digests.keys()):
                raise ValueError(
                    f"patch SubmissionRef repo_patches keys {sorted(eff_patches)} != patch_base_digests keys {sorted(self.patch_base_digests)}"
                )
            for r_key, b_dig in self.patch_base_digests.items():
                if not isinstance(b_dig, str) or not _HEX64_RE.fullmatch(b_dig):
                    raise ValueError(
                        f"patch SubmissionRef patch_base_digests[{r_key!r}] must be a 64-hex SHA-256 digest, got {b_dig!r}"
                    )
            object.__setattr__(self, "repo_patches", eff_patches)
            if self.unified_patch is None and "primary" in eff_patches:
                object.__setattr__(self, "unified_patch", eff_patches["primary"])
        return self


class ExecutionGroupSpec(BaseModel):
    """One isolated execution group scheduled by `plan` and run without cross-group state sharing."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    group_id: str = Field(min_length=1)
    group_kind: ExecutionGroupKind
    depends_on: tuple[str, ...] = ()
    repo_alias: str = "primary"
    base_digest: str
    assembled_repo_trees: dict[str, dict[str, bytes]]
    assembled_repo_modes: dict[str, dict[str, str]]
    readonly_companion_trees: dict[str, dict[str, bytes]] = Field(default_factory=dict)
    readonly_companion_modes: dict[str, dict[str, str]] = Field(default_factory=dict)
    role_description: str
    overlay_summary: dict[str, Any] = Field(default_factory=dict)
    prep_commands: tuple[dict[str, Any], ...] = ()
    native_rebuild_commands: tuple[dict[str, Any], ...] = ()
    build_commands: tuple[dict[str, Any], ...] = ()
    test_commands: tuple[dict[str, Any], ...] = ()
    timeout_sec: int = Field(default=300, ge=1)
    required_targets: tuple[str, ...] = ()
    expected_fail_targets: tuple[str, ...] = ()
    parser_version: str = "evalcraft_parser.v1"
    metadata: dict[str, Any] = Field(default_factory=dict)


def _compute_execution_plan_digest_payload(
    *,
    plan_version: int,
    attempt_id: str,
    trial_key: str,
    run_generation: int,
    answer_fingerprint: str,
    grader_fingerprint: str,
    submission_sha256: str,
    protocol_id: str,
    is_terminal: bool,
    terminal_outcome: VerdictOutcome | None,
    terminal_reason: str | None,
    terminal_checks: dict[str, str],
    terminal_counts: dict[str, int],
    terminal_submetrics: dict[str, Any],
    groups: tuple[ExecutionGroupSpec, ...],
    plan_metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "plan_version": plan_version,
        "attempt_id": attempt_id,
        "trial_key": trial_key,
        "run_generation": run_generation,
        "answer_fingerprint": answer_fingerprint,
        "grader_fingerprint": grader_fingerprint,
        "submission_sha256": submission_sha256,
        "protocol_id": protocol_id,
        "is_terminal": is_terminal,
        "terminal_outcome": terminal_outcome,
        "terminal_reason": terminal_reason,
        "terminal_checks": dict(sorted(terminal_checks.items())),
        "terminal_counts": dict(sorted(terminal_counts.items())),
        "terminal_submetrics": terminal_submetrics,
        "plan_metadata": plan_metadata,
        "groups": [
            {
                "group_id": g.group_id,
                "group_kind": g.group_kind,
                "depends_on": list(g.depends_on),
                "repo_alias": g.repo_alias,
                "base_digest": g.base_digest,
                "tree_digests": {
                    alias: tree_and_mode_digest(t, g.assembled_repo_modes.get(alias))
                    for alias, t in sorted(g.assembled_repo_trees.items())
                },
                "companion_digests": {
                    calias: tree_and_mode_digest(
                        ct, g.readonly_companion_modes.get(calias)
                    )
                    for calias, ct in sorted(g.readonly_companion_trees.items())
                },
                "role_description": g.role_description,
                "overlay_summary": g.overlay_summary,
                "prep_commands": list(g.prep_commands),
                "native_rebuild_commands": list(g.native_rebuild_commands),
                "build_commands": list(g.build_commands),
                "test_commands": list(g.test_commands),
                "timeout_sec": g.timeout_sec,
                "required_targets": list(g.required_targets),
                "expected_fail_targets": list(g.expected_fail_targets),
                "parser_version": g.parser_version,
                "metadata": g.metadata,
            }
            for g in groups
        ],
    }


class ExecutionPlan(BaseModel):
    """Immutable execution plan returned by `SWEProtocolBackend.plan(attempt, submission)`."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    plan_version: Literal[1] = 1
    attempt_id: str
    trial_key: str = ""
    run_generation: int = 1
    answer_fingerprint: str = ""
    grader_fingerprint: str = ""
    submission_sha256: str
    protocol_id: str
    is_terminal: bool = False
    terminal_outcome: VerdictOutcome | None = None
    terminal_reason: str | None = None
    terminal_checks: dict[str, str] = Field(default_factory=dict)
    terminal_counts: dict[str, int] = Field(default_factory=dict)
    terminal_submetrics: dict[str, Any] = Field(default_factory=dict)
    groups: tuple[ExecutionGroupSpec, ...] = ()
    plan_metadata: dict[str, Any] = Field(default_factory=dict)
    plan_sha256: str

    @model_validator(mode="after")
    def _validate_terminal_and_non_empty_groups(self) -> ExecutionPlan:
        if self.is_terminal:
            if (
                self.terminal_outcome is None
                or self.terminal_reason is None
                or self.terminal_reason == ""
            ):
                raise ValueError(
                    "Terminal ExecutionPlan requires terminal_outcome and terminal_reason"
                )
            if len(self.groups) > 0:
                raise ValueError(
                    "Terminal ExecutionPlan must not schedule execution groups"
                )
        elif len(self.groups) == 0:
            raise ValueError(
                "Non-terminal ExecutionPlan must schedule at least one ExecutionGroupSpec"
            )
        group_ids = [g.group_id for g in self.groups]
        if len(group_ids) != len(set(group_ids)):
            raise ValueError(f"Duplicate execution group IDs in plan: {group_ids}")
        return self

    def compute_expected_digest(self) -> str:
        payload = _compute_execution_plan_digest_payload(
            plan_version=self.plan_version,
            attempt_id=self.attempt_id,
            trial_key=self.trial_key,
            run_generation=self.run_generation,
            answer_fingerprint=self.answer_fingerprint,
            grader_fingerprint=self.grader_fingerprint,
            submission_sha256=self.submission_sha256,
            protocol_id=self.protocol_id,
            is_terminal=self.is_terminal,
            terminal_outcome=self.terminal_outcome,
            terminal_reason=self.terminal_reason,
            terminal_checks=self.terminal_checks,
            terminal_counts=self.terminal_counts,
            terminal_submetrics=self.terminal_submetrics,
            groups=self.groups,
            plan_metadata=self.plan_metadata,
        )
        return canonical_sha256(payload)

    def verify_plan_digest(self) -> bool:
        return self.compute_expected_digest() == self.plan_sha256

    def verify_matches_context(self, attempt: AttemptContext) -> tuple[bool, str]:
        """Cross-verify plan digest AND attempt/protocol/generation/dual-fingerprint bindings (`B8`)."""
        if not self.verify_plan_digest():
            return False, "tampered_execution_plan_digest"
        if self.attempt_id != attempt.attempt_id:
            return False, "plan_attempt_id_mismatch"
        if self.protocol_id != attempt.task_ref.protocol_id:
            return False, "plan_protocol_id_mismatch"
        if self.run_generation != attempt.run_generation:
            return False, "plan_run_generation_mismatch"
        if self.trial_key and self.trial_key != attempt.trial_key:
            return False, "plan_trial_key_mismatch"
        if (
            self.answer_fingerprint
            and self.answer_fingerprint != attempt.answer_fingerprint
        ):
            return False, "plan_answer_fingerprint_mismatch"
        if (
            self.grader_fingerprint
            and self.grader_fingerprint != attempt.grader_fingerprint
        ):
            return False, "plan_grader_fingerprint_mismatch"
        plan_ev_mode = self.plan_metadata.get("evidence_mode")
        if plan_ev_mode is not None and str(plan_ev_mode) != attempt.evidence_mode:
            return False, "plan_evidence_mode_mismatch"
        return True, "ok"

    @classmethod
    def create(
        cls,
        *,
        attempt_id: str,
        submission_sha256: str,
        protocol_id: str,
        trial_key: str = "",
        run_generation: int = 1,
        answer_fingerprint: str = "",
        grader_fingerprint: str = "",
        groups: tuple[ExecutionGroupSpec, ...] = (),
        is_terminal: bool = False,
        terminal_outcome: VerdictOutcome | None = None,
        terminal_reason: str | None = None,
        terminal_checks: dict[str, str] | None = None,
        terminal_counts: dict[str, int] | None = None,
        terminal_submetrics: dict[str, Any] | None = None,
        plan_metadata: dict[str, Any] | None = None,
    ) -> ExecutionPlan:
        copied_groups = copy.deepcopy(groups)
        copied_checks = copy.deepcopy(terminal_checks or {})
        copied_counts = copy.deepcopy(terminal_counts or {})
        copied_submetrics = copy.deepcopy(terminal_submetrics or {})
        copied_meta = copy.deepcopy(plan_metadata or {})
        digest_payload = _compute_execution_plan_digest_payload(
            plan_version=1,
            attempt_id=attempt_id,
            trial_key=trial_key,
            run_generation=run_generation,
            answer_fingerprint=answer_fingerprint,
            grader_fingerprint=grader_fingerprint,
            submission_sha256=submission_sha256,
            protocol_id=protocol_id,
            is_terminal=is_terminal,
            terminal_outcome=terminal_outcome,
            terminal_reason=terminal_reason,
            terminal_checks=copied_checks,
            terminal_counts=copied_counts,
            terminal_submetrics=copied_submetrics,
            groups=copied_groups,
            plan_metadata=copied_meta,
        )
        return cls(
            attempt_id=attempt_id,
            trial_key=trial_key,
            run_generation=run_generation,
            answer_fingerprint=answer_fingerprint,
            grader_fingerprint=grader_fingerprint,
            submission_sha256=submission_sha256,
            protocol_id=protocol_id,
            is_terminal=is_terminal,
            terminal_outcome=terminal_outcome,
            terminal_reason=terminal_reason,
            terminal_checks=copied_checks,
            terminal_counts=copied_counts,
            terminal_submetrics=copied_submetrics,
            groups=copied_groups,
            plan_metadata=copied_meta,
            plan_sha256=canonical_sha256(digest_payload),
        )


class GroupObservation(BaseModel):
    """Untrusted sandbox execution observation bound to `(attempt_id, submission_sha256, plan_sha256, group_id)`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt_id: str
    submission_sha256: str
    plan_sha256: str
    group_id: str
    run_generation: int = 1
    exec_status: GroupExecStatus
    failed_phase: str | None = None
    attribution_proven: bool = False
    report_complete: bool = False
    infra_error: str | None = None
    loaded_sources: dict[str, str] = Field(default_factory=dict)
    built_artifacts: dict[str, str] = Field(default_factory=dict)
    sides_executed: tuple[str, ...] = ()
    instance_results: dict[str, TestInstanceOutcome] = Field(default_factory=dict)
    failure_details: dict[str, dict[str, Any]] = Field(default_factory=dict)
    collected_test_digests: dict[str, dict[str, Any]] = Field(default_factory=dict)
    duplicate_or_contradictory_ids: tuple[str, ...] = ()
    command_return_codes: tuple[int, ...] = ()
    step_report_sha256s: dict[str, str] = Field(default_factory=dict)
    step_observations: tuple[dict[str, Any], ...] = ()
    raw_report_sha256: str
    evidence_refs: tuple[str, ...] = ()


def compute_structured_raw_report_sha256(
    *,
    attempt_id: str,
    plan_sha256: str,
    group_id: str,
    run_generation: int,
    step_report_sha256s: dict[str, str],
    step_observations: Sequence[dict[str, Any]],
    instance_results: dict[str, TestInstanceOutcome],
    failure_details: dict[str, dict[str, Any]],
    collected_test_digests: dict[str, dict[str, Any]],
    command_return_codes: Sequence[int],
    built_artifacts: dict[str, str] | None = None,
) -> str:
    """Compute canonical cryptographic binding digest across step report SHAs and parsed structured observations (`M2`)."""
    return canonical_sha256(
        {
            "attempt_id": attempt_id,
            "plan_sha256": plan_sha256,
            "group_id": group_id,
            "run_generation": int(run_generation),
            "reports": dict(step_report_sha256s),
            # Includes loaded-source maps, actual binary mappings, auxiliary
            # parser reports, call counts and collection evidence per step.
            "steps": [dict(so) for so in step_observations],
            "built_artifacts": dict(built_artifacts or {}),
            "instance_results": dict(instance_results),
            "failure_details": dict(failure_details),
            "collected_test_digests": dict(collected_test_digests),
            "command_return_codes": [int(x) for x in command_return_codes],
        }
    )


class SWEVerdict(BaseModel):
    """Authoritative control-plane verdict persisted alongside `execution_plan.json` and `observations.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verdict_version: Literal[1] = 1
    attempt_id: str
    trial_key: str
    protocol_id: str
    run_generation: int = 1
    outcome: VerdictOutcome
    reason: str
    plan_sha256: str
    submission_sha256: str
    answer_fingerprint: str
    grader_fingerprint: str
    effective_grader_fingerprint: str = ""
    checks: dict[str, str] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    submetrics: dict[str, Any] = Field(default_factory=dict)
    group_summaries: dict[str, dict[str, Any]] = Field(default_factory=dict)
    evidence_refs: tuple[str, ...] = ()


def map_verdict_to_harbor_result(verdict: SWEVerdict) -> VerifierResult:
    """Map control-plane `SWEVerdict` to single-key Harbor `VerifierResult` (`evalcraft-design.md` §6.3).

    - `resolved` -> `rewards={"reward": 1}`
    - `unresolved` -> `rewards={"reward": 0}`
    - `indeterminate` -> `rewards=None` (never coerced to 0; submetrics remain in private control-plane verdict).
    """
    if verdict.outcome == "resolved":
        return VerifierResult(rewards={"reward": 1})
    if verdict.outcome == "unresolved":
        return VerifierResult(rewards={"reward": 0})
    return VerifierResult(rewards=None)


class SWEProtocolBackend(ABC):
    """Protocol interface implemented by `trinity/v1` (SWE-Ark) and reserved for `rectify/v1` (SWE-Rectify)."""

    @property
    @abstractmethod
    def protocol_id(self) -> str: ...

    @property
    @abstractmethod
    def backend_version(self) -> str: ...

    @property
    @abstractmethod
    def supported_capabilities(self) -> frozenset[str]: ...

    @abstractmethod
    def prepare(
        self, task_ref: TaskRef, start_ref: StartRef
    ) -> PreparedTrialMaterial: ...

    @abstractmethod
    def plan(
        self, attempt: AttemptContext, submission: SubmissionRef
    ) -> ExecutionPlan: ...

    @abstractmethod
    def decide(
        self,
        attempt: AttemptContext,
        plan: ExecutionPlan,
        observations: tuple[GroupObservation, ...],
    ) -> SWEVerdict: ...
