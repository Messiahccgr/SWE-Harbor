"""Trusted protocol registry, pre-registered attempt handles, and control-plane evidence persistence.

Security invariant (`evalcraft-design.md` §6.1 & Codex review §§1–5):
- Protocol backends (`trinity/v1` active; `rectify/v1` reserved) are registered ONLY by the trusted launcher.
- Task directories, repository configs, `task_labels`, and agent outputs can NEVER choose or override a protocol,
  dynamic import path, or private store directory.
- Attempt directory paths use collision-free `<safe_prefix>__<sha256_20>` encoding, persist uniqueness across
  `TrustedControlStore` restarts, bind frozen manifests strictly to `(attempt_id, trial_key, start_digests)`,
  and release active leases / revoke runtime handles upon verification or termination.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import tempfile
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from harbor.swe_harbor.contracts import (
    AttemptContext,
    EvidenceMode,
    ExecutionGroupSpec,
    ExecutionPlan,
    FrozenSubmissionManifest,
    GroupObservation,
    PreparedTrialMaterial,
    StartRef,
    SubmissionRef,
    SWEProtocolBackend,
    SWEVerdict,
    TaskRef,
    canonical_json_bytes,
    canonical_sha256,
    sha256_bytes,
    tree_and_mode_digest,
)
from harbor.swe_harbor.errors import (
    FreezeIntegrityError,
    SWEHarborError,
    TrustedConfigError,
)

RESERVED_UNIMPLEMENTED_PROTOCOLS = frozenset({"rectify/v1"})


def encode_collision_free_id(raw_id: str, *, label: str = "attempt_id") -> str:
    """Encode an arbitrary identifier into a collision-free single-component directory name (`M4`)."""
    if not isinstance(raw_id, str) or not raw_id.strip() or "\x00" in raw_id:
        raise SWEHarborError(
            f"Empty or NUL-containing {label}", code=f"invalid_{label}"
        )
    safe_prefix = (
        "".join(
            ch if (ch.isascii() and (ch.isalnum() or ch in "-.")) else "_"
            for ch in raw_id
        ).strip("._-")
        or "id"
    )
    digest20 = sha256_bytes(raw_id.encode("utf-8"))[:20]
    return f"{safe_prefix[:40]}__{digest20}"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_s = tempfile.mkstemp(prefix=f".tmp-{path.name}-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_s, path)
    except Exception:
        if os.path.exists(tmp_s):
            os.unlink(tmp_s)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(payload))


class TrustedProtocolRegistry:
    """Trusted control-plane mapping from `protocol_id` -> `SWEProtocolBackend`."""

    def __init__(self) -> None:
        self._backends: dict[str, SWEProtocolBackend] = {}

    def register(self, backend: SWEProtocolBackend) -> None:
        pid = backend.protocol_id
        if not pid or "/" not in pid:
            raise TrustedConfigError(
                f"Protocol ID must follow '<family>/<version>', got {pid!r}",
                code="invalid_protocol_id",
            )
        if pid in self._backends and self._backends[pid] is not backend:
            raise TrustedConfigError(
                f"Duplicate registration for protocol {pid!r}",
                code="duplicate_protocol",
            )
        self._backends[pid] = backend

    def resolve(
        self,
        protocol_id: str,
        *,
        required_capabilities: tuple[str, ...] = (),
    ) -> SWEProtocolBackend:
        """Resolve a registered backend and verify capability union BEFORE any agent starts."""
        if not protocol_id:
            raise TrustedConfigError(
                "Empty protocol_id rejected", code="missing_protocol_id"
            )
        if protocol_id not in self._backends:
            if protocol_id in RESERVED_UNIMPLEMENTED_PROTOCOLS:
                raise TrustedConfigError(
                    f"Protocol {protocol_id!r} is reserved for next-stage integration and not yet activated",
                    code="reserved_protocol_inactive",
                )
            raise TrustedConfigError(
                f"Unknown or untrusted evaluation protocol {protocol_id!r}",
                code="unknown_protocol",
            )
        backend = self._backends[protocol_id]
        missing = sorted(
            set(required_capabilities) - set(backend.supported_capabilities)
        )
        if missing:
            raise TrustedConfigError(
                f"Backend {protocol_id!r} lacks required capabilities: {missing}",
                code="insufficient_backend_capabilities",
            )
        return backend

    @property
    def registered_protocols(self) -> tuple[str, ...]:
        return tuple(sorted(self._backends))


class RegisteredAttemptRecord(BaseModel):
    """Pre-registered `TrialKey <-> trial_uuid <-> attempt_id` binding persisted on disk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt_id: str
    attempt_token: str = ""
    trial_key: str
    trial_uuid: str
    trial_name: str
    task_name: str
    task_checksum: str = ""
    effective_task_digest: str = ""
    bundle_root_sha256: str = ""
    task_id: str = ""
    task_version: str = ""
    protocol_id: str
    backend_version: str = ""
    answer_fingerprint: str
    grader_fingerprint: str
    effective_grader_fingerprint: str = ""
    evidence_mode: EvidenceMode = "structured_report"
    run_generation: int = 1
    is_regrade: bool = False
    source_attempt_id: str | None = None
    lease_owner_id: str = ""
    verdict_relpath: str = ""
    verdict_sha256: str = ""
    plan_sha256: str = ""
    observations_sha256: str = ""
    status: str = "registered"
    active_lease: bool = True
    blocked_reason: str | None = None


@dataclass
class ActiveAttemptRuntime:
    """In-memory handle binding live `StartRef`, pinned `SWEProtocolBackend`, and reconciled Hop-1 state."""

    record: RegisteredAttemptRecord
    backend: SWEProtocolBackend
    task_ref: TaskRef
    start_ref: StartRef
    prepared: PreparedTrialMaterial
    attempt_ctx: AttemptContext
    freeze_status: str = "pending"
    freeze_error_code: str | None = None
    freeze_error_detail: str | None = None
    agent_violation_reason: str | None = None
    frozen_manifest: FrozenSubmissionManifest | None = None
    hop1_verified_submission: SubmissionRef | None = None
    hop1_error: str | None = None
    verifier_consumed: bool = False


_ACTIVE_STORES_BY_ID: dict[str, TrustedControlStore] = {}


def get_active_control_store(store_id: str) -> TrustedControlStore:
    store = _ACTIVE_STORES_BY_ID.get(store_id)
    if store is None:
        raise TrustedConfigError(
            f"Unknown or expired TrustedControlStore handle {store_id!r}",
            code="unknown_control_store",
        )
    return store


class TrustedControlStore:
    """Host-only control-plane store holding attempt bindings, frozen manifests, and versioned verdicts."""

    def __init__(
        self,
        control_root: Path,
        registry: TrustedProtocolRegistry,
        *,
        forbidden_overlap_roots: tuple[Path, ...] = (),
        group_executor: Callable[
            [AttemptContext, ExecutionPlan, ExecutionGroupSpec, Any], GroupObservation
        ]
        | None = None,
    ) -> None:
        resolved = control_root.resolve()
        for froot in forbidden_overlap_roots:
            f_res = froot.resolve()
            if (
                resolved == f_res
                or resolved.is_relative_to(f_res)
                or f_res.is_relative_to(resolved)
            ):
                raise TrustedConfigError(
                    f"Trusted control_root {resolved} must not overlap {f_res}",
                    code="control_root_overlap",
                )
        resolved.mkdir(parents=True, exist_ok=True)
        self.root = resolved
        self.registry = registry
        self.group_executor = group_executor
        self.store_id = f"store_{secrets.token_hex(12)}"
        self._thread_lock = threading.RLock()
        self._attempts_by_token: dict[str, ActiveAttemptRuntime] = {}
        self._attempts_by_id: dict[str, ActiveAttemptRuntime] = {}
        self._persisted_records_by_id: dict[str, RegisteredAttemptRecord] = {}
        self._load_existing_registrations()
        _ACTIVE_STORES_BY_ID[self.store_id] = self

    @contextmanager
    def _exclusive_store_lock(self) -> Generator[None]:
        """Serialize registrations across both threads and separate store instances sharing `self.root` (`B10c`)."""
        lock_p = self.root / ".registry.lock"
        with self._thread_lock:
            lock_fd = os.open(str(lock_p), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)

    def _claim_attempt_exclusively(self, attempt_id: str, adir: Path) -> Path:
        """Atomically create `adir / '.claim.lock'` with `O_CREAT | O_EXCL` so concurrent callers cannot both win (`B10c`)."""
        with self._exclusive_store_lock():
            if (
                attempt_id in self._attempts_by_id
                or attempt_id in self._persisted_records_by_id
                or (adir / "attempt_registration.json").exists()
                or (adir / ".claim.lock").exists()
            ):
                raise TrustedConfigError(
                    f"Duplicate attempt_id {attempt_id!r} (persisted or active registration already exists)",
                    code="duplicate_attempt_id",
                )
            adir.mkdir(parents=True, exist_ok=True)
            claim_p = adir / ".claim.lock"
            try:
                fd = os.open(str(claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
            except FileExistsError as exc:
                raise TrustedConfigError(
                    f"Concurrent duplicate attempt_id {attempt_id!r} rejected",
                    code="duplicate_attempt_id",
                ) from exc
            return claim_p

    def _load_existing_registrations(self) -> None:
        attempts_root = self.root / "attempts"
        if not attempts_root.is_dir():
            return
        for child in sorted(attempts_root.iterdir()):
            reg_p = child / "attempt_registration.json"
            if child.is_dir() and reg_p.is_file():
                doc = json.loads(reg_p.read_text(encoding="utf-8"))
                doc.setdefault("attempt_token", "")
                rec = RegisteredAttemptRecord.model_validate(doc)
                self._persisted_records_by_id[rec.attempt_id] = rec

    def close(self) -> None:
        _ACTIVE_STORES_BY_ID.pop(self.store_id, None)

    def attempt_dir(self, attempt_id: str) -> Path:
        encoded = encode_collision_free_id(attempt_id, label="attempt_id")
        return self.root / "attempts" / encoded

    def get_persisted_record(self, attempt_id: str) -> RegisteredAttemptRecord | None:
        if attempt_id in self._attempts_by_id:
            return self._attempts_by_id[attempt_id].record
        if attempt_id in self._persisted_records_by_id:
            return self._persisted_records_by_id[attempt_id]
        reg_p = self.attempt_dir(attempt_id) / "attempt_registration.json"
        if reg_p.is_file():
            doc = json.loads(reg_p.read_text(encoding="utf-8"))
            doc.setdefault("attempt_token", "")
            rec = RegisteredAttemptRecord.model_validate(doc)
            self._persisted_records_by_id[attempt_id] = rec
            return rec
        return None

    def register_attempt(
        self,
        *,
        attempt_id: str,
        trial_key: str,
        trial_uuid: UUID,
        trial_name: str,
        task_name: str,
        task_ref: TaskRef,
        start_ref: StartRef,
        run_generation: int = 1,
        is_regrade: bool = False,
        source_attempt_id: str | None = None,
        backend_override: SWEProtocolBackend | None = None,
        task_checksum: str = "",
        effective_grader_fingerprint: str = "",
    ) -> ActiveAttemptRuntime:
        """Preflight protocol & capabilities via `prepare`, hold Active Lease, and persist unique registration (`B10c`)."""
        adir = self.attempt_dir(attempt_id)
        claim_p = self._claim_attempt_exclusively(attempt_id, adir)
        committed = False
        try:
            if backend_override is not None:
                if backend_override.protocol_id != task_ref.protocol_id:
                    raise TrustedConfigError(
                        f"backend_override protocol {backend_override.protocol_id!r} != {task_ref.protocol_id!r}",
                        code="protocol_mismatch",
                    )
                missing = sorted(
                    set(task_ref.required_capabilities)
                    - set(backend_override.supported_capabilities)
                )
                if missing:
                    raise TrustedConfigError(
                        f"Override backend {backend_override.protocol_id!r} lacks required capabilities: {missing}",
                        code="insufficient_backend_capabilities",
                    )
                backend = backend_override
            else:
                backend = self.registry.resolve(
                    task_ref.protocol_id,
                    required_capabilities=task_ref.required_capabilities,
                )

            prepared = backend.prepare(task_ref, start_ref)
            token = f"att_tok_{secrets.token_hex(20)}"
            lease_id = f"lease_{secrets.token_hex(16)}"
            eff_g_fp = effective_grader_fingerprint or prepared.grader_fingerprint
            eff_ev_mode: EvidenceMode = (
                "fixture_callback"
                if self.group_executor is not None
                else "structured_report"
            )
            rec = RegisteredAttemptRecord(
                attempt_id=attempt_id,
                attempt_token=token,
                trial_key=trial_key,
                trial_uuid=str(trial_uuid),
                trial_name=trial_name,
                task_name=task_name,
                task_checksum=task_checksum,
                effective_task_digest=start_ref.effective_task_digest,
                bundle_root_sha256=task_ref.bundle_root_sha256,
                task_id=task_ref.task_id,
                task_version=task_ref.task_version,
                protocol_id=task_ref.protocol_id,
                backend_version=backend.backend_version,
                answer_fingerprint=prepared.answer_fingerprint,
                grader_fingerprint=prepared.grader_fingerprint,
                effective_grader_fingerprint=eff_g_fp,
                evidence_mode=eff_ev_mode,
                run_generation=run_generation,
                is_regrade=is_regrade,
                source_attempt_id=source_attempt_id,
                lease_owner_id=lease_id,
                status="started",
                active_lease=True,
            )
            ctx = AttemptContext(
                attempt_id=attempt_id,
                trial_key=trial_key,
                task_ref=task_ref,
                start_ref=start_ref,
                answer_fingerprint=prepared.answer_fingerprint,
                grader_fingerprint=prepared.grader_fingerprint,
                effective_grader_fingerprint=eff_g_fp,
                evidence_mode=eff_ev_mode,
                run_generation=run_generation,
            )
            runtime = ActiveAttemptRuntime(
                record=rec,
                backend=backend,
                task_ref=task_ref,
                start_ref=start_ref,
                prepared=prepared,
                attempt_ctx=ctx,
            )
            with self._exclusive_store_lock():
                atomic_write_json(
                    adir / "attempt_inputs.json",
                    {
                        "task_ref": task_ref.model_dump(mode="json"),
                        "start_ref": start_ref.model_dump(mode="json"),
                    },
                )
                atomic_write_json(
                    adir / "attempt_registration.json",
                    rec.model_dump(mode="json", exclude={"attempt_token"}),
                )
                self._attempts_by_token[token] = runtime
                self._attempts_by_id[attempt_id] = runtime
                self._persisted_records_by_id[attempt_id] = rec
                committed = True
            return runtime
        finally:
            if not committed:
                with self._exclusive_store_lock():
                    if claim_p.exists():
                        claim_p.unlink()
                    try:
                        adir.rmdir()
                    except OSError:
                        pass

    def load_attempt_inputs(
        self, attempt_id: str
    ) -> tuple[RegisteredAttemptRecord, TaskRef, StartRef]:
        """Load `(record, task_ref, start_ref)` from memory or persisted disk state for cross-process regrades (`B10`)."""
        if attempt_id in self._attempts_by_id:
            rt = self._attempts_by_id[attempt_id]
            return rt.record, rt.task_ref, rt.start_ref
        rec = self.get_persisted_record(attempt_id)
        inputs_p = self.attempt_dir(attempt_id) / "attempt_inputs.json"
        if rec is None or not inputs_p.is_file():
            raise TrustedConfigError(
                f"Unknown attempt_id or missing persisted inputs: {attempt_id!r}",
                code="unknown_attempt_id",
            )
        doc = json.loads(inputs_p.read_text(encoding="utf-8"))
        return (
            rec,
            TaskRef.model_validate(doc["task_ref"]),
            StartRef.model_validate(doc["start_ref"]),
        )

    def record_blocked_attempt(
        self,
        *,
        attempt_id: str,
        trial_key: str,
        task_name: str,
        protocol_id: str,
        blocked_reason: str,
    ) -> RegisteredAttemptRecord:
        """Record an attempt that could not start (e.g. E2 continuous handoff conflict) for full-denominator accounting."""
        adir = self.attempt_dir(attempt_id)
        claim_p = self._claim_attempt_exclusively(attempt_id, adir)
        committed = False
        try:
            rec = RegisteredAttemptRecord(
                attempt_id=attempt_id,
                attempt_token="",
                trial_key=trial_key,
                trial_uuid="",
                trial_name="",
                task_name=task_name,
                protocol_id=protocol_id,
                answer_fingerprint="",
                grader_fingerprint="",
                status="blocked",
                active_lease=False,
                blocked_reason=blocked_reason,
            )
            with self._exclusive_store_lock():
                atomic_write_json(
                    adir / "attempt_registration.json",
                    rec.model_dump(mode="json", exclude={"attempt_token"}),
                )
                self._persisted_records_by_id[attempt_id] = rec
                committed = True
            return rec
        finally:
            if not committed and claim_p.exists():
                claim_p.unlink()

    def resolve_for_verifier(
        self,
        *,
        attempt_id: str | None = None,
        attempt_token: str | None = None,
        expected_task_name: str | None = None,
        expected_generation: int | None = None,
        expected_trial_uuid: str | None = None,
        expected_trial_name: str | None = None,
    ) -> ActiveAttemptRuntime:
        """Resolve an active, unconsumed attempt runtime bound to `(attempt_id, trial_uuid, task_name, generation)` (`M4`)."""
        rt: ActiveAttemptRuntime | None = None
        if attempt_id is not None and attempt_id:
            rt = self._attempts_by_id.get(attempt_id)
            if (
                rt is not None
                and attempt_token is not None
                and attempt_token
                and rt.record.attempt_token != attempt_token
            ):
                raise TrustedConfigError(
                    "Mismatched attempt_token for attempt_id",
                    code="invalid_attempt_token",
                )
        elif attempt_token is not None and attempt_token:
            rt = self._attempts_by_token.get(attempt_token)

        if rt is None:
            raise TrustedConfigError(
                "Invalid, unknown, or expired attempt handle supplied to SWEHarborVerifier",
                code="invalid_attempt_token",
            )
        if not rt.record.active_lease or rt.verifier_consumed:
            raise TrustedConfigError(
                f"Attempt {rt.record.attempt_id!r} lease is inactive or already consumed",
                code="expired_attempt_lease",
            )
        if (
            expected_trial_uuid is not None
            and expected_trial_uuid
            and rt.record.trial_uuid != expected_trial_uuid
        ):
            raise TrustedConfigError(
                f"Verifier trial_uuid {expected_trial_uuid!r} != registered {rt.record.trial_uuid!r}",
                code="verifier_trial_uuid_mismatch",
            )
        if (
            expected_trial_name is not None
            and expected_trial_name
            and rt.record.trial_name != expected_trial_name
        ):
            raise TrustedConfigError(
                f"Verifier trial_name {expected_trial_name!r} != registered {rt.record.trial_name!r}",
                code="verifier_trial_name_mismatch",
            )
        if expected_task_name is not None and rt.record.task_name != expected_task_name:
            raise TrustedConfigError(
                f"Verifier task_name {expected_task_name!r} != registered {rt.record.task_name!r}",
                code="verifier_task_name_mismatch",
            )
        if (
            expected_generation is not None
            and rt.record.run_generation != expected_generation
        ):
            raise TrustedConfigError(
                f"Verifier run_generation {expected_generation} != registered {rt.record.run_generation}",
                code="verifier_generation_mismatch",
            )
        return rt

    def resolve_by_token(self, attempt_token: str) -> ActiveAttemptRuntime:
        return self.resolve_for_verifier(attempt_token=attempt_token)

    def get_by_id(self, attempt_id: str) -> ActiveAttemptRuntime:
        rt = self._attempts_by_id.get(attempt_id)
        if rt is None:
            raise TrustedConfigError(
                f"Attempt {attempt_id!r} not found in active runtime",
                code="unknown_attempt_id",
            )
        return rt

    def _read_and_verify_lease_doc(self, rt: ActiveAttemptRuntime) -> dict[str, Any]:
        """Verify persisted registration still belongs to `rt.record.lease_owner_id` & `run_generation` (`B10c`, `R9`)."""
        reg_p = self.attempt_dir(rt.record.attempt_id) / "attempt_registration.json"
        if not reg_p.is_file():
            raise TrustedConfigError(
                f"Missing persisted registration for {rt.record.attempt_id!r}",
                code="missing_attempt_registration",
            )
        disk_doc = json.loads(reg_p.read_text(encoding="utf-8"))
        if (
            rt.record.lease_owner_id
            and disk_doc.get("lease_owner_id") != rt.record.lease_owner_id
        ) or int(disk_doc.get("run_generation") or 1) != rt.record.run_generation:
            raise TrustedConfigError(
                f"Lease ownership or generation mismatch on {rt.record.attempt_id!r}",
                code="lease_ownership_mismatch",
            )
        return disk_doc

    def _verify_active_lease_owner(self, rt: ActiveAttemptRuntime) -> None:
        self._read_and_verify_lease_doc(rt)

    def persist_frozen_manifest(
        self,
        attempt_id: str,
        manifest: FrozenSubmissionManifest,
    ) -> Path:
        if not manifest.verify_digest():
            raise SWEHarborError(
                "FrozenSubmissionManifest digest check failed",
                code="corrupt_frozen_manifest",
            )
        with self._exclusive_store_lock():
            rt = self.get_by_id(attempt_id)
            disk_doc = self._read_and_verify_lease_doc(rt)
            expected_start_digests = {
                alias: tree_and_mode_digest(tree, rt.start_ref.repo_modes.get(alias))
                for alias, tree in sorted(rt.start_ref.repo_trees.items())
            }
            expected_aliases = set(rt.start_ref.writable_repo_roots)
            actual_aliases = {r.repo_alias for r in manifest.repos}
            if (
                manifest.attempt_id != attempt_id
                or manifest.trial_key != rt.record.trial_key
                or manifest.protocol_id != rt.record.protocol_id
                or manifest.collection_generation != rt.record.run_generation
                or manifest.start_digests != expected_start_digests
                or actual_aliases != expected_aliases
            ):
                raise FreezeIntegrityError(
                    f"FrozenSubmissionManifest identity/start/repo mismatch for attempt {attempt_id!r}",
                    code="cross_attempt_manifest_mismatch",
                )
            adir = self.attempt_dir(attempt_id)
            m_path = adir / "swe_harbor_frozen_manifest.json"
            rec_path = adir / "freeze_receipt.json"
            if rec_path.is_file():
                prev_rec = json.loads(rec_path.read_text(encoding="utf-8"))
                if (
                    prev_rec.get("status") == "ok"
                    and prev_rec.get("manifest_sha256") == manifest.manifest_sha256
                    and m_path.is_file()
                ):
                    return m_path
                raise TrustedConfigError(
                    f"Freeze receipt already sealed for attempt {attempt_id!r}",
                    code="freeze_already_sealed",
                )
            disk_status = str(disk_doc.get("status") or "")
            if (
                not rt.record.active_lease
                or not bool(disk_doc.get("active_lease"))
                or rt.verifier_consumed
                or disk_status.startswith(
                    ("verified:", "blocked", "verifier_unstarted")
                )
            ):
                raise TrustedConfigError(
                    f"Cannot write frozen manifest after attempt lease finalized on {attempt_id!r}",
                    code="attempt_lease_finalized",
                )
            rt.frozen_manifest = manifest
            rt.freeze_status = "ok"
            atomic_write_json(m_path, manifest.model_dump(mode="json"))
            atomic_write_json(
                rec_path,
                {
                    "attempt_id": attempt_id,
                    "trial_key": rt.record.trial_key,
                    "status": "ok",
                    "manifest_sha256": manifest.manifest_sha256,
                    "collection_generation": manifest.collection_generation,
                },
            )
            return m_path

    def persist_freeze_failure(
        self,
        attempt_id: str,
        *,
        code: str,
        detail: str,
        is_agent_violation: bool,
    ) -> None:
        with self._exclusive_store_lock():
            rt = self.get_by_id(attempt_id)
            disk_doc = self._read_and_verify_lease_doc(rt)
            adir = self.attempt_dir(attempt_id)
            rec_path = adir / "freeze_receipt.json"
            target_status = "agent_violation" if is_agent_violation else "failed"
            disk_status = str(disk_doc.get("status") or "")
            if rec_path.is_file():
                prev_rec = json.loads(rec_path.read_text(encoding="utf-8"))
                if (
                    prev_rec.get("status") == target_status
                    and prev_rec.get("error_code") == code
                ):
                    return
            if (
                not rt.record.active_lease
                or not bool(disk_doc.get("active_lease"))
                or rt.verifier_consumed
                or disk_status.startswith(
                    ("verified:", "blocked", "verifier_unstarted")
                )
            ):
                raise TrustedConfigError(
                    f"Cannot write freeze failure after attempt lease finalized on {attempt_id!r}",
                    code="attempt_lease_finalized",
                )
            # Fail-closed downgrade during active AGENT_END hooks: revoke any preliminary manifest (`rt.frozen_manifest = None`)!
            rt.frozen_manifest = None
            if is_agent_violation:
                rt.freeze_status = "agent_violation"
                rt.agent_violation_reason = f"{code}:{detail}"
            else:
                rt.freeze_status = "failed"
                rt.freeze_error_code = code
                rt.freeze_error_detail = detail
            atomic_write_json(
                rec_path,
                {
                    "attempt_id": attempt_id,
                    "status": rt.freeze_status,
                    "error_code": code,
                    "detail": detail[:500],
                },
            )

    def load_versioned_verdict(
        self,
        attempt_id: str,
        *,
        reg: RegisteredAttemptRecord | None = None,
    ) -> tuple[SWEVerdict | None, Path | None]:
        """Load the authoritative versioned `SWEVerdict` for `attempt_id` across initial runs & regrades (`B10a`)."""
        adir = self.attempt_dir(attempt_id)
        rec = reg or self.get_persisted_record(attempt_id)
        candidates: list[Path] = []
        if rec is not None and rec.verdict_relpath:
            candidates.append(adir / rec.verdict_relpath)
        if rec is not None and rec.grader_fingerprint:
            v_slot = f"gen{rec.run_generation}_{rec.grader_fingerprint[:12]}"
            candidates.append(adir / "verdicts" / v_slot / "verdict.json")
        candidates.append(adir / "verdict.json")
        for vp in candidates:
            if vp.is_file() and not vp.is_symlink():
                return SWEVerdict.model_validate_json(vp.read_bytes()), vp
        return None, None

    def finalize_attempt_lease(
        self,
        attempt_id: str,
        *,
        task_checksum: str | None = None,
        unverified_status: str = "verifier_unstarted",
    ) -> None:
        """Release active lease and revoke single-use token on trial completion, cancellation, or disabled verifier (`B10`, `M4`)."""
        with self._exclusive_store_lock():
            rt = self._attempts_by_id.get(attempt_id)
            if rt is None:
                return
            self._verify_active_lease_owner(rt)
            self._attempts_by_token.pop(rt.record.attempt_token, None)
            updates: dict[str, Any] = {"active_lease": False}
            if (
                task_checksum is not None
                and task_checksum != ""
                and not rt.record.task_checksum
            ):
                updates["task_checksum"] = task_checksum
            if (
                not rt.record.status.startswith("verified:")
                and rt.record.status != "blocked"
            ):
                updates["status"] = unverified_status
            updated = rt.record.model_copy(update=updates)
            rt.record = updated
            rt.verifier_consumed = True
            self._persisted_records_by_id[attempt_id] = updated
            adir = self.attempt_dir(attempt_id)
            atomic_write_json(
                adir / "attempt_registration.json",
                updated.model_dump(mode="json", exclude={"attempt_token"}),
            )

    def persist_verdict_bundle(
        self,
        attempt_id: str,
        *,
        plan: ExecutionPlan | None,
        observations: tuple[GroupObservation, ...],
        verdict: SWEVerdict,
    ) -> Path:
        """Atomically persist `execution_plan.json`, `observations.json`, and versioned `verdict.json` (`B10a`, `B10c`, `R9`)."""
        with self._exclusive_store_lock():
            rt = self.get_by_id(attempt_id)
            disk_doc = self._read_and_verify_lease_doc(rt)
            adir = self.attempt_dir(attempt_id)
            verdict_updates: dict[str, Any] = {}
            if verdict.run_generation != rt.record.run_generation:
                verdict_updates["run_generation"] = rt.record.run_generation
            if (
                rt.record.effective_grader_fingerprint
                and verdict.effective_grader_fingerprint
                != rt.record.effective_grader_fingerprint
            ):
                verdict_updates["effective_grader_fingerprint"] = (
                    rt.record.effective_grader_fingerprint
                )
            if verdict_updates:
                verdict = verdict.model_copy(update=verdict_updates)
            eff_slot_fp = (
                verdict.effective_grader_fingerprint or verdict.grader_fingerprint
            )
            v_slot = f"gen{rt.record.run_generation}_{eff_slot_fp[:12]}"
            v_rel = f"verdicts/{v_slot}/verdict.json"
            vdir = adir / "verdicts" / v_slot
            plan_dump: dict[str, Any] | None = None
            plan_sha_committed = ""
            if plan is not None:
                plan_dump = plan.model_dump(mode="json")
                plan_sha_committed = canonical_sha256(plan_dump)
            obs_payload = [o.model_dump(mode="json") for o in observations]
            obs_sha_committed = canonical_sha256(obs_payload)
            verdict_payload = verdict.model_dump(mode="json")
            verdict_sha_committed = canonical_sha256(verdict_payload)

            disk_status = str(disk_doc.get("status") or "")
            if (
                not rt.record.active_lease
                or not bool(disk_doc.get("active_lease"))
                or rt.verifier_consumed
                or disk_status.startswith(
                    ("verified:", "blocked", "verifier_unstarted")
                )
            ):
                # R9: Once finalized, ONLY allow exact idempotent replay of the identical committed digests!
                if (
                    disk_status.startswith("verified:")
                    and disk_doc.get("verdict_sha256") == verdict_sha_committed
                    and disk_doc.get("plan_sha256") == plan_sha_committed
                    and disk_doc.get("observations_sha256") == obs_sha_committed
                    and (vdir / "verdict.json").is_file()
                ):
                    return vdir / "verdict.json"
                raise TrustedConfigError(
                    f"Attempt {attempt_id!r} generation {rt.record.run_generation} lease is already finalized; new verdicts require an independent regrade generation",
                    code="attempt_lease_finalized",
                )

            if plan_dump is not None:
                atomic_write_json(vdir / "execution_plan.json", plan_dump)
                if not rt.record.is_regrade:
                    atomic_write_json(adir / "execution_plan.json", plan_dump)
            atomic_write_json(vdir / "observations.json", obs_payload)
            if not rt.record.is_regrade:
                atomic_write_json(adir / "observations.json", obs_payload)
            atomic_write_json(vdir / "verdict.json", verdict_payload)
            if not rt.record.is_regrade:
                atomic_write_json(adir / "verdict.json", verdict_payload)

            self._attempts_by_token.pop(rt.record.attempt_token, None)
            rt.verifier_consumed = True
            updated_rec = rt.record.model_copy(
                update={
                    "status": f"verified:{verdict.outcome}",
                    "active_lease": False,
                    "verdict_relpath": v_rel,
                    "verdict_sha256": verdict_sha_committed,
                    "plan_sha256": plan_sha_committed,
                    "observations_sha256": obs_sha_committed,
                }
            )
            rt.record = updated_rec
            self._persisted_records_by_id[attempt_id] = updated_rec
            atomic_write_json(
                adir / "attempt_registration.json",
                updated_rec.model_dump(mode="json", exclude={"attempt_token"}),
            )
            atomic_write_json(
                vdir / "evidence_index.json",
                {
                    "attempt_id": attempt_id,
                    "trial_uuid": rt.record.trial_uuid,
                    "run_generation": rt.record.run_generation,
                    "source_attempt_id": rt.record.source_attempt_id,
                    "is_regrade": rt.record.is_regrade,
                    "verdict_sha256": verdict_sha_committed,
                    "plan_sha256": verdict.plan_sha256,
                    "observations_sha256": obs_sha_committed,
                    "submission_sha256": verdict.submission_sha256,
                    "answer_fingerprint": verdict.answer_fingerprint,
                    "grader_fingerprint": verdict.grader_fingerprint,
                    "effective_grader_fingerprint": verdict.effective_grader_fingerprint,
                },
            )
            return vdir / "verdict.json"

    def replay_attempt_decision(
        self,
        attempt_id: str,
        *,
        run_generation: int | None = None,
        observations: Sequence[GroupObservation] | None = None,
    ) -> SWEVerdict:
        """M2: Trusted independent replay entrypoint verifying committed `observations_sha256`, `plan_sha256`, and per-step raw reports."""
        from harbor.swe_harbor.verifier import verify_observations_against_raw_reports

        rec, tref, sref = self.load_attempt_inputs(attempt_id)
        backend = self.registry.resolve(tref.protocol_id)
        adir = self.attempt_dir(attempt_id)
        reg_path = adir / "attempt_registration.json"

        def _indet(
            reason: str,
            *,
            gen: int = rec.run_generation,
            plan_sha: str = "",
            sub_sha: str = "",
            eff_fp: str = rec.effective_grader_fingerprint,
        ) -> SWEVerdict:
            return SWEVerdict(
                attempt_id=attempt_id,
                trial_key=rec.trial_key,
                protocol_id=tref.protocol_id,
                run_generation=gen,
                outcome="indeterminate",
                reason=reason,
                plan_sha256=plan_sha,
                submission_sha256=sub_sha,
                answer_fingerprint=rec.answer_fingerprint,
                grader_fingerprint=rec.grader_fingerprint,
                effective_grader_fingerprint=eff_fp,
            )

        if not reg_path.is_file() or reg_path.is_symlink():
            return _indet("replay_missing_attempt_registration")
        try:
            reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return _indet("replay_corrupt_attempt_registration")

        reg_gen = int(reg_doc.get("run_generation") or rec.run_generation)
        target_gen = reg_gen if run_generation is None else int(run_generation)
        committed_plan_sha = ""
        committed_obs_sha = ""
        target_eff_fp = ""
        ev_dir = adir
        if target_gen == reg_gen:
            reg_eff_raw = reg_doc.get("effective_grader_fingerprint")
            reg_gfp_raw = reg_doc.get("grader_fingerprint")
            reg_afp_raw = reg_doc.get("answer_fingerprint")
            reg_vsha_raw = reg_doc.get("verdict_sha256")
            v_rel = str(reg_doc.get("verdict_relpath") or "")
            if (
                not isinstance(reg_eff_raw, str)
                or not reg_eff_raw.strip()
                or not isinstance(reg_gfp_raw, str)
                or reg_gfp_raw != rec.grader_fingerprint
                or not isinstance(reg_afp_raw, str)
                or reg_afp_raw != rec.answer_fingerprint
                or not isinstance(reg_vsha_raw, str)
                or not reg_vsha_raw.strip()
                or not v_rel
            ):
                return _indet(
                    "replay_missing_or_mismatched_registration_fingerprints",
                    gen=target_gen,
                    eff_fp=reg_eff_raw if isinstance(reg_eff_raw, str) else "",
                )
            target_eff_fp = reg_eff_raw
            committed_plan_sha = str(reg_doc.get("plan_sha256") or "")
            committed_obs_sha = str(reg_doc.get("observations_sha256") or "")
            cand_vdir = (adir / v_rel).parent
            ev_idx_p = cand_vdir / "evidence_index.json"
            v_json_p = adir / v_rel
            if (
                not cand_vdir.is_dir()
                or cand_vdir.is_symlink()
                or not ev_idx_p.is_file()
                or ev_idx_p.is_symlink()
                or not v_json_p.is_file()
                or v_json_p.is_symlink()
                or cand_vdir.name != f"gen{target_gen}_{target_eff_fp[:12]}"
            ):
                return _indet(
                    "replay_missing_or_mismatched_versioned_verdict_slot",
                    gen=target_gen,
                    eff_fp=target_eff_fp,
                )
            ev_dir = cand_vdir
            try:
                ev_idx = json.loads(ev_idx_p.read_text(encoding="utf-8"))
                committed_v = SWEVerdict.model_validate_json(v_json_p.read_bytes())
            except Exception:  # noqa: BLE001
                return _indet(
                    "replay_corrupt_versioned_evidence_or_verdict",
                    gen=target_gen,
                    eff_fp=target_eff_fp,
                )
            actual_v_sha = canonical_sha256(committed_v.model_dump(mode="json"))
            if (
                actual_v_sha != reg_vsha_raw
                or ev_idx.get("verdict_sha256") != reg_vsha_raw
                or ev_idx.get("attempt_id") != attempt_id
                or ev_idx.get("run_generation") != target_gen
                or ev_idx.get("observations_sha256") != committed_obs_sha
                or ev_idx.get("answer_fingerprint") != rec.answer_fingerprint
                or ev_idx.get("grader_fingerprint") != rec.grader_fingerprint
                or ev_idx.get("effective_grader_fingerprint") != target_eff_fp
                or committed_v.attempt_id != attempt_id
                or committed_v.run_generation != target_gen
                or committed_v.answer_fingerprint != rec.answer_fingerprint
                or committed_v.grader_fingerprint != rec.grader_fingerprint
                or committed_v.effective_grader_fingerprint != target_eff_fp
                or ev_idx.get("plan_sha256") != committed_v.plan_sha256
            ):
                return _indet(
                    "replay_conflicting_committed_fingerprints",
                    gen=target_gen,
                    eff_fp="",
                )
        else:
            verdicts_root = adir / "verdicts"
            matches = (
                sorted(verdicts_root.glob(f"gen{target_gen}_*/evidence_index.json"))
                if verdicts_root.is_dir()
                else []
            )
            if len(matches) != 1 or matches[0].is_symlink():
                return _indet(
                    f"replay_missing_or_ambiguous_generation:{target_gen}",
                    gen=target_gen,
                )
            ev_dir = matches[0].parent
            v_json_p = ev_dir / "verdict.json"
            if not v_json_p.is_file() or v_json_p.is_symlink():
                return _indet("replay_missing_historical_verdict", gen=target_gen)
            try:
                ev_idx = json.loads(matches[0].read_text(encoding="utf-8"))
                committed_v = SWEVerdict.model_validate_json(v_json_p.read_bytes())
            except Exception:  # noqa: BLE001
                return _indet("replay_corrupt_evidence_index", gen=target_gen)
            idx_eff = ev_idx.get("effective_grader_fingerprint")
            if not isinstance(idx_eff, str) or not idx_eff.strip():
                return _indet(
                    "replay_missing_effective_grader_fingerprint",
                    gen=target_gen,
                )
            target_eff_fp = idx_eff
            actual_v_sha = canonical_sha256(committed_v.model_dump(mode="json"))
            if (
                ev_dir.name != f"gen{target_gen}_{target_eff_fp[:12]}"
                or ev_idx.get("verdict_sha256") != actual_v_sha
                or ev_idx.get("attempt_id") != attempt_id
                or ev_idx.get("run_generation") != target_gen
                or ev_idx.get("answer_fingerprint") != rec.answer_fingerprint
                or ev_idx.get("grader_fingerprint") != committed_v.grader_fingerprint
                or committed_v.attempt_id != attempt_id
                or committed_v.run_generation != target_gen
                or committed_v.answer_fingerprint != rec.answer_fingerprint
                or committed_v.effective_grader_fingerprint != target_eff_fp
                or ev_idx.get("plan_sha256") != committed_v.plan_sha256
            ):
                return _indet(
                    "replay_conflicting_historical_fingerprints",
                    gen=target_gen,
                    eff_fp="",
                )
            committed_plan_sha = str(ev_idx.get("plan_sha256") or "")
            committed_obs_sha = str(ev_idx.get("observations_sha256") or "")

        if not committed_obs_sha:
            return _indet(
                "replay_uncommitted_observations_sha256",
                gen=target_gen,
                eff_fp=target_eff_fp,
            )

        plan_path = (
            ev_dir / "execution_plan.json"
            if (ev_dir / "execution_plan.json").is_file()
            else adir / "execution_plan.json"
        )
        obs_path = (
            ev_dir / "observations.json"
            if (ev_dir / "observations.json").is_file()
            else adir / "observations.json"
        )
        if not plan_path.is_file() or plan_path.is_symlink():
            if not committed_plan_sha and observations == ():
                return _indet("replay_no_execution_plan_committed", gen=target_gen)
            return _indet("replay_missing_execution_plan", gen=target_gen)
        try:
            plan = ExecutionPlan.model_validate_json(plan_path.read_bytes())
        except Exception:  # noqa: BLE001
            return _indet("replay_corrupt_execution_plan", gen=target_gen)

        actual_plan_sha = canonical_sha256(plan.model_dump(mode="json"))
        if (
            not committed_plan_sha
            or not plan.verify_plan_digest()
            or committed_plan_sha not in {actual_plan_sha, plan.plan_sha256}
        ):
            return _indet(
                "replay_committed_plan_sha256_mismatch",
                gen=target_gen,
                plan_sha=plan.plan_sha256,
                sub_sha=plan.submission_sha256,
            )

        if observations is None:
            if not obs_path.is_file() or obs_path.is_symlink():
                return _indet(
                    "replay_missing_observations_file",
                    gen=target_gen,
                    plan_sha=plan.plan_sha256,
                    sub_sha=plan.submission_sha256,
                )
            try:
                raw_obs_list = json.loads(obs_path.read_text(encoding="utf-8"))
                obs_tuple = tuple(
                    GroupObservation.model_validate(item) for item in raw_obs_list
                )
            except Exception:  # noqa: BLE001
                return _indet(
                    "replay_corrupt_observations_file",
                    gen=target_gen,
                    plan_sha=plan.plan_sha256,
                    sub_sha=plan.submission_sha256,
                )
        else:
            obs_tuple = tuple(observations)

        actual_obs_sha = canonical_sha256(
            [o.model_dump(mode="json") for o in obs_tuple]
        )
        if actual_obs_sha != committed_obs_sha:
            return _indet(
                "replay_committed_observations_sha256_mismatch",
                gen=target_gen,
                plan_sha=plan.plan_sha256,
                sub_sha=plan.submission_sha256,
            )

        ctx = AttemptContext(
            attempt_id=attempt_id,
            trial_key=rec.trial_key,
            task_ref=tref,
            start_ref=sref,
            run_generation=target_gen,
            answer_fingerprint=rec.answer_fingerprint,
            grader_fingerprint=rec.grader_fingerprint,
            effective_grader_fingerprint=target_eff_fp,
            evidence_mode=rec.evidence_mode,
        )
        raw_err = verify_observations_against_raw_reports(adir, ctx, plan, obs_tuple)
        if raw_err is not None:
            return _indet(
                f"replay_raw_report_contradiction:{raw_err}",
                gen=target_gen,
                plan_sha=plan.plan_sha256,
                sub_sha=plan.submission_sha256,
                eff_fp=target_eff_fp,
            )
        decided = backend.decide(ctx, plan, obs_tuple)
        assert isinstance(decided, SWEVerdict)
        return decided
