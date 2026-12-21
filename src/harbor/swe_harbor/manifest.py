"""Stop-writers-then-freeze (`TrialEvent.AGENT_END`), `wire_version=1` transport projection,
and Two-Hop submission reconciliation (`evalcraft-design.md` §6.1–§6.3 & Codex §2, B5–B6).

Why Two-Hop + Wire Projection?
1. Upstream `SingleStepTrial._run()` collects artifacts BEFORE stopping the agent environment,
   runs `[[verifier.collect]]` inside the agent service where non-zero exits only log warnings,
   and allows agents to pre-plant fake manifests or leave background writers running.
2. Upstream `RegradeTrial` uses `shutil.copytree(..., symlinks=False)` which dereferences native
   symlinks, while `ArtifactHandler` tar `data_filter` rejects symlinks resolving outside the tar root.
3. Solution:
   - Require `FreezeCapableEnvironment` (refusing unsealed providers rather than running privileged
     fallback scripts inside an agent container!).
   - At `TrialEvent.AGENT_END`, stop all writers, revoke write permissions, capture an `lstat`-based
     `FrozenSubmissionManifest` in the host control plane (preserving `W`-tracked files inside excluded
     directories and validating `.git/index` in an isolated clean Git context), and stage a read-only
     `wire_version=1` export tree `/tmp/.swe_harbor_export/<repo_alias>` where symlinks (`120000`) are
     serialized as regular files containing their raw UTF-8 target bytes.
   - Hop 1 (`TrialEvent.VERIFICATION_START`): verify `artifacts/manifest.json` 5-tuples AND physical
     host directories against the control-plane frozen manifest and lock host artifact files read-only.
   - Hop 2 (`SWEHarborVerifier.verify()`): inside the separate verifier environment, require the physical
     uploaded directories to exist, verify every entry's SHA-256 against the frozen manifest, and restore
     `100644/100755/120000` modes.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, runtime_checkable

from harbor.environments.base import BaseEnvironment
from harbor.models.trial.artifact_manifest import ArtifactManifest
from harbor.swe_harbor.contracts import (
    FrozenEntry,
    FrozenSubmissionManifest,
    RepoFreezeSummary,
    StartRef,
    SubmissionRef,
    canonical_json_bytes,
    canonical_sha256,
    sha256_bytes,
    tree_and_mode_digest,
    validate_safe_relpath,
    validate_tree_structure_and_symlinks,
)
from harbor.swe_harbor.errors import ArtifactTransferError, FreezeIntegrityError
from harbor.swe_harbor.registry import ActiveAttemptRuntime, TrustedControlStore

EXPORT_CONTAINER_BASE = "/tmp/.swe_harbor_export"
DECISION_RELPATH_IN_ARTIFACTS = "swe_ark_submission.json"
PATCHES_RELPATH_IN_ARTIFACTS = "swe_harbor_patches.json"
MIRROR_MANIFEST_RELPATH_IN_ARTIFACTS = "swe_harbor_frozen_manifest.json"
_MAX_WIRE_ENTRIES = 50_000
_MAX_WIRE_TOTAL_BYTES = 512 * 1024 * 1024
_MAX_GIT_INDEX_BYTES = 64 * 1024 * 1024


def _raise_freeze_walk_error(err: OSError) -> None:
    raise FreezeIntegrityError(
        f"Unreadable or inaccessible workspace directory during freeze: {err}",
        code="unreadable_workspace_path",
    ) from err


def _raise_wire_walk_error(err: OSError) -> None:
    raise ArtifactTransferError(
        f"Unreadable or inaccessible wire artifact directory: {err}",
        code="unreadable_wire_directory",
    ) from err


def artifact_destination_for_alias(repo_alias: str) -> str:
    return "submission" if repo_alias == "primary" else f"submission_{repo_alias}"


def export_source_for_alias(
    repo_alias: str, *, base_dir: str = EXPORT_CONTAINER_BASE
) -> str:
    return f"{base_dir.rstrip('/')}/{repo_alias}"


@dataclass(frozen=True)
class RawRepoSnapshot:
    files: dict[str, bytes]
    modes: dict[str, str]
    has_unmerged_git_index: bool = False
    unmerged_git_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class FreezeExecutionReceipt:
    verified_agent_self_test: bool = False
    self_test_receipts: tuple[dict[str, Any], ...] = ()
    agent_exec_commands_digest: str = ""
    raw_patches_bytes: bytes | None = None


@runtime_checkable
class FreezeCapableEnvironment(Protocol):
    """Capability implemented by trusted environments that can stop all writers and snapshot atomically."""

    async def stop_writers_and_snapshot(
        self,
        *,
        writable_repo_roots: dict[str, str],
        excluded_untracked_dirs: dict[str, tuple[str, ...]],
        start_trees: dict[str, dict[str, bytes]],
        export_base_dir: str = EXPORT_CONTAINER_BASE,
    ) -> tuple[dict[str, RawRepoSnapshot], bytes | None, FreezeExecutionReceipt]: ...


def _inspect_git_index_isolated(ws_root: Path) -> tuple[bool, tuple[str, ...]]:
    """Inspect `.git/index` inside a clean empty `GIT_DIR` so agent `.git/config` or hooks never execute (`B6`)."""
    git_dir = ws_root / ".git"
    if not git_dir.exists() and not git_dir.is_symlink():
        return False, ()
    if git_dir.is_symlink() or not git_dir.is_dir():
        raise FreezeIntegrityError(
            f"Non-directory or symlink .git at {git_dir}",
            code="corrupt_git_index",
        )
    idx_path = git_dir / "index"
    if not idx_path.exists() and not idx_path.is_symlink():
        return False, ()
    st = idx_path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_GIT_INDEX_BYTES:
        raise FreezeIntegrityError(
            f"Invalid or oversized .git/index at {idx_path}",
            code="corrupt_git_index",
        )

    clean_env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LC_ALL": "C",
        "HOME": "/dev/null",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    with tempfile.TemporaryDirectory(prefix="swe_hb_gitidx_") as tmp:
        t_root = Path(tmp)
        subprocess.run(
            ["git", "init", "--bare", "--quiet", str(t_root / "bare.git")],
            env=clean_env,
            capture_output=True,
            check=True,
        )
        tmp_idx = t_root / "index.copy"
        shutil.copyfile(idx_path, tmp_idx)
        idx_env = {
            **clean_env,
            "GIT_DIR": str(t_root / "bare.git"),
            "GIT_INDEX_FILE": str(tmp_idx),
        }
        proc = subprocess.run(
            [
                "git",
                "--no-replace-objects",
                "-c",
                "core.fsmonitor=false",
                "ls-files",
                "--stage",
                "-z",
            ],
            cwd=t_root,
            env=idx_env,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise FreezeIntegrityError(
                f"Corrupt or unreadable .git/index: {proc.stderr.decode('utf-8', 'replace').strip()}",
                code="corrupt_git_index",
            )
        unmerged: set[str] = set()
        for rec in proc.stdout.split(b"\0"):
            if not rec:
                continue
            parts = rec.split(b"\t", 1)
            if len(parts) != 2:
                raise FreezeIntegrityError(
                    "Malformed git ls-files --stage output", code="corrupt_git_index"
                )
            hdr_fields = parts[0].decode("ascii", errors="replace").split()
            if len(hdr_fields) < 3:
                raise FreezeIntegrityError(
                    "Malformed git index stage header", code="corrupt_git_index"
                )
            if hdr_fields[2] != "0":
                unmerged.add(parts[1].decode("utf-8", errors="replace"))
        return bool(unmerged), tuple(sorted(unmerged))


def capture_host_directory_snapshot(
    ws_root: Path,
    *,
    excluded_dirs: tuple[str, ...] = (),
    start_tree: dict[str, bytes] | None = None,
    max_entries: int = _MAX_WIRE_ENTRIES,
    max_total_bytes: int = _MAX_WIRE_TOTAL_BYTES,
) -> RawRepoSnapshot:
    """Capture an `lstat`-based snapshot of a host directory without following symlinks (`B6`)."""
    if not ws_root.exists():
        raise FreezeIntegrityError(
            f"Workspace root missing: {ws_root}", code="missing_workspace_root"
        )
    if ws_root.is_symlink() or not ws_root.is_dir():
        raise FreezeIntegrityError(
            f"Workspace root is symlink or non-directory: {ws_root}",
            code="unsafe_workspace_root",
        )

    start_keys = set((start_tree or {}).keys())
    tracked_ancestor_dirs: set[str] = set()
    for sk in start_keys:
        s_parts = PurePosixPath(sk).parts
        for idx in range(1, len(s_parts)):
            tracked_ancestor_dirs.add(PurePosixPath(*s_parts[:idx]).as_posix())

    norm_excl: set[str] = set()
    for raw_ex in excluded_dirs:
        ex = validate_safe_relpath(raw_ex.strip("/"), forbid_git=True)
        norm_excl.add(ex)

    def _is_under_excluded_dir(rel_path: str) -> bool:
        return any(rel_path == ex or rel_path.startswith(f"{ex}/") for ex in norm_excl)

    has_unmerged, unmerged_paths = _inspect_git_index_isolated(ws_root)

    files: dict[str, bytes] = {}
    modes: dict[str, str] = {}
    total_b = 0

    for folder, dirs, fnames in os.walk(
        ws_root, topdown=True, followlinks=False, onerror=_raise_freeze_walk_error
    ):
        parent = Path(folder)
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            if d.casefold() in {".git", ".swe_harbor_export"}:
                continue
            dp = parent / d
            rel_d = validate_safe_relpath(
                dp.relative_to(ws_root).as_posix(), forbid_git=True
            )
            try:
                st_d = dp.lstat()
            except OSError as exc:
                raise FreezeIntegrityError(
                    f"Cannot lstat directory {rel_d!r}: {exc}",
                    code="unreadable_workspace_path",
                ) from exc
            if stat.S_ISLNK(st_d.st_mode):
                if _is_under_excluded_dir(rel_d) and rel_d not in start_keys:
                    continue
                try:
                    target_b = os.readlink(dp).encode("utf-8", errors="surrogateescape")
                except OSError as exc:
                    raise FreezeIntegrityError(
                        f"Cannot readlink {rel_d!r}: {exc}",
                        code="unreadable_workspace_path",
                    ) from exc
                total_b += len(target_b)
                if len(files) + 1 > max_entries:
                    raise FreezeIntegrityError(
                        "Entry count limit exceeded during snapshot",
                        code="entry_limit_exceeded",
                    )
                if total_b > max_total_bytes:
                    raise FreezeIntegrityError(
                        "Byte limit exceeded during snapshot",
                        code="byte_limit_exceeded",
                    )
                files[rel_d] = target_b
                modes[rel_d] = "120000"
                continue
            # B6: Only prune an excluded directory when NO `W`-tracked path lives inside it!
            if _is_under_excluded_dir(rel_d) and rel_d not in tracked_ancestor_dirs:
                continue
            try:
                os.listdir(dp)
            except OSError as exc:
                raise FreezeIntegrityError(
                    f"Unreadable directory {rel_d!r} during freeze: {exc}",
                    code="unreadable_workspace_path",
                ) from exc
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fn in sorted(fnames):
            if fn.casefold() in {".git", ".swe_harbor_export"}:
                continue
            fp = parent / fn
            rel_f = validate_safe_relpath(
                fp.relative_to(ws_root).as_posix(), forbid_git=True
            )
            # B6: File-granular exclusion — NEVER drop a file that existed in `W` (`start_keys`)!
            if _is_under_excluded_dir(rel_f) and rel_f not in start_keys:
                continue
            try:
                st = fp.lstat()
            except OSError as exc:
                raise FreezeIntegrityError(
                    f"Cannot lstat {rel_f!r}: {exc}",
                    code="unreadable_workspace_path",
                ) from exc
            if len(files) + 1 > max_entries:
                raise FreezeIntegrityError(
                    "Entry count limit exceeded during snapshot",
                    code="entry_limit_exceeded",
                )
            if stat.S_ISLNK(st.st_mode):
                try:
                    raw_b = os.readlink(fp).encode("utf-8", errors="surrogateescape")
                except OSError as exc:
                    raise FreezeIntegrityError(
                        f"Cannot readlink {rel_f!r}: {exc}",
                        code="unreadable_workspace_path",
                    ) from exc
                total_b += len(raw_b)
                if total_b > max_total_bytes:
                    raise FreezeIntegrityError(
                        "Byte limit exceeded during snapshot",
                        code="byte_limit_exceeded",
                    )
                files[rel_f] = raw_b
                modes[rel_f] = "120000"
            elif stat.S_ISREG(st.st_mode):
                if st.st_nlink > 1:
                    raise FreezeIntegrityError(
                        f"Hardlinked file rejected in agent workspace: {rel_f!r}",
                        code="unsafe_agent_hardlink",
                    )
                total_b += st.st_size
                if total_b > max_total_bytes:
                    raise FreezeIntegrityError(
                        "Byte limit exceeded during snapshot",
                        code="byte_limit_exceeded",
                    )
                try:
                    files[rel_f] = fp.read_bytes()
                except OSError as exc:
                    raise FreezeIntegrityError(
                        f"Unreadable regular file {rel_f!r} during freeze: {exc}",
                        code="unreadable_workspace_path",
                    ) from exc
                modes[rel_f] = "100755" if (st.st_mode & 0o111) else "100644"
            else:
                raise FreezeIntegrityError(
                    f"Special file (FIFO/socket/device) rejected in agent workspace: {rel_f!r}",
                    code="unsafe_agent_special_file",
                )

    validate_tree_structure_and_symlinks(
        files, modes, max_entries=max_entries, max_total_bytes=max_total_bytes
    )
    return RawRepoSnapshot(
        files=files,
        modes=modes,
        has_unmerged_git_index=has_unmerged,
        unmerged_git_paths=unmerged_paths,
    )


def materialize_wire_projection(
    export_dir: Path,
    files: dict[str, bytes],
    modes: dict[str, str],
) -> None:
    """Write `wire_version=1` read-only export projection directory without ever `chmod`ing pre-existing regular files (`R6`)."""
    validate_tree_structure_and_symlinks(files, modes)
    if export_dir.is_symlink() or export_dir.is_file():
        if export_dir.parent.is_dir() and not export_dir.parent.is_symlink():
            os.chmod(export_dir.parent, 0o700)
        export_dir.unlink()
    elif export_dir.exists():
        # R6: Unlock ONLY non-symlink directories — NEVER chmod regular files so pre-existing external hardlinks keep exact permissions!
        for folder, _, _ in os.walk(export_dir, topdown=False, followlinks=False):
            dp = Path(folder)
            if not dp.is_symlink():
                os.chmod(dp, 0o700)
        shutil.rmtree(export_dir)

    export_dir.mkdir(parents=True, exist_ok=True)
    for rel, raw in sorted(files.items()):
        fp = export_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(fp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                os.fchmod(fh.fileno(), 0o444)
        except Exception:
            if fp.exists():
                fp.unlink()
            raise

    for folder, _, _ in os.walk(export_dir, topdown=False, followlinks=False):
        dp = Path(folder)
        if not dp.is_symlink():
            os.chmod(dp, 0o555)


def build_frozen_manifest(
    *,
    attempt_id: str,
    trial_key: str,
    protocol_id: str,
    collection_generation: int,
    start_ref: StartRef,
    snapshots: dict[str, RawRepoSnapshot],
    raw_decision_bytes: bytes | None,
    exec_receipt: FreezeExecutionReceipt | None = None,
) -> FrozenSubmissionManifest:
    if set(snapshots) != set(start_ref.writable_repo_roots):
        raise FreezeIntegrityError(
            f"Snapshot repo aliases {sorted(snapshots)} != declared writable repos {sorted(start_ref.writable_repo_roots)}",
            code="missing_repo_snapshot",
        )
    start_digests = {
        alias: tree_and_mode_digest(tree, start_ref.repo_modes.get(alias))
        for alias, tree in sorted(start_ref.repo_trees.items())
    }
    repos_out: list[RepoFreezeSummary] = []
    entries_out: list[FrozenEntry] = []

    for alias, croot in sorted(start_ref.writable_repo_roots.items()):
        snap = snapshots[alias]
        total_b = 0
        for rel in sorted(snap.files):
            raw = snap.files[rel]
            raw_mode = snap.modes.get(rel, "100644")
            if raw_mode not in {"100644", "100755", "120000"}:
                raise FreezeIntegrityError(
                    f"Unsupported mode {raw_mode!r} on {rel!r}",
                    code="invalid_file_mode",
                )
            mode: Literal["100644", "100755", "120000"] = (
                "120000"
                if raw_mode == "120000"
                else ("100755" if raw_mode == "100755" else "100644")
            )
            kind: Literal["file", "symlink"] = "symlink" if mode == "120000" else "file"
            link_t = (
                raw.decode("utf-8", errors="surrogateescape")
                if kind == "symlink"
                else None
            )
            entries_out.append(
                FrozenEntry(
                    repo_alias=alias,
                    relpath=rel,
                    kind=kind,
                    mode=mode,
                    size=len(raw),
                    sha256=sha256_bytes(raw),
                    link_target=link_t,
                )
            )
            total_b += len(raw)

        repos_out.append(
            RepoFreezeSummary(
                repo_alias=alias,
                container_root=croot,
                export_source_dir=export_source_for_alias(alias),
                artifact_destination=artifact_destination_for_alias(alias),
                has_unmerged_git_index=snap.has_unmerged_git_index,
                unmerged_git_paths=snap.unmerged_git_paths,
                entry_count=len(snap.files),
                total_bytes=total_b,
                tree_digest=tree_and_mode_digest(snap.files, snap.modes),
            )
        )

    dec_present = raw_decision_bytes is not None
    dec_sha = (
        sha256_bytes(raw_decision_bytes) if raw_decision_bytes is not None else None
    )
    dec_size = len(raw_decision_bytes) if raw_decision_bytes is not None else None
    dec_payload: dict[str, Any] | None = None
    if raw_decision_bytes is not None:
        try:
            parsed = json.loads(raw_decision_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = {"_malformed_decision_json": True}
        dec_payload = (
            parsed if isinstance(parsed, dict) else {"_malformed_decision_json": True}
        )

    rec = exec_receipt or FreezeExecutionReceipt()
    raw_p_bytes = rec.raw_patches_bytes
    patch_present = raw_p_bytes is not None
    patch_sha: str | None = None
    patch_size: int | None = None
    patch_aliases: tuple[str, ...] = ()
    if raw_p_bytes is not None:
        try:
            parsed_p = json.loads(raw_p_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FreezeIntegrityError(
                f"Malformed UTF-8/JSON in {PATCHES_RELPATH_IN_ARTIFACTS}: {exc}",
                code="malformed_patch_artifact",
                is_agent_violation=True,
            ) from exc
        if (
            not isinstance(parsed_p, dict)
            or not parsed_p
            or set(parsed_p.keys()) != set(start_digests.keys())
            or any(not isinstance(v, str) or not v.strip() for v in parsed_p.values())
        ):
            raise FreezeIntegrityError(
                f"{PATCHES_RELPATH_IN_ARTIFACTS} must map every writable repo alias {sorted(start_digests)} to a non-empty unified patch",
                code="invalid_patch_artifact_repos",
                is_agent_violation=True,
            )
        patch_sha = sha256_bytes(raw_p_bytes)
        patch_size = len(raw_p_bytes)
        patch_aliases = tuple(sorted(str(k) for k in parsed_p))

    return FrozenSubmissionManifest.build(
        attempt_id=attempt_id,
        trial_key=runtime_trial_key if (runtime_trial_key := trial_key) else trial_key,
        protocol_id=protocol_id,
        collection_generation=collection_generation,
        start_digests=start_digests,
        exclusion_rules=start_ref.excluded_untracked_dirs,
        repos=tuple(repos_out),
        entries=tuple(entries_out),
        decision_file_present=dec_present,
        decision_file_sha256=dec_sha,
        decision_file_size=dec_size,
        decision_payload=dec_payload,
        verified_agent_self_test=rec.verified_agent_self_test,
        self_test_receipts=rec.self_test_receipts,
        agent_exec_commands_digest=rec.agent_exec_commands_digest,
        patch_submission_present=patch_present,
        patch_file_sha256=patch_sha,
        patch_file_size=patch_size,
        patch_repo_aliases=patch_aliases,
    )


async def freeze_environment_at_agent_end(
    *,
    env: BaseEnvironment,
    store: TrustedControlStore,
    runtime: ActiveAttemptRuntime,
) -> None:
    """`TrialEvent.AGENT_END` callback: require `FreezeCapableEnvironment`, revoke writers, and capture freeze receipt (`B5`)."""
    attempt_id = runtime.record.attempt_id
    start_ref = runtime.start_ref
    if not isinstance(env, FreezeCapableEnvironment):
        store.persist_freeze_failure(
            attempt_id,
            code="missing_freeze_capability",
            detail=f"Environment {type(env).__name__} does not implement FreezeCapableEnvironment",
            is_agent_violation=False,
        )
        return

    try:
        snapshots, decision_bytes, exec_rec = await env.stop_writers_and_snapshot(
            writable_repo_roots=start_ref.writable_repo_roots,
            excluded_untracked_dirs=start_ref.excluded_untracked_dirs,
            start_trees=start_ref.repo_trees,
            export_base_dir=EXPORT_CONTAINER_BASE,
        )
        manifest = build_frozen_manifest(
            attempt_id=attempt_id,
            trial_key=runtime.record.trial_key,
            protocol_id=runtime.record.protocol_id,
            collection_generation=runtime.record.run_generation,
            start_ref=start_ref,
            snapshots=snapshots,
            raw_decision_bytes=decision_bytes,
            exec_receipt=exec_rec,
        )
        store.persist_frozen_manifest(attempt_id, manifest)

        # Write read-only mirror into `/logs/artifacts/swe_harbor_frozen_manifest.json` via atomic brand-new private inode (`R6`)
        local_root = getattr(env, "root_dir", None)
        mirror_bytes = canonical_json_bytes(manifest.model_dump(mode="json"))
        if (
            isinstance(local_root, Path)
            and local_root.is_dir()
            and not local_root.is_symlink()
        ):
            cur_anc = local_root
            for seg in ("logs", "artifacts"):
                cur_anc = cur_anc / seg
                if cur_anc.is_symlink():
                    raise FreezeIntegrityError(
                        f"Symlink ancestor rejected on mirror path: {cur_anc}",
                        code="unsafe_symlink",
                        is_agent_violation=True,
                    )
                if cur_anc.exists() and not cur_anc.is_dir():
                    cur_anc.unlink()
                cur_anc.mkdir(parents=True, exist_ok=True)
                os.chmod(cur_anc, 0o755)
            mp = cur_anc / MIRROR_MANIFEST_RELPATH_IN_ARTIFACTS
            if not mp.is_symlink() and mp.is_dir():
                for folder, _, _ in os.walk(mp, topdown=False, followlinks=False):
                    dp = Path(folder)
                    if not dp.is_symlink():
                        os.chmod(dp, 0o700)
                shutil.rmtree(mp)
            fd_m, tmp_m_s = tempfile.mkstemp(prefix=".swe_hb_mirror_", dir=str(cur_anc))
            tmp_mp = Path(tmp_m_s)
            try:
                with os.fdopen(fd_m, "wb") as fh_m:
                    fh_m.write(mirror_bytes)
                    os.fchmod(fh_m.fileno(), 0o444)
                os.replace(tmp_mp, mp)
            except Exception:
                if tmp_mp.exists():
                    tmp_mp.unlink()
                raise
    except FreezeIntegrityError as exc:
        is_agent_fault = exc.code in {
            "unsafe_agent_hardlink",
            "unsafe_agent_special_file",
            "unsafe_symlink",
            "unsafe_symlink_escape",
            "unsafe_symlink_reserved",
            "symlink_cycle",
            "entry_limit_exceeded",
            "byte_limit_exceeded",
            "corrupt_git_index",
        }
        store.persist_freeze_failure(
            attempt_id,
            code=exc.code,
            detail=str(exc),
            is_agent_violation=is_agent_fault,
        )
    except Exception as exc:  # noqa: BLE001
        store.persist_freeze_failure(
            attempt_id,
            code="freeze_provider_exception",
            detail=str(exc),
            is_agent_violation=False,
        )


def _reconstruct_submission_from_wire_trees(
    *,
    frozen: FrozenSubmissionManifest,
    wire_files_by_repo: dict[str, dict[str, bytes]],
    wire_decision_bytes: bytes | None,
    wire_patches_bytes: bytes | None = None,
    hop_label: str,
) -> SubmissionRef:
    """Verify wire-transferred files byte-for-byte against `frozen` and restore `100644/100755/120000` modes."""
    if not frozen.verify_digest():
        raise ArtifactTransferError(
            f"{hop_label}: Corrupt frozen manifest digest",
            code="corrupt_frozen_manifest",
        )
    if frozen.wire_version != 1:
        raise ArtifactTransferError(
            f"{hop_label}: Unsupported wire_version {frozen.wire_version}",
            code="unsupported_wire_version",
        )

    expected_by_repo: dict[str, dict[str, FrozenEntry]] = {
        r.repo_alias: {} for r in frozen.repos
    }
    for e in frozen.entries:
        if e.repo_alias not in expected_by_repo:
            raise ArtifactTransferError(
                f"{hop_label}: Entry references undeclared repo {e.repo_alias!r}",
                code="corrupt_frozen_manifest",
            )
        expected_by_repo[e.repo_alias][e.relpath] = e

    if set(wire_files_by_repo) != set(expected_by_repo):
        raise ArtifactTransferError(
            f"{hop_label}: Transferred repo set {sorted(wire_files_by_repo)} != frozen {sorted(expected_by_repo)}",
            code="missing_repo_artifact",
        )

    reconstructed_trees: dict[str, dict[str, bytes]] = {}
    reconstructed_modes: dict[str, dict[str, str]] = {}

    for r_sum in frozen.repos:
        alias = r_sum.repo_alias
        exp_map = expected_by_repo[alias]
        got_map = wire_files_by_repo[alias]
        if len(exp_map) != r_sum.entry_count:
            raise ArtifactTransferError(
                f"{hop_label}: Frozen entry_count mismatch on {alias!r}",
                code="corrupt_frozen_manifest",
            )
        if set(got_map) != set(exp_map):
            missing = sorted(set(exp_map) - set(got_map))[:5]
            extra = sorted(set(got_map) - set(exp_map))[:5]
            raise ArtifactTransferError(
                f"{hop_label}: File set mismatch on repo {alias!r} (missing={missing}, extra={extra})",
                code="artifact_file_set_mismatch",
            )

        r_files: dict[str, bytes] = {}
        r_modes: dict[str, str] = {}
        for rel, exp_e in sorted(exp_map.items()):
            raw = got_map[rel]
            if len(raw) != exp_e.size or sha256_bytes(raw) != exp_e.sha256:
                raise ArtifactTransferError(
                    f"{hop_label}: Content SHA-256/size mismatch on {alias}:{rel}",
                    code="artifact_content_mismatch",
                )
            if exp_e.kind == "symlink" and (
                exp_e.mode != "120000"
                or exp_e.link_target is None
                or raw.decode("utf-8", errors="surrogateescape") != exp_e.link_target
            ):
                raise ArtifactTransferError(
                    f"{hop_label}: Symlink wire projection mismatch on {alias}:{rel}",
                    code="symlink_wire_mismatch",
                )
            r_files[rel] = raw
            r_modes[rel] = exp_e.mode

        validate_tree_structure_and_symlinks(r_files, r_modes)
        if tree_and_mode_digest(r_files, r_modes) != r_sum.tree_digest:
            raise ArtifactTransferError(
                f"{hop_label}: Reconstructed tree digest mismatch on repo {alias!r}",
                code="reconstructed_tree_digest_mismatch",
            )
        reconstructed_trees[alias] = r_files
        reconstructed_modes[alias] = r_modes

    if frozen.decision_file_present:
        if wire_decision_bytes is None:
            raise ArtifactTransferError(
                f"{hop_label}: Decision file was frozen but lost in artifact transfer",
                code="decision_artifact_lost",
            )
        if (
            frozen.decision_file_size is not None
            and len(wire_decision_bytes) != frozen.decision_file_size
        ) or sha256_bytes(wire_decision_bytes) != frozen.decision_file_sha256:
            raise ArtifactTransferError(
                f"{hop_label}: Decision file SHA-256/size mismatch after transfer",
                code="decision_artifact_corrupted",
            )
    elif wire_decision_bytes is not None:
        raise ArtifactTransferError(
            f"{hop_label}: Unfrozen extra decision file appeared after freeze",
            code="unfrozen_decision_file_injected",
        )

    parsed_wire_patches: dict[str, str] = {}
    if frozen.patch_submission_present:
        if wire_patches_bytes is None:
            raise ArtifactTransferError(
                f"{hop_label}: Patch file {PATCHES_RELPATH_IN_ARTIFACTS!r} was frozen but lost in artifact transfer",
                code="patch_artifact_lost",
            )
        if (
            frozen.patch_file_size is not None
            and len(wire_patches_bytes) != frozen.patch_file_size
        ) or sha256_bytes(wire_patches_bytes) != frozen.patch_file_sha256:
            raise ArtifactTransferError(
                f"{hop_label}: Patch file {PATCHES_RELPATH_IN_ARTIFACTS!r} size or SHA-256 mismatch after transfer",
                code="patch_artifact_corrupted",
            )
        try:
            raw_p_doc = json.loads(wire_patches_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactTransferError(
                f"{hop_label}: Malformed transferred patch JSON: {exc}",
                code="patch_artifact_corrupted",
            ) from exc
        exp_patch_repos = set(frozen.patch_repo_aliases or frozen.start_digests.keys())
        if (
            not isinstance(raw_p_doc, dict)
            or set(raw_p_doc.keys()) != exp_patch_repos
            or any(not isinstance(v, str) or not v.strip() for v in raw_p_doc.values())
        ):
            raise ArtifactTransferError(
                f"{hop_label}: Transferred patch repo set disagrees with frozen expectation {sorted(exp_patch_repos)}",
                code="patch_artifact_repo_mismatch",
            )
        parsed_wire_patches = {str(k): str(v) for k, v in sorted(raw_p_doc.items())}
    elif wire_patches_bytes is not None:
        raise ArtifactTransferError(
            f"{hop_label}: Unfrozen extra patch file appeared after freeze",
            code="unfrozen_patch_file_injected",
        )

    dec_doc = frozen.decision_payload or {}
    unmerged_set = {r.repo_alias for r in frozen.repos if r.has_unmerged_git_index}
    if bool(dec_doc.get("has_unresolved_merge_conflicts")):
        unmerged_set.add("primary")
    unmerged_repos = tuple(sorted(unmerged_set))
    sub_sha = canonical_sha256(
        {
            "frozen_manifest_sha256": frozen.manifest_sha256,
            "repo_digests": {r.repo_alias: r.tree_digest for r in frozen.repos},
            "unmerged_repos": list(unmerged_repos),
            "decision_file_sha256": frozen.decision_file_sha256,
            "verified_agent_self_test": frozen.verified_agent_self_test,
            "patch_submission_present": frozen.patch_submission_present,
            "patch_file_sha256": frozen.patch_file_sha256,
            "repo_patches": parsed_wire_patches,
        }
    )
    if frozen.patch_submission_present:
        base_digests_for_patches = {
            alias: frozen.start_digests[alias]
            for alias in sorted(parsed_wire_patches)
            if alias in frozen.start_digests
        }
        return SubmissionRef(
            submission_kind="patch",
            submission_sha256=sub_sha,
            frozen_manifest_sha256=frozen.manifest_sha256,
            unmerged_git_repos=unmerged_repos,
            decision=dec_doc.get("decision")
            if isinstance(dec_doc.get("decision"), str)
            else None,
            rationale=dec_doc.get("rationale")
            if isinstance(dec_doc.get("rationale"), str)
            else None,
            self_verified_noop=bool(dec_doc.get("self_verified_noop", False)),
            self_verification_evidence=str(
                dec_doc.get("self_verification_evidence") or ""
            ),
            verified_agent_self_test=frozen.verified_agent_self_test,
            self_test_receipts=frozen.self_test_receipts,
            repo_patches=parsed_wire_patches,
            patch_base_digests=base_digests_for_patches,
        )
    return SubmissionRef(
        submission_kind="reconciled_tree",
        submission_sha256=sub_sha,
        frozen_manifest_sha256=frozen.manifest_sha256,
        repo_trees=reconstructed_trees,
        repo_modes=reconstructed_modes,
        unmerged_git_repos=unmerged_repos,
        decision=dec_doc.get("decision")
        if isinstance(dec_doc.get("decision"), str)
        else None,
        rationale=dec_doc.get("rationale")
        if isinstance(dec_doc.get("rationale"), str)
        else None,
        self_verified_noop=bool(dec_doc.get("self_verified_noop", False)),
        self_verification_evidence=str(dec_doc.get("self_verification_evidence") or ""),
        verified_agent_self_test=frozen.verified_agent_self_test,
        self_test_receipts=frozen.self_test_receipts,
    )


def _read_wire_directory_on_host(
    wire_dir: Path,
    *,
    max_entries: int = _MAX_WIRE_ENTRIES,
    max_total_bytes: int = _MAX_WIRE_TOTAL_BYTES,
) -> dict[str, bytes]:
    if not wire_dir.exists() and not wire_dir.is_symlink():
        raise ArtifactTransferError(
            f"Missing expected artifact directory: {wire_dir}",
            code="missing_artifact_directory",
        )
    if wire_dir.is_symlink() or not wire_dir.is_dir():
        raise ArtifactTransferError(
            f"Host artifact dir is non-directory or symlink: {wire_dir}",
            code="unsafe_host_artifact_dir",
        )
    out: dict[str, bytes] = {}
    total_b = 0
    for folder, dirs, names in os.walk(
        wire_dir, followlinks=False, onerror=_raise_wire_walk_error
    ):
        parent = Path(folder)
        for d in dirs:
            if (parent / d).is_symlink():
                raise ArtifactTransferError(
                    f"Unexpected symlink directory in wire projection: {parent / d}",
                    code="unexpected_wire_symlink",
                )
        for fn in sorted(names):
            if len(out) + 1 > max_entries:
                raise ArtifactTransferError(
                    f"Wire directory entry count exceeds {max_entries}",
                    code="wire_entry_limit_exceeded",
                )
            fp = parent / fn
            st = fp.lstat()
            if not stat.S_ISREG(st.st_mode):
                raise ArtifactTransferError(
                    f"Non-regular file in wire projection: {fp}",
                    code="unexpected_wire_nonregular",
                )
            total_b += st.st_size
            if total_b > max_total_bytes:
                raise ArtifactTransferError(
                    f"Wire directory byte size exceeds {max_total_bytes}",
                    code="wire_byte_limit_exceeded",
                )
            rel = validate_safe_relpath(
                fp.relative_to(wire_dir).as_posix(), forbid_git=True
            )
            out[rel] = fp.read_bytes()
    return out


def reconcile_hop1_on_host(
    *,
    artifacts_dir: Path,
    frozen: FrozenSubmissionManifest,
    expected_repo_aliases: set[str] | None = None,
    expected_artifact_excludes: dict[str, tuple[str, ...]] | None = None,
    lock_readonly: bool = True,
) -> SubmissionRef:
    """Hop-1 (`TrialEvent.VERIFICATION_START`): reconcile Harbor's `artifacts/manifest.json` 5-tuples + host `artifacts/` (`B6`)."""
    if (
        expected_repo_aliases is not None
        and {r.repo_alias for r in frozen.repos} != expected_repo_aliases
    ):
        raise ArtifactTransferError(
            "Frozen manifest repo alias set disagrees with StartRef writable repos",
            code="missing_repo_in_artifact_manifest",
        )
    hb_manifest_path = artifacts_dir / "manifest.json"
    if not hb_manifest_path.is_file() or hb_manifest_path.is_symlink():
        raise ArtifactTransferError(
            "Missing Harbor artifacts/manifest.json on host",
            code="missing_harbor_artifact_manifest",
        )
    try:
        raw_list = json.loads(hb_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_list, list):
            raise TypeError("artifacts/manifest.json must be a JSON array")
        hb_manifest = ArtifactManifest.model_validate({"entries": raw_list})
    except Exception as exc:
        raise ArtifactTransferError(
            f"Malformed Harbor artifacts/manifest.json: {exc}",
            code="malformed_harbor_artifact_manifest",
        ) from exc

    seen_keys: set[tuple[str, str, str, str, tuple[str, ...]]] = set()
    by_src_dst: dict[tuple[str, str], Any] = {}
    for entry in hb_manifest.entries:
        svc = entry.service or "main"
        if svc != "main":
            raise ArtifactTransferError(
                f"Unexpected sidecar service {svc!r} in artifact manifest",
                code="unexpected_artifact_service",
            )
        key = (
            svc,
            entry.source.rstrip("/"),
            entry.destination,
            entry.type,
            tuple(entry.exclude or ()),
        )
        if key in seen_keys:
            raise ArtifactTransferError(
                f"Duplicate entry in artifacts/manifest.json: {key}",
                code="duplicate_artifact_manifest_entry",
            )
        seen_keys.add(key)
        sd_key = (entry.source.rstrip("/"), entry.destination)
        if sd_key in by_src_dst:
            raise ArtifactTransferError(
                f"Overlapping/repeated source-destination in artifacts/manifest.json: {sd_key}",
                code="duplicate_artifact_manifest_entry",
            )
        by_src_dst[sd_key] = entry

    excl_by_alias = expected_artifact_excludes or {}
    expected_sd_keys: set[tuple[str, str]] = {
        ("/logs/artifacts", "artifacts/logs/artifacts")
    }
    for r_sum in frozen.repos:
        exp_sd = (
            r_sum.export_source_dir.rstrip("/"),
            f"artifacts/{r_sum.artifact_destination}",
        )
        expected_sd_keys.add(exp_sd)
        matched = by_src_dst.get(exp_sd)
        if matched is None:
            raise ArtifactTransferError(
                f"Missing required repo entry {exp_sd} in artifacts/manifest.json",
                code="missing_repo_in_artifact_manifest",
            )
        if matched.type != "directory":
            raise ArtifactTransferError(
                f"Repo artifact {exp_sd} must be directory, got {matched.type!r}",
                code="invalid_artifact_type",
            )
        exp_excl = tuple(excl_by_alias.get(r_sum.repo_alias, ()))
        if tuple(matched.exclude or ()) != exp_excl:
            raise ArtifactTransferError(
                f"Repo artifact {exp_sd} exclude {list(matched.exclude or ())} != expected {list(exp_excl)}",
                code="artifact_manifest_exclude_mismatch",
            )
        if matched.status in {"failed", "skipped"}:
            raise ArtifactTransferError(
                f"Harbor collection reported status={matched.status!r} for {exp_sd}",
                code="harbor_artifact_collection_failed",
            )
        if matched.status == "empty" and r_sum.entry_count > 0:
            raise ArtifactTransferError(
                f"Harbor reported empty directory for non-empty frozen repo {r_sum.repo_alias!r}",
                code="harbor_artifact_truncated_empty",
            )

    conv_entry = by_src_dst.get(("/logs/artifacts", "artifacts/logs/artifacts"))
    if conv_entry is None or conv_entry.status in {"failed", "skipped"}:
        raise ArtifactTransferError(
            "Convention /logs/artifacts collection missing or failed in artifacts/manifest.json",
            code="convention_artifact_collection_failed",
        )
    if conv_entry.type != "directory" or tuple(conv_entry.exclude or ()) != ():
        raise ArtifactTransferError(
            f"Convention /logs/artifacts entry has invalid type/exclude: type={conv_entry.type!r}, exclude={conv_entry.exclude!r}",
            code="invalid_convention_artifact_type",
        )
    conv_host_dir = artifacts_dir / "logs" / "artifacts"
    if not conv_host_dir.is_dir() or conv_host_dir.is_symlink():
        raise ArtifactTransferError(
            "Missing or non-directory host convention artifacts/logs/artifacts",
            code="missing_convention_artifact_directory",
        )

    stale_extra = set(by_src_dst) - expected_sd_keys
    if stale_extra:
        raise ArtifactTransferError(
            f"Unexpected/stale entries in artifacts/manifest.json: {sorted(stale_extra)}",
            code="unexpected_artifact_manifest_entries",
        )

    # Cross-check optional mirror manifest inside `artifacts/logs/artifacts/` (detects post-freeze tampering/forgery)
    mirror_p = (
        artifacts_dir / "logs" / "artifacts" / MIRROR_MANIFEST_RELPATH_IN_ARTIFACTS
    )
    if mirror_p.exists() or mirror_p.is_symlink():
        if mirror_p.is_symlink() or not mirror_p.is_file():
            raise ArtifactTransferError(
                "Forged non-regular mirror manifest in /logs/artifacts",
                code="forged_mirror_manifest",
            )
        try:
            mirror_doc = FrozenSubmissionManifest.model_validate_json(
                mirror_p.read_bytes()
            )
        except Exception as exc:
            raise ArtifactTransferError(
                f"Corrupt mirror manifest in /logs/artifacts: {exc}",
                code="forged_mirror_manifest",
            ) from exc
        if (
            mirror_doc.manifest_sha256 != frozen.manifest_sha256
            or not mirror_doc.verify_digest()
        ):
            raise ArtifactTransferError(
                "Mirror manifest in /logs/artifacts diverges from control-plane freeze receipt",
                code="forged_mirror_manifest",
            )

    wire_by_repo: dict[str, dict[str, bytes]] = {}
    for r_sum in frozen.repos:
        host_repo_dir = artifacts_dir / r_sum.artifact_destination
        wire_by_repo[r_sum.repo_alias] = _read_wire_directory_on_host(host_repo_dir)
        if lock_readonly and host_repo_dir.is_dir():
            for folder, _, fnames in os.walk(host_repo_dir, topdown=False):
                for fn in fnames:
                    fp = Path(folder) / fn
                    st_fp = fp.lstat()
                    if stat.S_ISREG(st_fp.st_mode) and st_fp.st_nlink == 1:
                        os.chmod(fp, 0o444)

    dec_host_p = artifacts_dir / "logs" / "artifacts" / DECISION_RELPATH_IN_ARTIFACTS
    dec_bytes: bytes | None = None
    if dec_host_p.exists() or dec_host_p.is_symlink():
        if dec_host_p.is_symlink() or not dec_host_p.is_file():
            raise ArtifactTransferError(
                "Non-regular decision artifact on host",
                code="invalid_decision_artifact",
            )
        dec_bytes = dec_host_p.read_bytes()

    patch_host_p = artifacts_dir / "logs" / "artifacts" / PATCHES_RELPATH_IN_ARTIFACTS
    patch_bytes: bytes | None = None
    if patch_host_p.exists() or patch_host_p.is_symlink():
        if patch_host_p.is_symlink() or not patch_host_p.is_file():
            raise ArtifactTransferError(
                "Non-regular patch artifact on host",
                code="invalid_patch_artifact",
            )
        patch_bytes = patch_host_p.read_bytes()

    return _reconstruct_submission_from_wire_trees(
        frozen=frozen,
        wire_files_by_repo=wire_by_repo,
        wire_decision_bytes=dec_bytes,
        wire_patches_bytes=patch_bytes,
        hop_label="Hop-1(host)",
    )


_HOP2_READ_PY = r"""
import base64, json, os, stat, sys
from pathlib import Path

cfg = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
max_entries = int(cfg.get("max_entries", 50000))
max_bytes = int(cfg.get("max_total_bytes", 536870912))
repos_out = {}
for alias, src_dir in sorted(cfg["repo_sources"].items()):
    p = Path(src_dir)
    if not p.exists() and not p.is_symlink():
        print(json.dumps({"error": f"missing_dir:{src_dir}", "code": "missing_artifact_directory"}))
        sys.exit(2)
    if p.is_symlink() or not p.is_dir():
        print(json.dumps({"error": f"non_dir:{src_dir}", "code": "hop2_invalid_wire_tree"}))
        sys.exit(2)
    files = {}
    total_b = 0
    for folder, dirs, names in os.walk(p, followlinks=False):
        parent = Path(folder)
        for d in dirs:
            if (parent / d).is_symlink():
                print(json.dumps({"error": f"symlink_dir:{parent / d}", "code": "unexpected_wire_symlink"}))
                sys.exit(2)
        for fn in sorted(names):
            if len(files) + 1 > max_entries:
                print(json.dumps({"error": "entry_limit", "code": "wire_entry_limit_exceeded"}))
                sys.exit(2)
            fp = parent / fn
            st = fp.lstat()
            if not stat.S_ISREG(st.st_mode):
                print(json.dumps({"error": f"non_reg:{fp}", "code": "unexpected_wire_nonregular"}))
                sys.exit(2)
            total_b += st.st_size
            if total_b > max_bytes:
                print(json.dumps({"error": "byte_limit", "code": "wire_byte_limit_exceeded"}))
                sys.exit(2)
            rel = fp.relative_to(p).as_posix()
            files[rel] = base64.b64encode(fp.read_bytes()).decode("ascii")
    repos_out[alias] = files

dec_p = Path("/logs/artifacts") / cfg["decision_relpath"]
dec_b64 = None
if dec_p.exists() or dec_p.is_symlink():
    if dec_p.is_symlink() or not dec_p.is_file():
        print(json.dumps({"error": "non_reg_decision", "code": "invalid_decision_artifact"}))
        sys.exit(2)
    dec_b64 = base64.b64encode(dec_p.read_bytes()).decode("ascii")
patch_p = Path("/logs/artifacts") / cfg["patches_relpath"]
patches_b64 = None
if patch_p.exists() or patch_p.is_symlink():
    if patch_p.is_symlink() or not patch_p.is_file():
        print(json.dumps({"error": "non_reg_patches", "code": "invalid_patch_artifact"}))
        sys.exit(2)
    patches_b64 = base64.b64encode(patch_p.read_bytes()).decode("ascii")
print(json.dumps({"ok": True, "repos": repos_out, "decision_b64": dec_b64, "patches_b64": patches_b64}))
"""


async def reconcile_hop2_in_verifier_env(
    *,
    verifier_env: BaseEnvironment,
    frozen: FrozenSubmissionManifest,
) -> SubmissionRef:
    """Hop-2 (`SWEHarborVerifier.verify()`): verify artifacts uploaded into the separate verifier environment (`B6`, `R11`)."""
    local_root = getattr(verifier_env, "root_dir", None)
    if isinstance(local_root, Path) and local_root.is_dir():
        wire_by_repo: dict[str, dict[str, bytes]] = {}
        for r_sum in frozen.repos:
            rel_src = r_sum.export_source_dir.lstrip("/")
            wire_by_repo[r_sum.repo_alias] = _read_wire_directory_on_host(
                local_root / rel_src
            )
        dec_p = local_root / "logs" / "artifacts" / DECISION_RELPATH_IN_ARTIFACTS
        if dec_p.is_symlink() or (dec_p.exists() and not dec_p.is_file()):
            raise ArtifactTransferError(
                "Invalid decision file in Hop-2 verifier env",
                code="invalid_decision_artifact",
            )
        dec_bytes = dec_p.read_bytes() if dec_p.is_file() else None
        patch_p = local_root / "logs" / "artifacts" / PATCHES_RELPATH_IN_ARTIFACTS
        if patch_p.is_symlink() or (patch_p.exists() and not patch_p.is_file()):
            raise ArtifactTransferError(
                "Invalid patch file in Hop-2 verifier env",
                code="invalid_patch_artifact",
            )
        patch_bytes = patch_p.read_bytes() if patch_p.is_file() else None
        return _reconstruct_submission_from_wire_trees(
            frozen=frozen,
            wire_files_by_repo=wire_by_repo,
            wire_decision_bytes=dec_bytes,
            wire_patches_bytes=patch_bytes,
            hop_label="Hop-2(verifier_env)",
        )

    cfg = {
        "repo_sources": {r.repo_alias: r.export_source_dir for r in frozen.repos},
        "decision_relpath": DECISION_RELPATH_IN_ARTIFACTS,
        "patches_relpath": PATCHES_RELPATH_IN_ARTIFACTS,
        "max_entries": _MAX_WIRE_ENTRIES,
        "max_total_bytes": _MAX_WIRE_TOTAL_BYTES,
    }
    cfg_b64 = base64.b64encode(canonical_json_bytes(cfg)).decode("ascii")
    script_b64 = base64.b64encode(_HOP2_READ_PY.encode("utf-8")).decode("ascii")
    res = await verifier_env.exec(
        f"python3 -c \"import base64; exec(base64.b64decode('{script_b64}').decode('utf-8'))\" {shlex.quote(cfg_b64)}",
        user="root",
        timeout_sec=120,
    )
    if res.return_code == 2 and res.stdout is not None and len(res.stdout) > 0:
        err_doc = json.loads(res.stdout.strip().splitlines()[-1])
        raise ArtifactTransferError(
            f"Hop-2 invalid wire tree: {err_doc.get('error')}",
            code=str(err_doc.get("code") or "hop2_invalid_wire_tree"),
        )
    if res.return_code != 0 or res.stdout is None or len(res.stdout) == 0:
        raise ArtifactTransferError(
            f"Hop-2 verifier inspection failed (rc={res.return_code}): {res.stderr or res.stdout}",
            code="hop2_inspection_failed",
        )
    doc = json.loads(res.stdout.strip().splitlines()[-1])
    if not doc.get("ok"):
        raise ArtifactTransferError(
            f"Hop-2 invalid wire tree: {doc.get('error')}",
            code=str(doc.get("code") or "hop2_invalid_wire_tree"),
        )
    wire_by_repo = {
        alias: {
            validate_safe_relpath(k, forbid_git=True): base64.b64decode(
                v.encode("ascii"), validate=True
            )
            for k, v in f_map.items()
        }
        for alias, f_map in doc["repos"].items()
    }
    dec_bytes = (
        base64.b64decode(doc["decision_b64"].encode("ascii"), validate=True)
        if doc.get("decision_b64")
        else None
    )
    patch_bytes = (
        base64.b64decode(doc["patches_b64"].encode("ascii"), validate=True)
        if doc.get("patches_b64")
        else None
    )
    return _reconstruct_submission_from_wire_trees(
        frozen=frozen,
        wire_files_by_repo=wire_by_repo,
        wire_decision_bytes=dec_bytes,
        wire_patches_bytes=patch_bytes,
        hop_label="Hop-2(verifier_env)",
    )
