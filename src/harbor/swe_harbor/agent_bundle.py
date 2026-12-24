"""Offline agent tool bundle validation, fingerprinting, staging, and packaging.

Supports injecting prebuilt agent executables or tool directories (e.g. `codex`, `claude`,
or multi-file runtime bundles) into pinned SWE-Ark Docker containers without rebuilding
task images or downloading binaries from the internet at trial time.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict

from harbor.swe_harbor.contracts import (
    canonical_json_bytes,
    canonical_sha256,
    validate_safe_relpath,
    validate_symlink_graph_in_memory,
)
from harbor.swe_harbor.errors import FreezeIntegrityError, TrustedConfigError

AGENT_BUNDLE_CONTAINER_ROOT = "/opt/swe-agent"
AGENT_BUNDLE_MANIFEST_NAME = "swe_agent_bundle.json"
_MAX_BUNDLE_ENTRIES = 100_000
_MAX_BUNDLE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB

# Reserved system/runtime binaries that an agent bundle must NEVER symlink into /usr/local/bin
# (prevents shadowing container Python/shell/git/pytest or breaking venv pyvenv.cfg discovery).
RESERVED_SYSTEM_BIN_NAMES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "dash",
        "zsh",
        "env",
        "python",
        "python3",
        "python3.10",
        "python3.11",
        "python3.12",
        "python3.13",
        "pip",
        "pip3",
        "pytest",
        "git",
        "rm",
        "cp",
        "mv",
        "ln",
        "chmod",
        "chown",
        "mkdir",
        "test",
        "cat",
        "ls",
        "id",
        "whoami",
        "true",
        "false",
        "sleep",
        "tar",
        "gzip",
        "curl",
        "wget",
        "activate",
        "activate.csh",
        "activate.fish",
        "activate.ps1",
        "Activate.ps1",
    }
)


class ResolvedAgentBundle(BaseModel):
    """Validated host-side reference to an offline agent binary or bundle directory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_path: str
    is_single_file: bool
    bin_names: tuple[str, ...]
    entry_count: int
    total_bytes: int
    bundle_sha256: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _validate_bin_name(name: str, *, allow_reserved: bool = False) -> str:
    if (
        not name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or name in {".", ".."}
        or any(ch.isspace() for ch in name)
    ):
        raise TrustedConfigError(
            f"Unsafe agent binary name: {name!r}",
            code="invalid_agent_bundle",
        )
    if not allow_reserved and name in RESERVED_SYSTEM_BIN_NAMES:
        raise TrustedConfigError(
            f"Agent bundle entrypoint {name!r} conflicts with reserved system binary name",
            code="reserved_agent_binary_name",
        )
    return name


def _unlock_dirs_for_removal(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        return
    for folder, _, _ in os.walk(path, topdown=False, followlinks=False):
        dp = Path(folder)
        if not dp.is_symlink():
            try:
                os.chmod(dp, 0o700)
            except OSError:
                pass


def _read_declared_entry_bins(root: Path) -> tuple[str, ...] | None:
    manifest_p = root / AGENT_BUNDLE_MANIFEST_NAME
    if not manifest_p.is_file() or manifest_p.is_symlink():
        return None
    try:
        doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrustedConfigError(
            f"Malformed {AGENT_BUNDLE_MANIFEST_NAME} in {root}: {exc}",
            code="invalid_agent_bundle",
        ) from exc
    if not isinstance(doc, dict):
        raise TrustedConfigError(
            f"{AGENT_BUNDLE_MANIFEST_NAME} must be a JSON object",
            code="invalid_agent_bundle",
        )
    raw_entries = doc.get("entry_bins")
    if raw_entries is None:
        return None
    if not isinstance(raw_entries, list) or not raw_entries:
        raise TrustedConfigError(
            f"{AGENT_BUNDLE_MANIFEST_NAME} 'entry_bins' must be a non-empty list of binary names",
            code="invalid_agent_bundle",
        )
    return tuple(sorted({_validate_bin_name(str(x)) for x in raw_entries}))


def resolve_agent_bundle(
    bundle_path: str | Path,
    *,
    max_entries: int = _MAX_BUNDLE_ENTRIES,
    max_total_bytes: int = _MAX_BUNDLE_BYTES,
) -> ResolvedAgentBundle:
    """Validate an offline agent binary or directory bundle and compute its deterministic SHA-256."""
    raw_path = Path(bundle_path).expanduser()
    if not raw_path.exists():
        raise TrustedConfigError(
            f"Agent bundle path does not exist: {raw_path}",
            code="missing_agent_bundle",
        )

    # Single executable file (e.g. `/home/user/.local/bin/codex`, resolving symlink on host).
    if raw_path.is_file():
        abs_source = raw_path.parent.resolve() / raw_path.name
        real_file = raw_path.resolve()
        st = real_file.stat()
        if not stat.S_ISREG(st.st_mode):
            raise TrustedConfigError(
                f"Agent binary is not a regular file: {raw_path}",
                code="invalid_agent_bundle",
            )
        if not (st.st_mode & 0o111):
            raise TrustedConfigError(
                f"Agent binary is not executable: {raw_path}",
                code="invalid_agent_bundle",
            )
        if st.st_size > max_total_bytes:
            raise TrustedConfigError(
                f"Agent binary exceeds size limit ({st.st_size} > {max_total_bytes})",
                code="agent_bundle_too_large",
            )
        bin_name = _validate_bin_name(raw_path.name)
        digest = _sha256_file(real_file)
        bundle_sha = canonical_sha256(
            {
                "format": "swe_agent_bundle.v1",
                "entries": {f"bin/{bin_name}": [digest, "100755"]},
            }
        )
        return ResolvedAgentBundle(
            source_path=str(abs_source),
            is_single_file=True,
            bin_names=(bin_name,),
            entry_count=1,
            total_bytes=st.st_size,
            bundle_sha256=bundle_sha,
        )

    if not raw_path.is_dir():
        raise TrustedConfigError(
            f"Agent bundle must be a regular executable file or directory: {raw_path}",
            code="invalid_agent_bundle",
        )

    root = raw_path.resolve()
    declared_entry_bins = _read_declared_entry_bins(root)
    entries: dict[str, list[str]] = {}
    symlinks: dict[str, bytes] = {}
    available_bin_execs: set[str] = set()
    total_bytes = 0

    for folder, dirs, files in os.walk(root, topdown=True, followlinks=False):
        dirs.sort()
        files.sort()
        parent = Path(folder)
        kept_dirs: list[str] = []
        for d in dirs:
            dp = parent / d
            rel_d = dp.relative_to(root).as_posix()
            try:
                norm_d = validate_safe_relpath(rel_d, forbid_git=True)
            except FreezeIntegrityError as exc:
                raise TrustedConfigError(
                    f"Unsafe path in agent bundle: {rel_d!r}",
                    code="invalid_agent_bundle",
                ) from exc
            st_d = dp.lstat()
            if stat.S_ISLNK(st_d.st_mode):
                if len(entries) + 1 > max_entries:
                    raise TrustedConfigError(
                        f"Agent bundle entry count exceeds limit {max_entries}",
                        code="agent_bundle_too_large",
                    )
                target_b = os.readlink(dp).encode("utf-8", errors="surrogateescape")
                total_bytes += len(target_b)
                if total_bytes > max_total_bytes:
                    raise TrustedConfigError(
                        f"Agent bundle exceeds size limit ({total_bytes} > {max_total_bytes})",
                        code="agent_bundle_too_large",
                    )
                symlinks[norm_d] = target_b
                entries[norm_d] = [hashlib.sha256(target_b).hexdigest(), "120000"]
            elif stat.S_ISDIR(st_d.st_mode):
                kept_dirs.append(d)
            else:
                raise TrustedConfigError(
                    f"Unsupported special directory entry in agent bundle: {norm_d!r}",
                    code="invalid_agent_bundle",
                )
        dirs[:] = kept_dirs

        for fn in files:
            fp = parent / fn
            rel_f = fp.relative_to(root).as_posix()
            try:
                norm_f = validate_safe_relpath(rel_f, forbid_git=True)
            except FreezeIntegrityError as exc:
                raise TrustedConfigError(
                    f"Unsafe path in agent bundle: {rel_f!r}",
                    code="invalid_agent_bundle",
                ) from exc
            st = fp.lstat()
            if len(entries) + 1 > max_entries:
                raise TrustedConfigError(
                    f"Agent bundle entry count exceeds limit {max_entries}",
                    code="agent_bundle_too_large",
                )
            if stat.S_ISLNK(st.st_mode):
                target_b = os.readlink(fp).encode("utf-8", errors="surrogateescape")
                total_bytes += len(target_b)
                if total_bytes > max_total_bytes:
                    raise TrustedConfigError(
                        f"Agent bundle exceeds size limit ({total_bytes} > {max_total_bytes})",
                        code="agent_bundle_too_large",
                    )
                symlinks[norm_f] = target_b
                entries[norm_f] = [hashlib.sha256(target_b).hexdigest(), "120000"]
            elif stat.S_ISREG(st.st_mode):
                total_bytes += st.st_size
                if total_bytes > max_total_bytes:
                    raise TrustedConfigError(
                        f"Agent bundle exceeds size limit ({total_bytes} > {max_total_bytes})",
                        code="agent_bundle_too_large",
                    )
                mode = "100755" if (st.st_mode & 0o111) else "100644"
                entries[norm_f] = [_sha256_file(fp), mode]
            else:
                raise TrustedConfigError(
                    f"Special file rejected in agent bundle: {norm_f!r}",
                    code="invalid_agent_bundle",
                )

            parts = PurePosixPath(norm_f).parts
            if (
                len(parts) == 2
                and parts[0] == "bin"
                and entries[norm_f][1] in {"100755", "120000"}
            ):
                available_bin_execs.add(_validate_bin_name(parts[1], allow_reserved=True))

    if symlinks:
        try:
            validate_symlink_graph_in_memory(symlinks)
        except FreezeIntegrityError as exc:
            raise TrustedConfigError(
                f"Unsafe symlink in agent bundle: {exc}",
                code="invalid_agent_bundle",
            ) from exc

    if declared_entry_bins is not None:
        missing = sorted(set(declared_entry_bins) - available_bin_execs)
        if missing:
            raise TrustedConfigError(
                f"Declared entry_bins {missing!r} missing or non-executable under bin/ in {root}",
                code="missing_agent_bundle_binaries",
            )
        bin_names = declared_entry_bins
    else:
        # Exclude reserved system/venv helper binaries (e.g. bin/python3, bin/pip) automatically
        # so multi-file venv bundles never shadow the task container's Python/shell runtime.
        bin_names = tuple(
            sorted(
                _validate_bin_name(name)
                for name in available_bin_execs
                if name not in RESERVED_SYSTEM_BIN_NAMES
            )
        )

    if not bin_names:
        raise TrustedConfigError(
            f"Agent bundle directory {root} must contain at least one non-reserved executable under bin/",
            code="missing_agent_bundle_binaries",
        )

    bundle_sha = canonical_sha256(
        {
            "format": "swe_agent_bundle.v1",
            "entries": entries,
        }
    )
    return ResolvedAgentBundle(
        source_path=str(root),
        is_single_file=False,
        bin_names=bin_names,
        entry_count=len(entries),
        total_bytes=total_bytes,
        bundle_sha256=bundle_sha,
    )


def stage_agent_bundle_for_copy(bundle: ResolvedAgentBundle, dest_dir: Path) -> None:
    """Materialize a validated agent bundle into a temporary directory ready for `docker cp`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    src = Path(bundle.source_path)
    if bundle.is_single_file:
        bin_dir = dest_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        target = bin_dir / bundle.bin_names[0]
        shutil.copyfile(src.resolve(), target)
        target.chmod(0o755)
        return

    shutil.copytree(src, dest_dir, symlinks=True, dirs_exist_ok=True)


def pack_agent_bundle(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    name: str | None = None,
    version: str | None = None,
    entry_bins: Sequence[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Package a host executable or directory into a portable offline SWE-Harbor agent bundle."""
    src_raw = Path(source_path).expanduser()
    src_resolved = src_raw.resolve()
    out = Path(output_dir).expanduser().resolve()
    if (
        out == src_resolved
        or out.is_relative_to(src_resolved)
        or src_resolved.is_relative_to(out)
    ):
        raise TrustedConfigError(
            f"Output directory {out} must not overlap source path {src_resolved}",
            code="overlapping_agent_bundle_paths",
        )

    resolved = resolve_agent_bundle(src_raw)
    if out.exists() or out.is_symlink():
        if not overwrite:
            raise TrustedConfigError(
                f"Output directory already exists: {out} (pass --overwrite to replace)",
                code="agent_bundle_output_exists",
            )
        if out.is_symlink() or not out.is_dir():
            out.unlink()
        else:
            _unlock_dirs_for_removal(out)
            shutil.rmtree(out)

    stage_agent_bundle_for_copy(resolved, out)
    # Re-resolve staged directory (excluding manifest) to record exact portable digest.
    packed = resolve_agent_bundle(out)
    selected_bins = (
        tuple(sorted({_validate_bin_name(b) for b in entry_bins}))
        if entry_bins is not None and len(entry_bins) > 0
        else packed.bin_names
    )
    manifest: dict[str, Any] = {
        "schema": "swe_agent_bundle.v1",
        "name": name or selected_bins[0],
        "version": version or "",
        "bin_names": list(selected_bins),
        "entry_bins": list(selected_bins),
        "entry_count": packed.entry_count,
        "total_bytes": packed.total_bytes,
        "content_sha256": packed.bundle_sha256,
    }
    (out / AGENT_BUNDLE_MANIFEST_NAME).write_bytes(canonical_json_bytes(manifest))
    final = resolve_agent_bundle(out)
    return {
        **manifest,
        "output_dir": str(out),
        "bundle_sha256": final.bundle_sha256,
    }
