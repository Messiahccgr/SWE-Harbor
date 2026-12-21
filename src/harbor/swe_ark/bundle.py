"""Read-only ReleaseBundle v1 verifier, immutable-snapshot loader, and four-mode Git worktree materializer.

Zero runtime dependency on `task_builder` or `dev2task`.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.statement import public_statement
from harbor.swe_harbor.overlay import (
    OverlayPlanCorruptError,
    decode_python_source_strict,
    is_exclusive_verifier_test_path,
    validate_overlay_plan_static_permissions,
)
from harbor.swe_harbor.verifier import strip_pytest_launcher_prefix

_SPOILER_VERDICT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:not\s+affected|unaffected|does\s+not\s+affect|doesn't\s+affect|"
    r"not\s+applicable|does\s+not\s+apply|doesn't\s+apply|"
    r"no\s+backport\s+needed|skip\s+backport|do_not_transplant)\b|"
    r"不受影响|不适用|无需移植|不需要移植|未受影响"
    r")"
)

_ALLOWED_GIT_ADMIN_REL = re.compile(
    r"^(?:"
    r"HEAD|config|index|packed-refs"
    r"|MERGE_HEAD|MERGE_MSG|MERGE_MODE"
    r"|objects/[0-9a-f]{2}/[0-9a-f]{38,62}"
    r"|objects/pack/pack-[0-9a-f]{40,64}\.(?:pack|idx)"
    r"|refs/(?:heads|tags)/[A-Za-z0-9._/-]+"
    r")$"
)

VALID_TASK_KINDS = frozenset({"product", "test_only", "joint", "decision"})
_PYTEST_VALUE_FLAGS_LOADER = frozenset(
    {
        "-k",
        "-m",
        "-c",
        "-o",
        "-p",
        "-W",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--tb",
        "--maxfail",
        "--junitxml",
        "--ignore",
        "--ignore-glob",
        "--deselect",
    }
)


def resolve_or_validate_j3_check_ownership(
    *,
    runtime_plan: dict[str, Any],
    required_checks: list[str],
    required_sides: set[str],
    explicit_ownership: Any = None,
    bid: str = "",
) -> dict[str, dict[str, str]] | None:
    """Resolve and validate frozen per-check `(side, step_id, repo_alias)` ownership for J3 (`R1`).

    Returns `None` ONLY when `runtime_plan` is a single un-sided placeholder step (`len(test_steps) == 1`
    and `"side"` omitted) with no explicit ownership or step `required_checks`. Any multi-step or sided
    J3 `runtime_plan` MUST map every required check unambiguously to `(side, step_id, repo_alias)` and
    cover every side in `required_sides`.
    """
    test_steps = [
        dict(st)
        for st in (runtime_plan.get("steps") or ())
        if isinstance(st, dict) and st.get("phase") != "build"
    ]
    has_any_side = any("side" in st for st in test_steps)
    has_step_reqs = any(bool(st.get("required_checks")) for st in test_steps)
    if (
        not has_any_side
        and len(test_steps) <= 1
        and explicit_ownership is None
        and not has_step_reqs
    ):
        return None

    if not test_steps:
        raise BundleIntegrityError(
            f"J3 binding {bid!r} runtime_plan lacks test steps",
            code="ambiguous_or_missing_j3_check_ownership",
        )

    steps_by_id: dict[str, dict[str, Any]] = {}
    step_repo_by_id: dict[str, str] = {}
    step_targets_by_id: dict[str, list[str]] = {}
    step_has_selector_by_id: dict[str, bool] = {}

    for st in test_steps:
        sid = str(st.get("step_id") or "").strip()
        s_side = str(st.get("side") or "").strip()
        if not sid or sid in steps_by_id or s_side not in required_sides:
            raise BundleIntegrityError(
                f"J3 binding {bid!r} test step {sid!r} requires unique step_id and side in {sorted(required_sides)}",
                code="ambiguous_or_missing_j3_check_ownership",
            )
        raw_cwd = str(st.get("cwd") or "/workspace")
        decl_repo = str(st.get("repo_alias") or "").strip()
        if not decl_repo:
            if raw_cwd.startswith("/companions/"):
                comp_tail = raw_cwd.removeprefix("/companions/").split("/", 1)[0]
                decl_repo = f"companion:{comp_tail}"
            else:
                decl_repo = "primary"
        steps_by_id[sid] = st
        step_repo_by_id[sid] = decl_repo

        argv = [str(a) for a in (st.get("argv") or ())]
        _, tail_argv = strip_pytest_launcher_prefix(argv)
        targets: list[str] = []
        has_sel = False
        idx = 0
        while idx < len(tail_argv):
            tok = tail_argv[idx]
            if tok in ("-k", "-m") or tok.startswith(("-k=", "-m=")):
                has_sel = True
            if tok in _PYTEST_VALUE_FLAGS_LOADER:
                idx += 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            targets.append(tok.lstrip("./"))
            idx += 1
        step_targets_by_id[sid] = targets
        step_has_selector_by_id[sid] = has_sel

    present_sides = {str(st["side"]) for st in steps_by_id.values()}
    if present_sides != required_sides:
        raise BundleIntegrityError(
            f"J3 binding {bid!r} test steps cover sides {sorted(present_sides)} != {sorted(required_sides)}",
            code="ambiguous_or_missing_j3_check_ownership",
        )

    step_declared_map: dict[str, dict[str, str]] = {}
    for sid, st in steps_by_id.items():
        for raw_chk in st.get("required_checks") or ():
            chk = str(raw_chk).strip()
            if not chk or chk in step_declared_map:
                raise BundleIntegrityError(
                    f"J3 binding {bid!r} has duplicate/empty step required_checks {chk!r}",
                    code="ambiguous_or_missing_j3_check_ownership",
                )
            step_declared_map[chk] = {
                "side": str(st["side"]),
                "step_id": sid,
                "repo_alias": step_repo_by_id[sid],
            }

    resolved: dict[str, dict[str, str]] = {}
    if explicit_ownership is not None:
        if not isinstance(explicit_ownership, dict):
            raise BundleIntegrityError(
                f"J3 binding {bid!r} j3_check_ownership must be an object",
                code="ambiguous_or_missing_j3_check_ownership",
            )
        for chk, raw_own in explicit_ownership.items():
            if not isinstance(raw_own, dict):
                raise BundleIntegrityError(
                    f"J3 binding {bid!r} j3_check_ownership[{chk!r}] must be an object",
                    code="ambiguous_or_missing_j3_check_ownership",
                )
            sid = str(raw_own.get("step_id") or "").strip()
            s_side = str(raw_own.get("side") or "").strip()
            r_alias = str(raw_own.get("repo_alias") or "").strip()
            if (
                sid not in steps_by_id
                or s_side != str(steps_by_id[sid]["side"])
                or r_alias != step_repo_by_id[sid]
            ):
                raise BundleIntegrityError(
                    f"J3 binding {bid!r} j3_check_ownership[{chk!r}] mismatches runtime_plan step {sid!r}",
                    code="ambiguous_or_missing_j3_check_ownership",
                )
            resolved[str(chk)] = {
                "side": s_side,
                "step_id": sid,
                "repo_alias": r_alias,
            }
        if step_declared_map and step_declared_map != resolved:
            raise BundleIntegrityError(
                f"J3 binding {bid!r} step required_checks conflicts with j3_check_ownership",
                code="ambiguous_or_missing_j3_check_ownership",
            )
    elif step_declared_map:
        resolved = step_declared_map
    else:
        if any(step_has_selector_by_id.values()):
            raise BundleIntegrityError(
                f"J3 binding {bid!r} runtime_plan uses -k/-m selectors without explicit j3_check_ownership",
                code="ambiguous_or_missing_j3_check_ownership",
            )
        for chk in required_checks:
            chk_norm = chk.lstrip("./")
            chk_file = chk_norm.split("::", 1)[0] if "::" in chk_norm else ""
            matches: list[str] = []
            for sid, t_list in step_targets_by_id.items():
                for t_arg in t_list:
                    t_base = t_arg.split("::", 1)[0]
                    if t_arg == chk_norm or (
                        chk_file
                        and (
                            t_arg == chk_file
                            or (t_base == chk_file and "::" not in t_arg)
                        )
                    ):
                        matches.append(sid)
                        break
            if len(matches) != 1:
                raise BundleIntegrityError(
                    f"J3 binding {bid!r} required check {chk!r} matched {matches} steps (ambiguous or unmapped)",
                    code="ambiguous_or_missing_j3_check_ownership",
                )
            win_sid = matches[0]
            resolved[chk] = {
                "side": str(steps_by_id[win_sid]["side"]),
                "step_id": win_sid,
                "repo_alias": step_repo_by_id[win_sid],
            }

    if set(resolved.keys()) != set(required_checks):
        raise BundleIntegrityError(
            f"J3 binding {bid!r} j3_check_ownership keys {sorted(resolved)} != required_checks {sorted(required_checks)}",
            code="ambiguous_or_missing_j3_check_ownership",
        )
    if required_checks:
        owned_sides = {v["side"] for v in resolved.values()}
        if owned_sides != required_sides:
            raise BundleIntegrityError(
                f"J3 binding {bid!r} required_checks only cover sides {sorted(owned_sides)} != {sorted(required_sides)}",
                code="ambiguous_or_missing_j3_check_ownership",
            )
    return dict(sorted(resolved.items()))


REQUIRED_G2_EVIDENCE_KEYS = frozenset(
    {
        "sha",
        "source_pr",
        "target_pr",
        "state",
        "still_effective",
        "version_is_ancestor",
        "naive_replay_result",
    }
)


def validate_g2_private_skipped_evidence(
    raw_evidence: Any, *, bid: str = ""
) -> set[str]:
    """Validate mandatory 7-field private `g2_skipped_evidence` records (`B13`)."""
    if not isinstance(raw_evidence, list) or not raw_evidence:
        raise BundleIntegrityError(
            f"G2 sync target {bid!r} missing mandatory 7-field g2_skipped_evidence",
            code="g2_missing_private_skipped_evidence",
        )
    shas: set[str] = set()
    for entry in raw_evidence:
        if (
            not isinstance(entry, dict)
            or set(entry.keys()) != REQUIRED_G2_EVIDENCE_KEYS
        ):
            raise BundleIntegrityError(
                f"G2 private skipped evidence on {bid!r} must have exact 7 required fields",
                code="g2_invalid_private_skipped_evidence",
            )
        c_sha = entry.get("sha")
        if not isinstance(c_sha, str) or not re.fullmatch(r"[0-9a-f]{7,64}", c_sha):
            raise BundleIntegrityError(
                f"G2 private skipped evidence has invalid hex sha {c_sha!r}",
                code="g2_invalid_private_skipped_evidence",
            )
        if c_sha in shas:
            raise BundleIntegrityError(
                f"Duplicate SHA {c_sha!r} in G2 private skipped evidence",
                code="g2_duplicate_private_skipped_sha",
            )
        if (
            entry.get("state") not in {"rewritten", "改写形式存在"}
            or entry.get("still_effective") is not True
            or entry.get("version_is_ancestor") is not True
            or entry.get("naive_replay_result")
            not in {"conflict", "duplicate_definition", "duplicate_application"}
        ):
            raise BundleIntegrityError(
                f"Unqualified G2 private skipped commit {c_sha!r} on {bid!r}",
                code="g2_unqualified_skipped_commit",
            )
        shas.add(c_sha)
    return shas


def build_neutral_git_admin(
    files: dict[str, bytes],
    modes: dict[str, str] | None = None,
    *,
    commit_time_iso: str = "2026-01-01T00:00:00Z",
) -> dict[str, bytes]:
    """Build a clean, single-commit detached-HEAD `.git` admin map for E2 continuous handoff workspaces (`B11`)."""
    mode_map = modes or {}
    clean_env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LC_ALL": "C",
        "HOME": "/dev/null",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "SWE-Ark",
        "GIT_AUTHOR_EMAIL": "noreply@swe-ark.local",
        "GIT_COMMITTER_NAME": "SWE-Ark",
        "GIT_COMMITTER_EMAIL": "noreply@swe-ark.local",
        "GIT_AUTHOR_DATE": commit_time_iso,
        "GIT_COMMITTER_DATE": commit_time_iso,
    }
    with tempfile.TemporaryDirectory(prefix="swe_hb_neutral_git_") as tmp:
        ws = Path(tmp) / "repo"
        ws.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "init", "--quiet", "-b", "main"],
            cwd=ws,
            env=clean_env,
            capture_output=True,
            check=True,
        )
        for rel, content in sorted(files.items()):
            norm = validate_safe_bundle_relpath(rel, forbid_git=True)
            fp = ws / norm
            fp.parent.mkdir(parents=True, exist_ok=True)
            m = mode_map.get(rel) or mode_map.get(norm) or "100644"
            if m == "120000":
                os.symlink(content.decode("utf-8", errors="surrogateescape"), fp)
            else:
                fp.write_bytes(content)
                os.chmod(fp, 0o755 if m == "100755" else 0o644)
                os.utime(fp, (0, 0))
        # A fresh index has forgotten which files were already tracked. Stage
        # exactly the supplied snapshot, including paths matched by .gitignore.
        if files:
            subprocess.run(
                [
                    "git",
                    "--literal-pathspecs",
                    "add",
                    "--force",
                    "--pathspec-from-file=-",
                    "--pathspec-file-nul",
                ],
                input=b"".join(path.encode("utf-8") + b"\0" for path in sorted(files)),
                cwd=ws,
                env=clean_env,
                capture_output=True,
                check=True,
            )
        subprocess.run(
            ["git", "commit", "--allow-empty", "-q", "-m", "workspace base"],
            cwd=ws,
            env=clean_env,
            capture_output=True,
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "--detach", "-q", "HEAD"],
            cwd=ws,
            env=clean_env,
            capture_output=True,
            check=True,
        )
        # Write stat-zeroed (inode/mtime-independent) `.git/index` so `git_admin` digest is 100% deterministic across runs!
        (ws / ".git" / "index").unlink(missing_ok=True)
        subprocess.run(
            ["git", "read-tree", "HEAD"],
            cwd=ws,
            env=clean_env,
            capture_output=True,
            check=True,
        )
        heads_dir = ws / ".git" / "refs" / "heads"
        if heads_dir.is_dir():
            shutil.rmtree(heads_dir)
            heads_dir.mkdir(parents=True, exist_ok=True)
        packed = ws / ".git" / "packed-refs"
        if packed.exists():
            packed.unlink()

        git_root = ws / ".git"
        git_admin: dict[str, bytes] = {}
        for p in sorted(git_root.rglob("*")):
            if p.is_file() and not p.is_symlink():
                rel_g = p.relative_to(git_root).as_posix()
                if _ALLOWED_GIT_ADMIN_REL.fullmatch(rel_g):
                    git_admin[rel_g] = p.read_bytes()
        return git_admin


def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise BundleIntegrityError(
                f"Duplicate JSON key in bundle: {k!r}", code="duplicate_json_key"
            )
        out[k] = v
    return out


def _reject_nan(tok: str) -> Any:
    raise BundleIntegrityError(
        f"Non-finite constant in bundle JSON: {tok!r}", code="non_finite_json"
    )


def _parse_finite_float(tok: str) -> float:
    val = float(tok)
    if not math.isfinite(val):
        raise BundleIntegrityError(
            f"Float overflow / non-finite number in bundle JSON: {tok!r}",
            code="non_finite_json",
        )
    return val


def loads_strict_bundle_json(raw: bytes) -> Any:
    if raw.startswith(b"\xef\xbb\xbf"):
        raise BundleIntegrityError(
            "UTF-8 BOM rejected in ReleaseBundle JSON", code="json_bom_rejected"
        )
    try:
        text = raw.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_reject_dups,
            parse_constant=_reject_nan,
            parse_float=_parse_finite_float,
        )
    except BundleIntegrityError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise BundleIntegrityError(
            f"Malformed JSON in ReleaseBundle: {exc}", code="malformed_bundle_json"
        ) from exc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_utc(ts: Any) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise BundleIntegrityError(
            f"Timestamp must be a non-empty ISO-8601 UTC string, got {ts!r}",
            code="invalid_timestamp",
        )
    t = ts.strip()
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(t)
    except ValueError as exc:
        raise BundleIntegrityError(
            f"Malformed ISO-8601 timestamp: {ts!r}", code="invalid_timestamp"
        ) from exc
    if dt.tzinfo is None:
        raise BundleIntegrityError(
            f"Timezone-naive timestamp rejected: {ts!r}",
            code="naive_timestamp_rejected",
        )
    return dt.astimezone(UTC)


def validate_safe_bundle_relpath(relpath: str, *, forbid_git: bool = True) -> str:
    """Validate relative POSIX path without absolute roots, parent traversal, backslashes, or `.git` entries."""
    if (
        not isinstance(relpath, str)
        or not relpath
        or "\x00" in relpath
        or "\\" in relpath
    ):
        raise BundleIntegrityError(
            f"Unsafe relative path: {relpath!r}", code="unsafe_bundle_relpath"
        )
    if relpath.startswith("/") or re.match(r"^[A-Za-z]:", relpath):
        raise BundleIntegrityError(
            f"Absolute or drive path rejected: {relpath!r}",
            code="unsafe_bundle_relpath",
        )
    parts = PurePosixPath(relpath).parts
    if not parts or any(p in {"", ".", ".."} for p in parts):
        raise BundleIntegrityError(
            f"Traversal segment in path rejected: {relpath!r}",
            code="unsafe_bundle_relpath",
        )
    if forbid_git and any(p.casefold() == ".git" for p in parts):
        raise BundleIntegrityError(
            f"'.git' path rejected in workspace/tree map: {relpath!r}",
            code="unsafe_git_relpath",
        )
    norm = "/".join(parts)
    if norm != relpath:
        raise BundleIntegrityError(
            f"Non-canonical relative path rejected: {relpath!r}",
            code="noncanonical_relpath",
        )
    return norm


def validate_in_memory_symlink_graph(symlinks: dict[str, bytes]) -> None:
    """Emulate POSIX symlink component resolution in memory before creating symlinks on disk."""
    targets: dict[str, list[str]] = {}
    for name, raw in symlinks.items():
        validate_safe_bundle_relpath(name, forbid_git=True)
        if not raw or len(raw) > 4095 or raw.startswith(b"/") or b"\x00" in raw:
            raise BundleIntegrityError(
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
                    raise BundleIntegrityError(
                        f"Symlink {name!r} escapes workspace root",
                        code="unsafe_symlink",
                    )
                stack.pop()
                continue
            if part.casefold() == ".git":
                raise BundleIntegrityError(
                    f"Symlink {name!r} points into .git", code="unsafe_symlink"
                )
            linked = targets.get("/".join([*stack, part]))
            if linked is None:
                stack.append(part)
            else:
                hops += 1
                if hops > 40:
                    raise BundleIntegrityError(
                        f"Symlink loop / depth exceeded on {name!r}",
                        code="symlink_depth_exceeded",
                    )
                pending.extendleft(reversed(linked))


def _git_blob_oid(data: bytes, oid_hex_len: int) -> str:
    h = hashlib.new("sha1" if oid_hex_len == 40 else "sha256")
    h.update(f"blob {len(data)}\0".encode("ascii"))
    h.update(data)
    return h.hexdigest()


def materialize_workspace_and_git_view(
    *,
    ws_root: Path,
    files: dict[str, bytes],
    modes: dict[str, str],
    git_admin: dict[str, bytes],
    expected_git_receipt: dict[str, Any] | None = None,
    expected_mode: str | None = None,
) -> None:
    """Validate ALL worktree & `.git` paths in memory BEFORE touching disk, then materialize & audit `.git` closure."""
    norm_files: dict[str, bytes] = {}
    seen_cf: set[str] = set()
    for rel, content in sorted(files.items()):
        norm = validate_safe_bundle_relpath(rel, forbid_git=True)
        if norm != rel:
            raise BundleIntegrityError(
                f"Non-canonical workspace path rejected: {rel!r}",
                code="unsafe_bundle_relpath",
            )
        cf = norm.casefold()
        if cf in seen_cf:
            raise BundleIntegrityError(
                f"Case-insensitive collision in workspace: {norm!r}",
                code="case_collision",
            )
        seen_cf.add(cf)
        norm_files[norm] = content

    norm_modes: dict[str, str] = {}
    for mrel, mval in sorted(modes.items()):
        mnorm = validate_safe_bundle_relpath(mrel, forbid_git=True)
        if (
            mnorm != mrel
            or mnorm not in norm_files
            or mval not in {"100644", "100755", "120000"}
        ):
            raise BundleIntegrityError(
                f"Invalid mode entry {mrel!r}={mval!r}", code="invalid_tree_mode"
            )
        norm_modes[mnorm] = mval
    for norm in norm_files:
        norm_modes.setdefault(norm, "100644")

    ancestors_cf: set[str] = set()
    for norm in norm_files:
        parts = PurePosixPath(norm).parts
        for idx in range(1, len(parts)):
            ancestors_cf.add(PurePosixPath(*parts[:idx]).as_posix().casefold())
    if any(norm.casefold() in ancestors_cf for norm in norm_files):
        raise BundleIntegrityError(
            "File or symlink path conflicts with parent directory of another workspace entry",
            code="path_parent_file_or_symlink_conflict",
        )

    symlinks = {k: norm_files[k] for k in norm_files if norm_modes[k] == "120000"}
    if symlinks:
        validate_in_memory_symlink_graph(symlinks)

    if expected_git_receipt is not None and not git_admin:
        raise BundleIntegrityError(
            "Binding carries private_git_view_receipt but workspace asset lacks .git closure!",
            code="missing_restored_git_view",
        )

    norm_git: dict[str, bytes] = {}
    reserved_git_dirs = {
        "objects",
        "objects/pack",
        "objects/info",
        "refs",
        "refs/heads",
        "refs/tags",
    }
    if git_admin:
        clean_check_env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "LC_ALL": "C",
            "HOME": "/dev/null",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        seen_gcf: set[str] = set()
        for grel, gbytes in sorted(git_admin.items()):
            gnorm = validate_safe_bundle_relpath(grel, forbid_git=False)
            gparts = PurePosixPath(gnorm).parts
            if (
                gnorm != grel
                or any(p.startswith(".") or p.endswith(".lock") for p in gparts)
                or gnorm in reserved_git_dirs
                or not _ALLOWED_GIT_ADMIN_REL.fullmatch(gnorm)
            ):
                raise BundleIntegrityError(
                    f"Unauthorized .git admin entry {grel!r} rejected before any disk write",
                    code="unauthorized_git_admin_entry",
                )
            if gnorm.startswith("refs/"):
                chk_ref = subprocess.run(
                    ["git", "check-ref-format", gnorm],
                    cwd="/",
                    env=clean_check_env,
                    capture_output=True,
                    check=False,
                )
                if chk_ref.returncode != 0:
                    raise BundleIntegrityError(
                        f"Invalid Git ref format {gnorm!r}",
                        code="unauthorized_git_admin_entry",
                    )
            gcf = gnorm.casefold()
            if gcf in seen_gcf:
                raise BundleIntegrityError(
                    f"Case collision in .git admin: {gnorm!r}", code="case_collision"
                )
            seen_gcf.add(gcf)
            norm_git[gnorm] = gbytes

        git_anc_cf: set[str] = set()
        for gnorm in norm_git:
            gparts = PurePosixPath(gnorm).parts
            for idx in range(1, len(gparts)):
                git_anc_cf.add(PurePosixPath(*gparts[:idx]).as_posix().casefold())
        if any(gnorm.casefold() in git_anc_cf for gnorm in norm_git):
            raise BundleIntegrityError(
                "File/parent-directory conflict inside .git admin",
                code="git_admin_parent_file_conflict",
            )

    ws_root.mkdir(parents=True, exist_ok=True)
    for norm, content in sorted(norm_files.items()):
        fp = ws_root / norm
        fp.parent.mkdir(parents=True, exist_ok=True)
        fmode = norm_modes[norm]
        if fmode == "120000":
            os.symlink(content.decode("utf-8", errors="surrogateescape"), fp)
        else:
            fp.write_bytes(content)
            os.chmod(fp, 0o755 if fmode == "100755" else 0o644)

    for rel in symlinks:
        resolved = (ws_root / rel).resolve()
        if not resolved.is_relative_to(ws_root) or resolved.is_relative_to(
            ws_root / ".git"
        ):
            raise BundleIntegrityError(
                f"Workspace symlink escaped root: {rel!r}", code="unsafe_symlink"
            )

    if norm_git:
        git_dir = ws_root / ".git"
        git_dir.mkdir(parents=True, exist_ok=True)
        (git_dir / "objects").mkdir(parents=True, exist_ok=True)
        (git_dir / "refs").mkdir(parents=True, exist_ok=True)
        for gnorm, gbytes in sorted(norm_git.items()):
            gfp = git_dir / gnorm
            gfp.parent.mkdir(parents=True, exist_ok=True)
            gfp.write_bytes(gbytes)
            os.chmod(gfp, 0o444 if gnorm.startswith("objects/") else 0o644)
        clean_env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "LC_ALL": "C",
            "HOME": "/dev/null",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "",
        }
        head_chk = subprocess.run(
            ["git", "--no-replace-objects", "rev-parse", "--verify", "HEAD"],
            cwd=ws_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        tree_chk = subprocess.run(
            ["git", "--no-replace-objects", "rev-parse", "--verify", "HEAD^{tree}"],
            cwd=ws_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if head_chk.returncode != 0 or tree_chk.returncode != 0:
            raise BundleIntegrityError(
                "Restored workspace .git closure failed HEAD/tree verification",
                code="invalid_restored_git_view",
            )
        actual_head = head_chk.stdout.strip()
        actual_tree = tree_chk.stdout.strip()
        oid_len = len(actual_head)

        refs_chk = subprocess.run(
            [
                "git",
                "--no-replace-objects",
                "for-each-ref",
                "--format=%(refname) %(objectname)",
            ],
            cwd=ws_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        actual_refs = dict(
            line.split(" ", 1) for line in refs_chk.stdout.splitlines() if line.strip()
        )
        eff_mode = expected_mode or (
            expected_git_receipt.get("mode")
            if expected_git_receipt is not None
            else None
        )
        if eff_mode == "D" and actual_refs:
            raise BundleIntegrityError(
                f"Mode D blind workspace cannot expose refs: {sorted(actual_refs)}",
                code="blind_extra_refs",
            )
        if eff_mode == "A" and any(not r.startswith("refs/tags/") for r in actual_refs):
            raise BundleIntegrityError(
                f"Mode A workspace cannot expose branch refs: {sorted(actual_refs)}",
                code="mode_a_branch_refs",
            )

        lstree_chk = subprocess.run(
            ["git", "--no-replace-objects", "ls-tree", "-r", "-z", "HEAD"],
            cwd=ws_root,
            env=clean_env,
            capture_output=True,
            check=True,
        )
        committed_entries: dict[str, tuple[str, str]] = {}
        for rec in lstree_chk.stdout.split(b"\0"):
            if not rec:
                continue
            hdr, raw_path = rec.split(b"\t", 1)
            t_mode, _t_kind, t_oid = hdr.decode("ascii").split(" ")
            committed_entries[raw_path.decode("utf-8")] = (t_mode, t_oid)

        lsidx_chk = subprocess.run(
            ["git", "--no-replace-objects", "ls-files", "-s", "-z"],
            cwd=ws_root,
            env=clean_env,
            capture_output=True,
            check=True,
        )
        index_entries: dict[str, tuple[str, str]] = {}
        for rec in lsidx_chk.stdout.split(b"\0"):
            if not rec:
                continue
            hdr, raw_path = rec.split(b"\t", 1)
            i_mode, i_oid, i_stage = hdr.decode("ascii").split(" ")
            if i_stage != "0":
                raise BundleIntegrityError(
                    "Restored .git/index contains unmerged entries",
                    code="unmerged_restored_git_index",
                )
            index_entries[raw_path.decode("utf-8")] = (i_mode, i_oid)

        worktree_entries = {
            p: (modes.get(p, "100644"), _git_blob_oid(norm_files[p], oid_len))
            for p in norm_files
        }
        if worktree_entries != committed_entries:
            raise BundleIntegrityError(
                "Restored worktree files/modes differ from committed HEAD tree (untracked or dirty file rejected)",
                code="untracked_or_dirty_restored_worktree",
            )
        if index_entries != committed_entries:
            raise BundleIntegrityError(
                "Restored .git/index differs from committed HEAD tree",
                code="restored_git_index_mismatch",
            )

        if expected_git_receipt is not None:
            objs_chk = subprocess.run(
                [
                    "git",
                    "--no-replace-objects",
                    "cat-file",
                    "--batch-check=%(objectname)",
                    "--batch-all-objects",
                ],
                cwd=ws_root,
                env=clean_env,
                capture_output=True,
                text=True,
                check=True,
            )
            actual_oids = sorted(
                line.strip() for line in objs_chk.stdout.splitlines() if line.strip()
            )
            actual_obj_digest = sha256_bytes(
                json.dumps(actual_oids, separators=(",", ":")).encode("utf-8")
            )
            if (
                actual_head != expected_git_receipt.get("head_commit_oid")
                or actual_tree != expected_git_receipt.get("tree_oid")
                or actual_refs != (expected_git_receipt.get("refs_snapshot") or {})
                or len(actual_oids) != expected_git_receipt.get("physical_object_count")
                or actual_obj_digest != expected_git_receipt.get("object_set_digest")
            ):
                raise BundleIntegrityError(
                    "Restored .git closure failed private_git_view_receipt audit!",
                    code="git_view_receipt_audit_failed",
                )
        subprocess.run(
            ["git", "--no-replace-objects", "update-index", "--refresh"],
            cwd=ws_root,
            env=clean_env,
            capture_output=True,
            check=False,
        )


_materialize_workspace_and_git_view = materialize_workspace_and_git_view


def derive_graph_identity(
    gdoc: dict[str, Any],
    node_id: str,
) -> tuple[set[str], set[str], Literal["A", "B", "C", "D"], bool, bool]:
    """Derive `(direct_dev, projected_dev, expected_mode, requires_explicit_decision, is_reject_node)` from frozen `final_graph`."""
    nodes = gdoc["nodes"]
    if node_id not in nodes or nodes[node_id].get("role") != "task":
        raise BundleIntegrityError(
            f"Node {node_id!r} is not a task in graph {gdoc.get('graph_id')!r}",
            code="invalid_binding_node",
        )
    nd = nodes[node_id]
    scenario = str(gdoc["scenario"])
    rev_dev: dict[str, set[str]] = {}
    for e in gdoc.get("edges") or []:
        if e.get("edge_kind", "dev") == "dev":
            rev_dev.setdefault(str(e["target"]), set()).add(str(e["source"]))

    direct_dev = set(rev_dev.get(node_id, ()))
    projected_dev: set[str] = set()
    visited: set[str] = set()
    stack = list(direct_dev)
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        # The completion order only contains tasks. In B1 and J2 a shared
        # virtual requirement supplies context to several tasks. Keep its
        # direct edge and project through it to any real task predecessors.
        role = nodes.get(cur, {}).get("role")
        if role == "connector" or (role == "virtual" and scenario in {"B1", "J2"}):
            stack.extend(rev_dev.get(cur, ()))
        else:
            projected_dev.add(cur)

    is_reject_node = bool(
        node_id.startswith("decision:")
        or nd.get("kind") == "decision"
        or nd.get("is_reject")
    )
    has_in_dev = bool(direct_dev) or bool(projected_dev)
    if scenario == "F2" and (is_reject_node or has_in_dev):
        expected_mode: Literal["A", "B", "C", "D"] = "D"
    elif scenario == "G1" and has_in_dev:
        expected_mode = "B"
    elif scenario in {"G2", "F3"} and has_in_dev:
        expected_mode = "C"
    else:
        expected_mode = "A"
    requires_dec = scenario == "F2" and expected_mode == "D"
    return direct_dev, projected_dev, expected_mode, requires_dec, is_reject_node


def _read_regular_file_no_symlink(root: Path, relpath: str) -> bytes:
    norm = validate_safe_bundle_relpath(relpath, forbid_git=False)
    cur = root
    for seg in PurePosixPath(norm).parts:
        cur = cur / seg
        if cur.is_symlink():
            raise BundleIntegrityError(
                f"Symlink component rejected inside bundle: {relpath!r}",
                code="symlink_in_bundle",
            )
    if not cur.exists():
        raise BundleIntegrityError(
            f"Missing declared bundle file: {relpath!r}", code="missing_bundle_file"
        )
    st = cur.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise BundleIntegrityError(
            f"Non-regular file rejected in bundle: {relpath!r}",
            code="non_regular_bundle_file",
        )
    resolved = cur.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise BundleIntegrityError(
            f"Path escapes bundle root: {relpath!r}", code="bundle_path_escape"
        )
    return cur.read_bytes()


def decode_tree_asset_full(
    doc: Any,
) -> tuple[dict[str, bytes], dict[str, str], dict[str, bytes]]:
    """Decode `b64_tree.v1` returning `(files, modes, git_admin)` while validating paths, hashes, and symlink closures."""
    if not isinstance(doc, dict):
        raise BundleIntegrityError(
            "Tree asset must be a JSON object", code="invalid_tree_asset"
        )
    files: dict[str, bytes] = {}
    modes: dict[str, str] = {}
    git_admin: dict[str, bytes] = {}
    if doc.get("format") == "b64_tree.v1" and isinstance(doc.get("entries"), dict):
        for rel, entry in sorted(doc["entries"].items()):
            norm = validate_safe_bundle_relpath(rel, forbid_git=True)
            if not isinstance(entry, dict) or "b64" not in entry:
                raise BundleIntegrityError(
                    f"Malformed b64_tree.v1 entry on {norm!r}",
                    code="invalid_tree_entry",
                )
            raw = base64.b64decode(str(entry["b64"]).encode("ascii"), validate=True)
            if "sha256" in entry and sha256_bytes(raw) != entry["sha256"]:
                raise BundleIntegrityError(
                    f"Tree entry SHA-256 mismatch on {norm!r}",
                    code="tree_entry_corrupt",
                )
            mode = str(entry.get("mode") or "100644")
            if mode not in {"100644", "100755", "120000"}:
                raise BundleIntegrityError(
                    f"Unsupported tree entry mode {mode!r} on {norm!r}",
                    code="invalid_tree_mode",
                )
            files[norm] = raw
            modes[norm] = mode
        symlinks = {k: files[k] for k, m in modes.items() if m == "120000"}
        if symlinks:
            validate_in_memory_symlink_graph(symlinks)
        if isinstance(doc.get("git_admin"), dict):
            for grel, gentry in sorted(doc["git_admin"].items()):
                gnorm = validate_safe_bundle_relpath(grel, forbid_git=False)
                if PurePosixPath(gnorm).parts[0] in {"hooks", "logs"}:
                    raise BundleIntegrityError(
                        f"Forbidden .git subpath in bundle: {gnorm!r}",
                        code="forbidden_git_admin_subpath",
                    )
                if not isinstance(gentry, dict) or "b64" not in gentry:
                    raise BundleIntegrityError(
                        f"Malformed git_admin entry on {gnorm!r}",
                        code="invalid_git_admin_entry",
                    )
                graw = base64.b64decode(
                    str(gentry["b64"]).encode("ascii"), validate=True
                )
                if "sha256" in gentry and sha256_bytes(graw) != gentry["sha256"]:
                    raise BundleIntegrityError(
                        f"git_admin SHA-256 mismatch on {gnorm!r}",
                        code="git_admin_corrupt",
                    )
                git_admin[gnorm] = graw
        return files, modes, git_admin

    for rel, text in sorted(doc.items()):
        norm = validate_safe_bundle_relpath(rel, forbid_git=True)
        if not isinstance(text, str):
            raise BundleIntegrityError(
                f"Legacy tree asset value must be string on {norm!r}",
                code="invalid_tree_entry",
            )
        files[norm] = text.encode("utf-8")
        modes[norm] = "100644"
    return files, modes, git_admin


def decode_tree_asset(doc: Any) -> tuple[dict[str, bytes], dict[str, str]]:
    files, modes, _ = decode_tree_asset_full(doc)
    return files, modes


def _compute_upward_dev_closure(graph: dict[str, Any], target_nid: str) -> set[str]:
    rev_dev: dict[str, set[str]] = {}
    for e in graph.get("edges") or []:
        if e.get("edge_kind", "dev") == "dev":
            rev_dev.setdefault(str(e["target"]), set()).add(str(e["source"]))
    visited: set[str] = set()
    stack = list(rev_dev.get(target_nid, ()))
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        stack.extend(rev_dev.get(cur, ()))
    return visited


@dataclass(frozen=True)
class LoadedReleaseBundle:
    root: Path
    manifest: dict[str, Any]
    graphs: dict[str, dict[str, Any]]
    orders: dict[str, tuple[str, ...]]
    bindings_by_id: dict[str, dict[str, Any]]
    bindings_by_graph: dict[str, tuple[dict[str, Any], ...]]
    root_verified: bool = False
    _checksums: dict[str, str] = field(default_factory=dict, repr=False)
    _frozen_bytes: dict[str, bytes] = field(default_factory=dict, repr=False)

    @property
    def release_sha256(self) -> str:
        return self._checksums["control/release.json"]

    def read_verified_bytes(self, relpath: str) -> bytes:
        norm = validate_safe_bundle_relpath(relpath, forbid_git=False)
        expected_sha = self._checksums.get(norm)
        if expected_sha is None:
            raise BundleIntegrityError(
                f"Undeclared bundle file read rejected: {relpath!r}",
                code="undeclared_bundle_read",
            )
        disk_bytes = _read_regular_file_no_symlink(self.root, norm)
        if sha256_bytes(disk_bytes) != expected_sha:
            raise BundleIntegrityError(
                f"Post-load bundle file tamper detected on {norm!r}",
                code="bundle_file_mutated_after_load",
            )
        frozen = self._frozen_bytes.get(norm)
        if frozen is not None and disk_bytes != frozen:
            raise BundleIntegrityError(
                f"Snapshot mismatch on {norm!r}", code="bundle_snapshot_mismatch"
            )
        return disk_bytes

    def read_verified_json(self, relpath: str) -> Any:
        return loads_strict_bundle_json(self.read_verified_bytes(relpath))

    def load_initial_workspace_full(
        self, binding: dict[str, Any]
    ) -> tuple[dict[str, bytes], dict[str, str], dict[str, bytes]]:
        ws_ptr = binding["workspace_ref"]
        raw = self.read_verified_bytes(ws_ptr["path"])
        if sha256_bytes(raw) != ws_ptr["sha256"]:
            raise BundleIntegrityError(
                "Workspace asset SHA-256 mismatch", code="workspace_digest_mismatch"
            )
        return decode_tree_asset_full(loads_strict_bundle_json(raw))

    def load_initial_workspace_with_modes(
        self, binding: dict[str, Any]
    ) -> tuple[dict[str, bytes], dict[str, str]]:
        files, modes, _ = self.load_initial_workspace_full(binding)
        return files, modes

    def load_initial_workspace(self, binding: dict[str, Any]) -> dict[str, bytes]:
        files, _, _ = self.load_initial_workspace_full(binding)
        return files

    def load_companion_trees_with_modes(
        self, binding: dict[str, Any]
    ) -> tuple[dict[str, dict[str, bytes]], dict[str, dict[str, str]]]:
        alias = str(binding["trial_alias"])
        ws_man = self.read_verified_json(f"public/{alias}/workspace_manifest.json")
        out_files: dict[str, dict[str, bytes]] = {}
        out_modes: dict[str, dict[str, str]] = {}
        for comp in ws_man.get("readonly_companions") or []:
            c_alias = validate_safe_bundle_relpath(str(comp["alias"]), forbid_git=True)
            if "/" in c_alias:
                raise BundleIntegrityError(
                    f"Invalid companion alias {c_alias!r}",
                    code="invalid_companion_alias",
                )
            asset_path = comp.get("asset_path")
            if not asset_path or c_alias == "primary" or c_alias in out_files:
                raise BundleIntegrityError(
                    f"Missing or duplicate readonly companion asset {c_alias!r}",
                    code="invalid_companion_asset",
                )
            raw = self.read_verified_bytes(str(asset_path))
            if sha256_bytes(raw) != comp["tree_digest"]:
                raise BundleIntegrityError(
                    f"Companion tree digest mismatch on {c_alias}",
                    code="companion_digest_mismatch",
                )
            c_files, c_modes = decode_tree_asset(loads_strict_bundle_json(raw))
            out_files[c_alias] = c_files
            out_modes[c_alias] = c_modes
        return out_files, out_modes

    def load_companion_trees(
        self, binding: dict[str, Any]
    ) -> dict[str, dict[str, bytes]]:
        files_by_alias, _ = self.load_companion_trees_with_modes(binding)
        return files_by_alias

    def load_writable_companion_trees_with_modes(
        self, binding: dict[str, Any]
    ) -> tuple[dict[str, dict[str, bytes]], dict[str, dict[str, str]]]:
        """Load trusted starting trees and modes for secondary writable repositories (`M2`, `B14`)."""
        alias = str(binding["trial_alias"])
        ws_man = self.read_verified_json(f"public/{alias}/workspace_manifest.json")
        out_files: dict[str, dict[str, bytes]] = {}
        out_modes: dict[str, dict[str, str]] = {}
        for comp in ws_man.get("writable_companions") or []:
            c_alias = validate_safe_bundle_relpath(str(comp["alias"]), forbid_git=True)
            if "/" in c_alias:
                raise BundleIntegrityError(
                    f"Invalid writable companion alias {c_alias!r}",
                    code="invalid_companion_alias",
                )
            asset_path = comp.get("asset_path")
            if not asset_path:
                raise BundleIntegrityError(
                    f"Writable companion {c_alias!r} missing asset_path",
                    code="missing_dual_write_start_tree",
                )
            raw = self.read_verified_bytes(str(asset_path))
            if sha256_bytes(raw) != comp["tree_digest"]:
                raise BundleIntegrityError(
                    f"Writable companion tree digest mismatch on {c_alias}",
                    code="companion_digest_mismatch",
                )
            c_files, c_modes = decode_tree_asset(loads_strict_bundle_json(raw))
            out_files[c_alias] = c_files
            out_modes[c_alias] = c_modes
        return out_files, out_modes

    def load_screened_materials(self, binding: dict[str, Any]) -> tuple[str, ...]:
        """Re-verify temporal cutoffs & dev-vs-annotation eligibility."""
        mat_ptr = binding["materials_ref"]
        raw = self.read_verified_bytes(mat_ptr["path"])
        if sha256_bytes(raw) != mat_ptr["sha256"]:
            raise BundleIntegrityError(
                "Materials SHA-256 mismatch", code="materials_digest_mismatch"
            )
        doc = loads_strict_bundle_json(raw)
        graph = self.graphs[binding["graph_id"]]
        nodes = graph["nodes"]
        target_nid = str(binding["node_id"])
        target_time = parse_utc(binding["task_time"])
        scenario = str(graph["scenario"])
        _, _, expected_mode, _, _ = derive_graph_identity(graph, target_nid)
        is_blind = expected_mode == "D" or (scenario == "G2" and expected_mode == "C")

        dev_closure = _compute_upward_dev_closure(graph, target_nid)
        if scenario in {"B1", "J2"}:
            order_list = [str(x) for x in graph.get("order") or []]
            if target_nid in order_list:
                dev_closure.update(order_list[: order_list.index(target_nid)])
        direct_non_dev = {
            str(e["source"])
            for e in graph.get("edges") or []
            if str(e["target"]) == target_nid and e.get("edge_kind", "dev") != "dev"
        }

        out_texts: list[str] = []
        for item in doc.get("items") or []:
            src_nid = item.get("node_id")
            if not src_nid or src_nid == target_nid or src_nid not in nodes:
                continue
            if item.get("decision_evidence"):
                continue
            src_node = nodes[src_nid]
            src_role = src_node.get("role")
            avail_raw = (
                src_node.get("merged_at")
                or src_node.get("available_at")
                or src_node.get("decision_at")
                or src_node.get("committed_at")
            )
            src_avail = parse_utc(avail_raw) if avail_raw else None

            if src_nid in dev_closure:
                if src_role == "virtual" and scenario in {"B1", "J2"}:
                    end_dt = target_time
                elif src_avail is not None:
                    end_dt = max(target_time, src_avail)
                elif src_role == "task":
                    end_dt = target_time
                else:
                    continue
            elif src_nid in direct_non_dev:
                if src_role != "task" and (
                    src_avail is None or src_avail >= target_time
                ):
                    continue
                end_dt = target_time
            else:
                continue

            c_raw = item.get("created_at")
            if not c_raw or parse_utc(c_raw) >= end_dt:
                continue
            e_raw = item.get("last_edited_at")
            if e_raw and parse_utc(e_raw) >= end_dt:
                continue
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            if is_blind and _SPOILER_VERDICT_RE.search(txt):
                continue
            out_texts.append(txt)
        return tuple(out_texts)


def _audit_binding_and_task_spec(
    *,
    brow: dict[str, Any],
    gdoc: dict[str, Any],
    checksums: dict[str, str],
    frozen_bytes: dict[str, bytes],
) -> None:
    """Reject malformed, empty-R, label-leaking, or graph-contradicting bindings/task specs at bundle load time."""
    bid = str(brow["binding_id"])
    node_id = str(brow["node_id"])
    scenario = str(gdoc["scenario"])
    if str(brow.get("scenario")) != scenario:
        raise BundleIntegrityError(
            f"Binding {bid!r} scenario {brow.get('scenario')!r} != graph scenario {scenario!r}",
            code="binding_scenario_mismatch",
        )
    direct_dev, projected_dev, expected_mode, expected_dec, is_reject_node = (
        derive_graph_identity(gdoc, node_id)
    )
    declared_dev = {str(x) for x in (brow.get("dev_predecessors") or [])}
    if (direct_dev or projected_dev) and declared_dev not in (
        direct_dev,
        projected_dev,
        direct_dev | projected_dev,
    ):
        raise BundleIntegrityError(
            f"Binding {bid!r} dev_predecessors {sorted(declared_dev)} disagrees with frozen graph dev edges {sorted(direct_dev)}",
            code="binding_dev_predecessors_mismatch",
        )
    if not direct_dev and not projected_dev and declared_dev:
        raise BundleIntegrityError(
            f"Spurious dev_predecessors on {bid!r}", code="spurious_dev_predecessors"
        )
    if brow.get("git_view_mode") != expected_mode:
        raise BundleIntegrityError(
            f"Binding {bid!r} git_view_mode {brow.get('git_view_mode')!r} != graph-derived mode {expected_mode!r}",
            code="binding_git_view_mode_mismatch",
        )

    alias = validate_safe_bundle_relpath(str(brow["trial_alias"]), forbid_git=True)
    if "/" in alias:
        raise BundleIntegrityError(
            f"Invalid trial_alias {alias!r}", code="invalid_trial_alias"
        )

    if (
        scenario == "J2"
        and (direct_dev or projected_dev)
        and not any(
            frozen_bytes[path]
            for path in checksums
            if path.startswith(f"public/{alias}/inputs/")
        )
    ):
        raise BundleIntegrityError(
            f"Missing the original J2 specification on {bid!r}", code="missing_j2_spec"
        )

    for ptr_field in ("workspace_ref", "materials_ref", "spec_ref", "plan_ref"):
        ptr = brow.get(ptr_field)
        if (
            not isinstance(ptr, dict)
            or ptr.get("path") not in checksums
            or checksums[ptr["path"]] != ptr.get("sha256")
        ):
            raise BundleIntegrityError(
                f"Invalid or unverified {ptr_field} on binding {bid!r}",
                code="unverified_binding_ref",
            )

    for req_pub in (
        f"public/{alias}/instruction.md",
        f"public/{alias}/workspace_manifest.json",
        f"public/{alias}/submission_schema.json",
    ):
        if req_pub not in checksums:
            raise BundleIntegrityError(
                f"Missing required public file {req_pub!r}",
                code="missing_public_trial_file",
            )

    pub_ws_man = loads_strict_bundle_json(
        frozen_bytes[f"public/{alias}/workspace_manifest.json"]
    )
    if "public_scope" in pub_ws_man:
        prefix = f"public/{alias}/inputs/"
        public_statement(
            frozen_bytes[f"public/{alias}/instruction.md"].decode("utf-8"),
            pub_ws_man,
            tuple(
                path.removeprefix(prefix)
                for path in checksums
                if path.startswith(prefix)
            ),
        )
    pub_receipt = pub_ws_man.get("git_view_receipt") or {}
    if not isinstance(pub_receipt, dict) or not set(pub_receipt).issubset(
        {"mode", "structural_fingerprint"}
    ):
        raise BundleIntegrityError(
            f"Public git_view_receipt on {bid!r} contains non-whitelisted private fields: {sorted(set(pub_receipt))}",
            code="public_git_receipt_leakage",
        )
    if pub_receipt.get("mode") != expected_mode:
        raise BundleIntegrityError(
            f"Public git_view_receipt mode mismatch on {bid!r}",
            code="public_git_receipt_mismatch",
        )

    # Enforce J3 separation: readonly_companions must never collide with writable_roots (§5 line 62)
    w_roots = {
        str(x).rstrip("/") for x in (pub_ws_man.get("writable_roots") or ["/workspace"])
    }
    ro_mounts = {
        str(c.get("mount_path") or "").rstrip("/")
        for c in (pub_ws_man.get("readonly_companions") or [])
    }
    if w_roots & ro_mounts:
        raise BundleIntegrityError(
            f"Binding {bid!r} grants write permission to readonly_companions: {sorted(w_roots & ro_mounts)}",
            code="readonly_companion_writable_collision",
        )

    sub_schema = loads_strict_bundle_json(
        frozen_bytes[f"public/{alias}/submission_schema.json"]
    )
    if bool(sub_schema.get("requires_explicit_decision")) != expected_dec:
        raise BundleIntegrityError(
            f"submission_schema.requires_explicit_decision on {bid!r} != graph-derived {expected_dec}",
            code="submission_decision_protocol_mismatch",
        )
    if expected_dec and list(sub_schema.get("decision_options") or []) != [
        "transplant",
        "do_not_transplant",
    ]:
        raise BundleIntegrityError(
            f"Invalid F2 decision_options on {bid!r}",
            code="invalid_f2_decision_options",
        )

    task_spec = loads_strict_bundle_json(frozen_bytes[brow["spec_ref"]["path"]])
    runtime_plan = loads_strict_bundle_json(frozen_bytes[brow["plan_ref"]["path"]])
    if task_spec.get("task_id") != brow.get("task_id") or task_spec.get(
        "task_version"
    ) != brow.get("task_version"):
        raise BundleIntegrityError(
            f"task_spec identity mismatch on {bid!r}",
            code="task_spec_identity_mismatch",
        )
    if task_spec.get("task_kind") != brow.get("task_kind"):
        raise BundleIntegrityError(
            f"task_kind mismatch between binding and task_spec on {bid!r}",
            code="task_kind_mismatch",
        )
    if not (runtime_plan.get("steps") or []):
        raise BundleIntegrityError(
            f"Empty runtime_plan steps on {bid!r}", code="empty_runtime_steps"
        )

    tkind = str(task_spec["task_kind"])
    if tkind not in VALID_TASK_KINDS:
        raise BundleIntegrityError(
            f"Unsupported task_kind {tkind!r} on {bid!r}",
            code="invalid_task_kind",
        )
    f2p = list(task_spec.get("f2p") or [])
    p2p = list(task_spec.get("p2p") or [])
    n2p = list(task_spec.get("n2p") or [])
    req_chks = list(task_spec.get("required_checks") or [])
    for grp_name, grp_list in (
        ("f2p", f2p),
        ("p2p", p2p),
        ("n2p", n2p),
        ("required_checks", req_chks),
    ):
        if len(grp_list) != len(set(grp_list)) or any(
            not isinstance(c, str) or not c.strip() for c in grp_list
        ):
            raise BundleIntegrityError(
                f"Duplicate or empty check ID in {grp_name} for {bid!r}",
                code="invalid_check_id_list",
            )
    if set(f2p) & set(p2p) or set(f2p) & set(n2p) or set(p2p) & set(n2p):
        raise BundleIntegrityError(
            f"Non-disjoint f2p/p2p/n2p in task_spec for {bid!r}",
            code="overlapping_check_sets",
        )
    union_fpn = set(f2p) | set(p2p) | set(n2p)
    if "required_checks" in task_spec and not (union_fpn <= set(req_chks)):
        raise BundleIntegrityError(
            f"task_spec.required_checks {sorted(req_chks)} omits f2p/p2p/n2p items {sorted(union_fpn - set(req_chks))} on {bid!r}",
            code="inconsistent_required_checks",
        )

    muts = list(task_spec.get("wrong_impl_mutants") or [])
    witness_rel = task_spec.get("witness_patch_path")
    if witness_rel is not None and witness_rel not in checksums:
        raise BundleIntegrityError(
            f"Undeclared witness_patch_path on {bid!r}", code="missing_witness_asset"
        )
    ws_doc_for_ov = loads_strict_bundle_json(
        frozen_bytes[brow["workspace_ref"]["path"]]
    )
    ws_files_for_ov, ws_modes_for_ov, _ = decode_tree_asset_full(ws_doc_for_ov)
    whole_ov_paths_b: set[str] = set()
    whole_prot_b: set[str] = {str(p) for p in (pub_ws_man.get("protected_paths") or ())}
    overlay_rel = task_spec.get("overlay_plan_path")
    if overlay_rel is not None:
        if overlay_rel not in checksums or overlay_rel not in frozen_bytes:
            raise BundleIntegrityError(
                f"Undeclared overlay_plan_path on {bid!r}",
                code="missing_overlay_plan_asset",
            )
        ov_doc = loads_strict_bundle_json(frozen_bytes[str(overlay_rel)])

        def _read_frozen_ov_payload(rel_p: str) -> bytes:
            norm_ov_p = validate_safe_bundle_relpath(str(rel_p), forbid_git=True)
            if norm_ov_p not in checksums or norm_ov_p not in frozen_bytes:
                raise OverlayPlanCorruptError(
                    f"Undeclared overlay payload_path {norm_ov_p!r}",
                    code="missing_overlay_payload",
                )
            return frozen_bytes[norm_ov_p]

        try:
            validate_overlay_plan_static_permissions(
                ov_doc,
                payload_reader=_read_frozen_ov_payload,
                reference_tree=ws_files_for_ov,
                strict_python_encoding=True,
            )
        except OverlayPlanCorruptError as exc:
            raise BundleIntegrityError(str(exc), code=exc.code) from exc
        for raw_ov_op in ov_doc.get("ops") or ():
            if isinstance(raw_ov_op, dict) and raw_ov_op.get("op") in {
                "file_put",
                "file_delete",
            }:
                op_p = str(raw_ov_op.get("path") or "")
                whole_ov_paths_b.add(op_p)
                if raw_ov_op.get("op") == "file_put" and op_p.lower().endswith(".py"):
                    fp_bytes = (
                        str(raw_ov_op["payload_inline"]).encode("utf-8")
                        if raw_ov_op.get("payload_inline") is not None
                        else (
                            _read_frozen_ov_payload(str(raw_ov_op["payload_ref"]))
                            if raw_ov_op.get("payload_ref") is not None
                            else b""
                        )
                    )
                    ok_fp_enc, _ = decode_python_source_strict(fp_bytes)
                    if not ok_fp_enc:
                        raise BundleIntegrityError(
                            f"Frozen overlay file_put Python test {op_p!r} on {bid!r} has invalid Python encoding",
                            code="corrupt_verifier_test_syntax",
                        )
        whole_prot_b.update(
            str(a.get("path") or "")
            for a in (ov_doc.get("protected_anchors") or ())
            if isinstance(a, dict) and a.get("kind") == "whole_file"
        )
    for rel_b, raw_b in sorted(ws_files_for_ov.items()):
        if rel_b in whole_ov_paths_b or ws_modes_for_ov.get(rel_b) == "120000":
            continue
        if rel_b.lower().endswith(".py") and (
            rel_b in whole_prot_b
            or (
                tkind in {"product", "decision"}
                and is_exclusive_verifier_test_path(rel_b)
            )
        ):
            ok_tb_enc, _ = decode_python_source_strict(raw_b)
            if not ok_tb_enc:
                raise BundleIntegrityError(
                    f"Frozen protected Python test {rel_b!r} on {bid!r} has invalid Python encoding",
                    code="corrupt_verifier_test_syntax",
                )
    for m in muts:
        if m.get("patch_path") not in checksums or not (m.get("target_checks") or []):
            raise BundleIntegrityError(
                f"Invalid wrong_impl_mutant spec on {bid!r}", code="invalid_mutant_spec"
            )

    if tkind == "product" and not (f2p or n2p):
        raise BundleIntegrityError(
            f"Product task on {bid!r} has empty f2p and empty n2p",
            code="empty_required_checks",
        )
    if tkind == "test_only" and (f2p or n2p or not witness_rel or not muts):
        raise BundleIntegrityError(
            f"test_only task on {bid!r} lacks witness/mutants or has product checks",
            code="invalid_test_only_spec",
        )
    if tkind == "joint" and (not (f2p or n2p) or not witness_rel or not muts):
        raise BundleIntegrityError(
            f"joint task on {bid!r} lacks product checks or witness/mutants",
            code="invalid_joint_spec",
        )
    if tkind == "decision" and (not p2p or f2p or n2p):
        raise BundleIntegrityError(
            f"decision task on {bid!r} requires non-empty p2p and empty f2p/n2p",
            code="invalid_decision_spec",
        )

    b_ov = (task_spec.get("binding_overrides") or {}).get(bid) or {}
    if bool(b_ov.get("f2_is_refusal")) != is_reject_node:
        raise BundleIntegrityError(
            f"f2_is_refusal mismatch with graph node on {bid!r}",
            code="f2_refusal_flag_mismatch",
        )

    if scenario == "F2" and expected_mode == "D":
        if len(projected_dev) != 1:
            raise BundleIntegrityError(
                f"F2 target {bid!r} lacks unique mainline dev predecessor",
                code="invalid_f2_predecessors",
            )
        if is_reject_node:
            ref_path = b_ov.get("f2_source_non_test_diff_path")
            if (
                tkind != "decision"
                or not ref_path
                or ref_path not in checksums
                or int(b_ov.get("f2_source_lines_a") or 0) < 1
                or not p2p
            ):
                raise BundleIntegrityError(
                    f"F2 refusal target {bid!r} missing source diff or p2p",
                    code="invalid_f2_refusal_spec",
                )
        elif tkind != "product" or not f2p:
            raise BundleIntegrityError(
                f"F2 positive target {bid!r} missing real non-empty f2p",
                code="invalid_f2_positive_spec",
            )

    if scenario == "G2" and expected_mode == "C":
        skips = list(b_ov.get("g2_skipped_diffs") or [])
        if not f2p or not skips:
            raise BundleIntegrityError(
                f"G2 sync target {bid!r} missing real f2p or g2_skipped_diffs",
                code="invalid_g2_sync_spec",
            )
        seen_skip_shas: set[str] = set()
        for sk in skips:
            c_sha = str(sk.get("commit_sha") or "")
            if (
                not re.fullmatch(r"[0-9a-f]{7,64}", c_sha)
                or c_sha in seen_skip_shas
                or sk.get("diff_path") not in checksums
                or int(sk.get("lines_a") or 0) < 1
            ):
                raise BundleIntegrityError(
                    f"G2 skipped diff asset invalid on {bid!r}",
                    code="invalid_g2_skipped_asset",
                )
            seen_skip_shas.add(c_sha)
        eval_doc = gdoc.get("eval")
        if (
            not isinstance(eval_doc, dict)
            or "skipped_commits" not in eval_doc
            or eval_doc["skipped_commits"] is None
        ):
            raise BundleIntegrityError(
                f"G2 graph missing frozen eval.skipped_commits on {bid!r}",
                code="g2_missing_frozen_skipped_commits",
            )
        eval_skips = eval_doc["skipped_commits"]
        if not isinstance(eval_skips, list):
            raise BundleIntegrityError(
                "G2 eval.skipped_commits must be a list",
                code="g2_invalid_frozen_skipped_commits",
            )
        if not eval_skips:
            raise BundleIntegrityError(
                "G2 eval.skipped_commits cannot be empty",
                code="g2_empty_frozen_skipped_commits",
            )
        expected_skip_shas: set[str] = set()
        allowed_g2_keys = {
            "sha",
            "source_pr",
            "target_pr",
            "state",
            "still_effective",
            "version_is_ancestor",
            "naive_replay_result",
        }
        for entry in eval_skips:
            if isinstance(entry, str):
                e_sha = entry
            elif (
                isinstance(entry, dict)
                and isinstance(entry.get("sha"), str)
                and set(entry.keys()) <= allowed_g2_keys
            ):
                if (
                    entry.get("state") not in {"rewritten", "改写形式存在"}
                    or entry.get("still_effective") is not True
                    or entry.get("version_is_ancestor") is not True
                    or entry.get("naive_replay_result")
                    not in {"conflict", "duplicate_definition", "duplicate_application"}
                ):
                    raise BundleIntegrityError(
                        f"Unqualified G2 skipped_commits entry {entry!r}",
                        code="g2_unqualified_skipped_commit",
                    )
                e_sha = entry["sha"]
            else:
                raise BundleIntegrityError(
                    f"Invalid G2 skipped_commits entry {entry!r}",
                    code="g2_invalid_frozen_skipped_commits",
                )
            if not re.fullmatch(r"[0-9a-f]{7,64}", e_sha):
                raise BundleIntegrityError(
                    f"Invalid hex SHA in G2 skipped_commits: {e_sha!r}",
                    code="g2_invalid_frozen_skipped_commits",
                )
            if e_sha in expected_skip_shas:
                raise BundleIntegrityError(
                    f"Duplicate SHA in G2 skipped_commits: {e_sha!r}",
                    code="g2_duplicate_frozen_skipped_sha",
                )
            expected_skip_shas.add(e_sha)
        if seen_skip_shas != expected_skip_shas:
            raise BundleIntegrityError(
                f"G2 skipped_diffs SHAs {sorted(seen_skip_shas)} != frozen graph eval.skipped_commits {sorted(expected_skip_shas)}",
                code="g2_skipped_set_mismatch",
            )
        priv_evidence_shas = validate_g2_private_skipped_evidence(
            b_ov.get("g2_skipped_evidence"), bid=bid
        )
        if priv_evidence_shas != expected_skip_shas:
            raise BundleIntegrityError(
                f"G2 private g2_skipped_evidence SHAs {sorted(priv_evidence_shas)} != frozen skipped_commits {sorted(expected_skip_shas)}",
                code="g2_skipped_set_mismatch",
            )
        range_sets: list[set[str]] = []
        priv_rec = b_ov.get("private_git_view_receipt")
        if (
            isinstance(priv_rec, dict)
            and priv_rec.get("g2_verified_range_commits") is not None
        ):
            r_list = priv_rec["g2_verified_range_commits"]
            if (
                not isinstance(r_list, list)
                or not r_list
                or any(not re.fullmatch(r"[0-9a-f]{7,64}", str(x)) for x in r_list)
            ):
                raise BundleIntegrityError(
                    "G2 private_git_view_receipt has invalid g2_verified_range_commits",
                    code="g2_missing_verified_range_commits",
                )
            range_sets.append({str(x) for x in r_list})
        sync_scope = eval_doc.get("sync_scope")
        if isinstance(sync_scope, dict) and sync_scope.get("range_commits") is not None:
            sc_list = sync_scope["range_commits"]
            if (
                not isinstance(sc_list, list)
                or not sc_list
                or any(not re.fullmatch(r"[0-9a-f]{7,64}", str(x)) for x in sc_list)
            ):
                raise BundleIntegrityError(
                    "G2 sync_scope.range_commits invalid", code="g2_invalid_sync_range"
                )
            range_sets.append({str(x) for x in sc_list})
        for edge in gdoc.get("edges") or []:
            if (
                edge.get("edge_kind", "dev") == "dev"
                and str(edge.get("target")) == node_id
            ):
                for ev in edge.get("code_evidence") or []:
                    if isinstance(ev, dict) and ev.get("range_commits") is not None:
                        ev_list = ev["range_commits"]
                        if (
                            not isinstance(ev_list, list)
                            or not ev_list
                            or any(
                                not re.fullmatch(r"[0-9a-f]{7,64}", str(x))
                                for x in ev_list
                            )
                        ):
                            raise BundleIntegrityError(
                                "G2 edge range_commits invalid",
                                code="g2_invalid_sync_range",
                            )
                        range_sets.append({str(x) for x in ev_list})
        if not range_sets:
            raise BundleIntegrityError(
                f"G2 target {bid!r} lacks verified closed sync interval evidence",
                code="g2_missing_closed_sync_interval",
            )
        first_r = range_sets[0]
        if any(rs != first_r for rs in range_sets[1:]):
            raise BundleIntegrityError(
                "Conflicting G2 closed sync interval commit sets",
                code="g2_inconsistent_sync_range",
            )
        if not (expected_skip_shas <= first_r):
            raise BundleIntegrityError(
                "G2 skipped_commits fall outside verified closed sync interval",
                code="g2_skipped_sha_outside_sync_range",
            )

    if scenario == "J3":
        sides: set[str] = {str(s) for s in (b_ov.get("j3_required_sides") or ())}
        if sides != {"upstream", "downstream"}:
            raise BundleIntegrityError(
                f"J3 binding {bid!r} missing j3_required_sides=['upstream', 'downstream']",
                code="invalid_j3_sides_spec",
            )
        all_j3_req = list(dict.fromkeys([*f2p, *n2p, *p2p, *req_chks]))
        resolve_or_validate_j3_check_ownership(
            runtime_plan=runtime_plan,
            required_checks=all_j3_req,
            required_sides=sides,
            explicit_ownership=b_ov.get("j3_check_ownership"),
            bid=bid,
        )


def load_release_bundle(
    bundle_dir: Path,
    *,
    expected_release_sha256: str | None = None,
) -> LoadedReleaseBundle:
    """Verify external root commitment, all asset SHA-256s, graph-derived scenario rules, task specs, and orders."""
    if bundle_dir.is_symlink() or not bundle_dir.is_dir():
        raise BundleIntegrityError(
            f"Invalid or symlinked bundle root: {bundle_dir}",
            code="invalid_bundle_root",
        )
    root = bundle_dir.resolve(strict=True)

    checksums_bytes = _read_regular_file_no_symlink(root, "audit/checksums.json")
    raw_checksums = loads_strict_bundle_json(checksums_bytes)
    if (
        not isinstance(raw_checksums, dict)
        or "control/release.json" not in raw_checksums
        or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in raw_checksums.items()
        )
    ):
        raise BundleIntegrityError(
            "control/release.json missing from checksums.json",
            code="missing_release_entry",
        )
    checksums: dict[str, str] = {str(k): str(v) for k, v in raw_checksums.items()}

    release_raw = _read_regular_file_no_symlink(root, "control/release.json")
    actual_rel_sha = sha256_bytes(release_raw)
    if (
        expected_release_sha256 is not None
        and actual_rel_sha != expected_release_sha256
    ):
        raise BundleIntegrityError(
            f"External release.json digest mismatch: {actual_rel_sha} != {expected_release_sha256}",
            code="external_root_digest_mismatch",
        )

    frozen_bytes: dict[str, bytes] = {}
    for rel, expected_sha in sorted(checksums.items()):
        norm = validate_safe_bundle_relpath(rel, forbid_git=False)
        raw = _read_regular_file_no_symlink(root, norm)
        actual = sha256_bytes(raw)
        if actual != expected_sha:
            raise BundleIntegrityError(
                f"SHA-256 mismatch on {norm!r}: actual={actual} != declared={expected_sha}",
                code="bundle_file_corrupt",
            )
        frozen_bytes[norm] = raw

    declared_set = set(frozen_bytes) | {"audit/checksums.json", "audit/release.sig"}
    for p in root.rglob("*"):
        if p.is_symlink():
            raise BundleIntegrityError(
                f"Symlink found inside ReleaseBundle: {p}", code="symlink_in_bundle"
            )
        if p.is_file():
            rel_p = p.relative_to(root).as_posix()
            if rel_p not in declared_set:
                raise BundleIntegrityError(
                    f"Undeclared file found in ReleaseBundle: {rel_p!r}",
                    code="undeclared_bundle_member",
                )

    manifest = loads_strict_bundle_json(release_raw)
    if manifest.get("bundle_version") != 1 or manifest.get("protocol") not in {1, 2}:
        raise BundleIntegrityError(
            f"Unsupported bundle_version/protocol in {root}", code="bad_bundle_version"
        )

    expected_assets = {
        k: v for k, v in checksums.items() if k != "control/release.json"
    }
    if manifest.get("assets_index") != expected_assets:
        raise BundleIntegrityError(
            "release.json assets_index does not match complete bundle artifact digests (root commitment incomplete)",
            code="incomplete_root_assets_commitment",
        )

    pol = manifest.get("policy_versions") or {}
    if (
        pol.get("git_view_policy") != "git_view_policy.v1"
        or pol.get("similarity_policy_id") != "d2t-similarity-v1"
        or pol.get("filter_id") != "non_test_non_irrelevant_v1"
        or pol.get("tokenizer_id") != "d2t_line_tokens_v1"
        or pol.get("diff_profile") != "git-myers-no-renames-u3"
        or pol.get("hunk_sim") != 0.70
        or pol.get("f2_max_coverage_exclusive") != 0.70
        or pol.get("g2_max_coverage_exclusive") != 0.70
    ):
        raise BundleIntegrityError(
            "Incompatible policy_versions or similarity thresholds in bundle",
            code="incompatible_similarity_policy",
        )
    declared_rf_ver = pol.get("rapidfuzz_version")
    if declared_rf_ver is not None:
        installed_rf_ver = importlib.metadata.version("rapidfuzz")
        if str(declared_rf_ver) != installed_rf_ver:
            raise BundleIntegrityError(
                f"Bundle declares rapidfuzz_version={declared_rf_ver!r} != installed {installed_rf_ver!r}",
                code="incompatible_rapidfuzz_version",
            )

    graphs: dict[str, dict[str, Any]] = {}
    for gentry in manifest.get("graph_index") or []:
        gid = str(gentry["graph_id"])
        gpath = validate_safe_bundle_relpath(str(gentry["path"]), forbid_git=False)
        if (
            gid in graphs
            or gpath not in frozen_bytes
            or sha256_bytes(frozen_bytes[gpath]) != gentry.get("sha256")
        ):
            raise BundleIntegrityError(
                f"Invalid graph_index entry for {gid!r}", code="invalid_graph_index"
            )
        gdoc = loads_strict_bundle_json(frozen_bytes[gpath])
        task_nodes = [
            nid for nid, nd in gdoc["nodes"].items() if nd.get("role") == "task"
        ]
        order = [str(x) for x in gdoc["order"]]
        if (
            len(order) != len(set(order))
            or set(order) != set(task_nodes)
            or len(order) < 2
        ):
            raise BundleIntegrityError(
                f"Invalid task order permutation in graph {gid!r}: order={order} vs tasks={task_nodes}",
                code="invalid_graph_order",
            )
        # B12: Verify `order` respects EVERY direct and connector-projected `dev` edge in `gdoc["edges"]`!
        pos_by_nid = {nid: idx for idx, nid in enumerate(order)}
        for nid in order:
            _, proj_ancs, _, _, _ = derive_graph_identity(gdoc, nid)
            for anc in proj_ancs:
                if anc not in pos_by_nid or pos_by_nid[anc] >= pos_by_nid[nid]:
                    raise BundleIntegrityError(
                        f"Topological order violation in graph {gid!r}: predecessor {anc!r} does not precede {nid!r} in order={order}",
                        code="topological_order_violation",
                    )
        graphs[gid] = gdoc

    if not graphs:
        raise BundleIntegrityError(
            "ReleaseBundle contains zero graphs", code="empty_bundle_graphs"
        )

    orders: dict[str, tuple[str, ...]] = {}
    order_raw = frozen_bytes.get("control/order.jsonl")
    if order_raw is None or sha256_bytes(order_raw) != manifest.get("order_digest"):
        raise BundleIntegrityError(
            "order.jsonl digest mismatch", code="order_digest_mismatch"
        )
    for line in order_raw.splitlines():
        if not line.strip():
            continue
        rec = loads_strict_bundle_json(line)
        gid = str(rec["graph_id"])
        ord_tuple = tuple(str(x) for x in rec["order"])
        if (
            gid in orders
            or gid not in graphs
            or list(ord_tuple) != list(graphs[gid]["order"])
        ):
            raise BundleIntegrityError(
                f"order.jsonl disagrees with final_graph for {gid!r}",
                code="order_mismatch",
            )
        orders[gid] = ord_tuple
    if set(orders) != set(graphs):
        raise BundleIntegrityError(
            "order.jsonl does not cover exact graph_index set",
            code="incomplete_order_set",
        )

    bindings_raw = frozen_bytes.get("control/bindings.jsonl")
    if bindings_raw is None or sha256_bytes(bindings_raw) != manifest.get(
        "bindings_digest"
    ):
        raise BundleIntegrityError(
            "bindings.jsonl digest mismatch", code="bindings_digest_mismatch"
        )

    bindings_by_id: dict[str, dict[str, Any]] = {}
    by_graph_temp: dict[str, list[dict[str, Any]]] = {}
    seen_aliases: set[str] = set()
    for line in bindings_raw.splitlines():
        if not line.strip():
            continue
        brow = loads_strict_bundle_json(line)
        bid = str(brow["binding_id"])
        gid = str(brow["graph_id"])
        alias = str(brow["trial_alias"])
        if gid not in graphs:
            raise BundleIntegrityError(
                f"Binding {bid!r} references unknown graph {gid!r}",
                code="unknown_binding_graph",
            )
        if bid in bindings_by_id or alias in seen_aliases:
            raise BundleIntegrityError(
                f"Duplicate binding_id or trial_alias on {bid!r}",
                code="duplicate_binding_id",
            )
        seen_aliases.add(alias)
        parse_utc(brow["task_time"])
        if brow.get("completed_at") is not None:
            parse_utc(brow["completed_at"])

        _audit_binding_and_task_spec(
            brow=brow,
            gdoc=graphs[gid],
            checksums=checksums,
            frozen_bytes=frozen_bytes,
        )

        instr_bytes = frozen_bytes[f"public/{alias}/instruction.md"]
        if sha256_bytes(instr_bytes) != brow["statement_digest"]:
            raise BundleIntegrityError(
                f"instruction.md digest mismatch for {bid!r}",
                code="statement_digest_mismatch",
            )
        bindings_by_id[bid] = brow
        by_graph_temp.setdefault(gid, []).append(brow)

    if set(by_graph_temp) != set(graphs):
        raise BundleIntegrityError(
            "Bindings graph_id set does not match graph_index",
            code="binding_graph_set_mismatch",
        )

    bindings_by_graph: dict[str, tuple[dict[str, Any], ...]] = {}
    for gid, gdoc in graphs.items():
        b_list = sorted(by_graph_temp.get(gid, []), key=lambda r: int(r["order_index"]))
        if [r["node_id"] for r in b_list] != list(gdoc["order"]) or [
            int(r["order_index"]) for r in b_list
        ] != list(range(len(gdoc["order"]))):
            raise BundleIntegrityError(
                f"Bindings sequence does not match graph.order for {gid!r}",
                code="binding_order_mismatch",
            )
        bindings_by_graph[gid] = tuple(b_list)

    return LoadedReleaseBundle(
        root=root,
        manifest=manifest,
        graphs=graphs,
        orders=orders,
        bindings_by_id=bindings_by_id,
        bindings_by_graph=bindings_by_graph,
        root_verified=expected_release_sha256 is not None,
        _checksums=dict(checksums),
        _frozen_bytes=frozen_bytes,
    )
