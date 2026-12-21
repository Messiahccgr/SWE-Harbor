"""Controlled offline fixture `LocalHostEnvironment(BaseEnvironment)` and `AgentPortHarborAgent(BaseAgent)`.

Safety & fidelity boundaries (Codex review §1, §2, B5, B11, B14):
- Loaded strictly via upstream Harbor's `EnvironmentFactory` and `AgentFactory` (`import_path`).
- Explicitly marked `is_fixture = True`: refuses non-offline `network_mode`, refuses unseeded external tasks,
  and enforces strict `is_relative_to(self.root_dir)` path containment on all upload/download/resolve calls
  (zero host-filesystem fallback!).
- Implements `FreezeCapableEnvironment.stop_writers_and_snapshot`: tags all spawned commands with an
  unguessable `_SWE_HB_SANDBOX_TOKEN`, kills all tracked process groups AND any `/proc` descendant carrying
  the sandbox token or `cwd` inside `self.root_dir`, and polls `/proc/<pid>` until every writer process has
  actually terminated BEFORE revoking write bits (`0o555`/`0o444`) and capturing `RawRepoSnapshot`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import fnmatch
import getpass
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, override

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.agent.context import AgentContext
from harbor.swe_ark.bundle import (
    materialize_workspace_and_git_view,
    validate_in_memory_symlink_graph,
    validate_safe_bundle_relpath,
)
from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.models import AgentPort, AgentSubmission, AgentTrialInput
from harbor.swe_harbor.contracts import (
    canonical_json_bytes,
    canonical_sha256,
    sha256_bytes,
    tree_and_mode_digest,
    validate_safe_relpath,
    validate_tree_structure_and_symlinks,
)
from harbor.swe_harbor.errors import FreezeIntegrityError, TrustedConfigError
from harbor.swe_harbor.manifest import (
    DECISION_RELPATH_IN_ARTIFACTS,
    EXPORT_CONTAINER_BASE,
    PATCHES_RELPATH_IN_ARTIFACTS,
    FreezeExecutionReceipt,
    RawRepoSnapshot,
    capture_host_directory_snapshot,
    materialize_wire_projection,
)

_VIRTUAL_CONTAINER_ROOT_RE = re.compile(
    r"(?:^|(?<=[\s'\"=:;,(]))"
    r"(/tmp/\.swe_harbor_export|/tmp/swe_hb_g_[0-9a-f]+|/tmp/swe_hb_groups|/logs/verifier|/logs/agent|/logs/artifacts"
    r"|/workspace|/companions|/inputs|/tests|/solution|/tmp)"
    r"(?=/|[\s'\"=:;,)]|$)"
)
_AGENT_SELFTEST_PLUGIN_PY = r"""
import hashlib, json, os, stat, uuid
from pathlib import Path

_PASSED_IDS = []
_FAILED_COUNT = 0
_WS_DIGEST_START = ""

def _compute_ws_digest(ws_path_s: str) -> str:
    if not ws_path_s:
        return ""
    ws = Path(ws_path_s)
    if not ws.is_dir():
        return ""
    payload = {}
    for folder, dirs, fnames in os.walk(ws, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d.casefold() not in {".git", ".swe_harbor_export"})
        parent = Path(folder)
        for d in list(dirs):
            dp = parent / d
            if dp.is_symlink():
                rel_d = dp.relative_to(ws).as_posix()
                t_sha = hashlib.sha256(os.readlink(dp).encode("utf-8", "surrogateescape")).hexdigest()
                payload[rel_d] = [t_sha, "120000"]
                dirs.remove(d)
        for fn in sorted(fnames):
            if fn.casefold() in {".git", ".swe_harbor_export"}:
                continue
            fp = parent / fn
            rel_f = fp.relative_to(ws).as_posix()
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                t_sha = hashlib.sha256(os.readlink(fp).encode("utf-8", "surrogateescape")).hexdigest()
                payload[rel_f] = [t_sha, "120000"]
            elif stat.S_ISREG(st.st_mode):
                mode_s = "100755" if (st.st_mode & 0o111) else "100644"
                f_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                payload[rel_f] = [f_sha, mode_s]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def pytest_sessionstart(session):
    global _WS_DIGEST_START
    _WS_DIGEST_START = _compute_ws_digest(os.environ.get("SWE_HARBOR_WORKSPACE_DIR", ""))

def pytest_runtest_logreport(report):
    global _FAILED_COUNT
    if report.when == "call":
        if report.passed:
            _PASSED_IDS.append(report.nodeid)
            if "::" in report.nodeid:
                _PASSED_IDS.append(report.nodeid.rsplit("::", 1)[-1])
        elif report.failed:
            _FAILED_COUNT += 1
    elif report.when in ("setup", "teardown") and report.failed:
        _FAILED_COUNT += 1

def pytest_sessionfinish(session, exitstatus):
    if getattr(session.config.option, "collectonly", False):
        return
    rec_dir = os.environ.get("_SWE_HB_SELFTEST_RECEIPT_DIR", "")
    seq_s = os.environ.get("_SWE_HB_EXEC_SEQ", "0")
    if not rec_dir or int(exitstatus) != 0 or _FAILED_COUNT > 0 or not _PASSED_IDS:
        return
    ws_end = _compute_ws_digest(os.environ.get("SWE_HARBOR_WORKSPACE_DIR", ""))
    if not _WS_DIGEST_START or _WS_DIGEST_START != ws_end:
        return
    out_p = Path(rec_dir) / f"selftest_{seq_s}_{uuid.uuid4().hex[:8]}.json"
    doc = {
        "seq": int(seq_s),
        "runner": "pytest",
        "return_code": 0,
        "tree_digest_before": _WS_DIGEST_START,
        "tree_digest_after": ws_end,
        "passed_check_ids": list(dict.fromkeys(_PASSED_IDS)),
    }
    out_p.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
"""

_REGISTERED_AGENT_PORTS: dict[str, tuple[AgentPort, AgentTrialInput, str]] = {}
_AUTHORIZED_FIXTURE_SEED_DIGESTS: dict[str, str] = {}
_AUTHORIZED_VERIFIER_TESTS_DIGESTS: dict[str, str] = {}
_AUTHORIZED_FIXTURE_REFCOUNTS: dict[str, int] = {}


def authorize_local_fixture_task_dir(task_dir: Path) -> None:
    """Register a control-plane-exported Harbor `task_dir` (seed + verifier `test.sh` digests) (`B5`, `R5`)."""
    t_res = task_dir.resolve()
    t_key = t_res.as_posix()
    env_dir = (t_res / "environment").resolve()
    seed_p = env_dir / "seed_state.json"
    if not seed_p.is_file() or seed_p.is_symlink():
        raise TrustedConfigError(
            f"Cannot authorize LocalHostEnvironment fixture without seed_state.json: {task_dir}",
            code="missing_fixture_seed_state",
        )
    _AUTHORIZED_FIXTURE_SEED_DIGESTS[env_dir.as_posix()] = sha256_bytes(
        seed_p.read_bytes()
    )
    tests_dir = (t_res / "tests").resolve()
    test_sh = tests_dir / "test.sh"
    if test_sh.is_file() and not test_sh.is_symlink():
        _AUTHORIZED_VERIFIER_TESTS_DIGESTS[tests_dir.as_posix()] = sha256_bytes(
            test_sh.read_bytes()
        )
    _AUTHORIZED_FIXTURE_REFCOUNTS[t_key] = (
        _AUTHORIZED_FIXTURE_REFCOUNTS.get(t_key, 0) + 1
    )


def revoke_local_fixture_task_dir(task_dir: Path, *, force: bool = False) -> None:
    """Revoke local fixture authorization for `task_dir` when its attempt scope ends (`R5`)."""
    t_res = task_dir.resolve()
    t_key = t_res.as_posix()
    cur = _AUTHORIZED_FIXTURE_REFCOUNTS.get(t_key, 0)
    if not force and cur > 1:
        _AUTHORIZED_FIXTURE_REFCOUNTS[t_key] = cur - 1
        return
    _AUTHORIZED_FIXTURE_REFCOUNTS.pop(t_key, None)
    env_dir = (t_res / "environment").resolve()
    tests_dir = (t_res / "tests").resolve()
    _AUTHORIZED_FIXTURE_SEED_DIGESTS.pop(env_dir.as_posix(), None)
    _AUTHORIZED_VERIFIER_TESTS_DIGESTS.pop(tests_dir.as_posix(), None)


@contextlib.contextmanager
def scoped_local_fixture_authorization(task_dir: Path):
    """Grant temporary attempt-scoped fixture authorization after verification, revoking on exit/error (`R5`)."""
    seed_p = task_dir.resolve() / "environment" / "seed_state.json"
    activated = False
    if seed_p.is_file() and not seed_p.is_symlink():
        authorize_local_fixture_task_dir(task_dir)
        activated = True
    try:
        yield
    finally:
        if activated:
            revoke_local_fixture_task_dir(task_dir)


def _detect_invoked_test_runner(command: str) -> str | None:
    """Parse shell command tokens strictly so `echo pytest` or comments NEVER match (`B11`)."""
    segments = [s.strip() for s in re.split(r"(?:&&|\|\||;|\n)", command) if s.strip()]
    found_runner: str | None = None
    for seg in segments:
        try:
            tokens = shlex.split(seg)
        except ValueError:
            continue
        idx = 0
        while (
            idx < len(tokens)
            and "=" in tokens[idx]
            and not tokens[idx].startswith("-")
            and tokens[idx].split("=", 1)[0].isidentifier()
        ):
            idx += 1
        if idx >= len(tokens):
            continue
        prog = Path(tokens[idx]).name
        rest = tokens[idx + 1 :]
        if prog in {"cd", "export", "set", "unset"}:
            continue
        if any(
            flag in rest
            for flag in ("--collect-only", "--co", "--version", "--help", "-h")
        ):
            continue
        if prog == "pytest":
            found_runner = "pytest"
        elif (
            prog.startswith("python")
            and len(rest) >= 2
            and rest[0] == "-m"
            and rest[1] in {"pytest", "unittest"}
        ):
            found_runner = rest[1]
        elif prog == "cargo" and rest and rest[0] == "test":
            found_runner = "cargo_test"
        elif prog == "go" and rest and rest[0] == "test":
            found_runner = "go_test"
        elif prog == "ctest":
            found_runner = "ctest"
    return found_runner


def register_agent_port_handle(
    handle_id: str,
    *,
    agent: AgentPort,
    trial_input_template: AgentTrialInput,
    sealing_mode: str = "strict_auto",
) -> None:
    _REGISTERED_AGENT_PORTS[handle_id] = (agent, trial_input_template, sealing_mode)


def unregister_agent_port_handle(handle_id: str) -> None:
    _REGISTERED_AGENT_PORTS.pop(handle_id, None)


def _unlock_permissions_recursive(root: Path) -> None:
    """Restore directory traversal/unlink bits ONLY — NEVER chmod regular files so external hardlinks are untouched (`R6`)."""
    if not root.exists():
        return
    for folder, _, _ in os.walk(root, topdown=False):
        dp = Path(folder)
        if not dp.is_symlink():
            try:
                os.chmod(dp, 0o700)
            except OSError:
                pass


def read_authorized_seed(
    environment_dir: Path, *, fixture: bool
) -> dict[str, Any] | None:
    """Authenticate exactly the bytes being decoded. Verifier sessions have no seed."""
    env_dir_resolved = environment_dir.resolve()
    env_dir_key = env_dir_resolved.as_posix()
    expected_verifier_sh_sha = _AUTHORIZED_VERIFIER_TESTS_DIGESTS.get(env_dir_key)
    is_verifier_session = expected_verifier_sh_sha is not None
    seed_path = env_dir_resolved / "seed_state.json"

    # B5: Require pre-registered control-plane fixture authorization & matching SHA-256 digest (never relying on session_id substring!)
    if is_verifier_session:
        test_sh_p = env_dir_resolved / "test.sh"
        if (
            not test_sh_p.is_file()
            or test_sh_p.is_symlink()
            or sha256_bytes(test_sh_p.read_bytes()) != expected_verifier_sh_sha
        ):
            raise TrustedConfigError(
                f"Verifier tests/test.sh SHA-256 mismatch with control-plane registration in {environment_dir}",
                code="tampered_fixture_verifier_dir",
            )
        return None
    expected_seed_sha = _AUTHORIZED_FIXTURE_SEED_DIGESTS.get(env_dir_key)
    if expected_seed_sha is None or not seed_path.is_file() or seed_path.is_symlink():
        raise TrustedConfigError(
            f"SWE-Ark refuses unauthorized or unseeded task directory: {environment_dir}",
            code="unauthorized_local_fixture",
        )
    seed_bytes = seed_path.read_bytes()
    if sha256_bytes(seed_bytes) != expected_seed_sha:
        raise TrustedConfigError(
            f"seed_state.json SHA-256 mismatch with control-plane registration in {environment_dir}",
            code="tampered_fixture_seed_state",
        )
    doc = json.loads(seed_bytes)
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != "swe_ark_seed_state.v1"
        or doc.get("fixture_only") is not fixture
        or not isinstance(doc.get("repo_trees_b64"), dict)
        or "primary" not in doc["repo_trees_b64"]
    ):
        raise TrustedConfigError(
            "seed_state.json failed strict SWE-Ark v1 schema validation",
            code="invalid_fixture_seed_schema",
        )
    return doc


def populate_seed(doc: dict[str, Any], resolve: Callable[[str], Path]) -> None:
    """Materialize only the public workspace and inputs in a fresh private root."""
    exp_mode = str(doc.get("expected_git_mode") or "A")
    repo_trees_b64 = doc.get("repo_trees_b64") or {}
    repo_modes = doc.get("repo_modes") or {}
    repo_git_b64 = doc.get("repo_git_admin_b64") or {}
    writable_roots = doc.get("writable_repo_roots") or {"primary": "/workspace"}

    for alias, croot in sorted(writable_roots.items()):
        files = {
            k: base64.b64decode(v.encode("ascii"), validate=True)
            for k, v in (repo_trees_b64.get(alias) or {}).items()
        }
        modes = {k: str(m) for k, m in (repo_modes.get(alias) or {}).items()}
        g_admin = {
            k: base64.b64decode(v.encode("ascii"), validate=True)
            for k, v in (repo_git_b64.get(alias) or {}).items()
        }
        dest = resolve(str(croot))
        materialize_workspace_and_git_view(
            ws_root=dest,
            files=files,
            modes=modes,
            git_admin=g_admin,
            expected_git_receipt=None,
            expected_mode=exp_mode if alias == "primary" else None,
        )

    comp_modes_all = doc.get("readonly_companion_modes") or {}
    for c_alias, c_map in sorted((doc.get("readonly_companions_b64") or {}).items()):
        c_dest = resolve(f"/companions/{c_alias}")
        c_dest.mkdir(parents=True, exist_ok=True)
        c_modes = comp_modes_all.get(c_alias) or {}
        c_files_decoded = {
            validate_safe_bundle_relpath(crel, forbid_git=True): base64.b64decode(
                cb64.encode("ascii"), validate=True
            )
            for crel, cb64 in sorted(c_map.items())
        }
        c_symlinks = {
            k: raw
            for k, raw in c_files_decoded.items()
            if str(c_modes.get(k, "100644")) == "120000"
        }
        if c_symlinks:
            validate_in_memory_symlink_graph(c_symlinks)
        for safe_rel, raw_b in sorted(c_files_decoded.items()):
            cfp = c_dest / safe_rel
            cfp.parent.mkdir(parents=True, exist_ok=True)
            cm = str(c_modes.get(safe_rel, "100644"))
            if cm == "120000":
                os.symlink(raw_b.decode("utf-8", errors="surrogateescape"), cfp)
            else:
                cfp.write_bytes(raw_b)
                os.chmod(cfp, 0o555 if cm == "100755" else 0o444)
        for folder, _, _ in os.walk(c_dest, topdown=False):
            os.chmod(folder, 0o555)

    for in_rel, in_b64 in sorted((doc.get("public_inputs_b64") or {}).items()):
        safe_in = validate_safe_bundle_relpath(in_rel, forbid_git=True)
        ifp = resolve(f"/inputs/{safe_in}")
        ifp.parent.mkdir(parents=True, exist_ok=True)
        ifp.write_bytes(base64.b64decode(in_b64.encode("ascii"), validate=True))
        os.chmod(ifp, 0o444)


class LocalHostEnvironment(BaseEnvironment):
    """Offline synthetic fixture `BaseEnvironment` translating virtual container roots to isolated temp dirs (`B5`)."""

    is_fixture: ClassVar[bool] = True
    capabilities: ClassVar[EnvironmentCapabilities] = EnvironmentCapabilities(
        disable_internet=True,
        mounted=False,
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("mounts"):
            raise TrustedConfigError(
                "Custom host bind mounts are rejected on LocalHostEnvironment",
                code="custom_mounts_rejected",
            )
        kwargs["auto_mounting"] = False
        super().__init__(*args, **kwargs)
        net_mode = getattr(self.task_env_config, "network_mode", None)
        net_mode_val = getattr(net_mode, "value", net_mode)
        if net_mode_val is not None and str(net_mode_val) not in {
            "no-network",
            "none",
            "",
        }:
            raise TrustedConfigError(
                f"LocalHostEnvironment is an offline fixture and rejects network_mode={net_mode!r}",
                code="fixture_network_forbidden",
            )
        self.root_dir: Path | None = None
        self._selftest_probe_dir: Path | None = None
        self._selftest_receipt_dir: Path | None = None
        self._sandbox_token: str = secrets.token_hex(16)
        self._all_spawned_pgids: set[int] = set()
        self._writers_stopped: bool = False
        self._is_verifier_session: bool = False
        self._exec_seq: int = 0
        self._agent_exec_history: list[dict[str, Any]] = []
        self._self_test_receipts: list[dict[str, Any]] = []
        self._last_mutating_seq: int = -1

    @staticmethod
    @override
    def type() -> str:
        return "local_host_fixture"

    @override
    def _validate_definition(self) -> None:
        return None

    @override
    def is_path_mounted(self, environment_path: Any, host_path: Path) -> bool:
        return False

    def _assert_inside_root(self, candidate: Path) -> Path:
        if self.root_dir is None:
            raise RuntimeError("LocalHostEnvironment has not been started")
        # Check parent resolution without following a leaf symlink outside root_dir
        cur = self.root_dir
        rel = candidate.relative_to(self.root_dir)
        for idx, part in enumerate(rel.parts):
            nxt = cur / part
            is_last = idx == len(rel.parts) - 1
            if nxt.is_symlink() and not is_last:
                resolved_anc = nxt.resolve(strict=False)
                if resolved_anc != self.root_dir and not resolved_anc.is_relative_to(
                    self.root_dir
                ):
                    raise ValueError(
                        f"Symlink ancestor escapes LocalHostEnvironment root: {candidate}"
                    )
            cur = nxt
        return candidate

    def resolve_container_path(self, container_path: str | PurePosixPath) -> Path:
        if self.root_dir is None:
            raise RuntimeError("LocalHostEnvironment has not been started")
        raw = (
            container_path.as_posix()
            if isinstance(container_path, PurePosixPath)
            else str(container_path)
        )
        if "\x00" in raw:
            raise ValueError("NUL byte rejected in container path")
        # Allow idempotent handling ONLY when path is ALREADY inside `self.root_dir`
        r_posix = self.root_dir.as_posix()
        if raw == r_posix or raw.startswith(f"{r_posix}/"):
            rel_raw = raw[len(r_posix) :].lstrip("/")
            raw = f"/{rel_raw}" if rel_raw else "/"
        elif not raw.startswith("/"):
            raw = f"/workspace/{raw}"
        parts = [p for p in PurePosixPath(raw).parts if p not in ("", "/")]
        if any(p in {".", ".."} for p in parts):
            raise ValueError(
                f"Traversal segment rejected in container path: {container_path!r}"
            )
        target = self.root_dir.joinpath(*parts) if parts else self.root_dir
        if target != self.root_dir and not target.is_relative_to(self.root_dir):
            raise ValueError(f"Path escapes sandbox root: {container_path!r}")
        return self._assert_inside_root(target)

    def _translate_command_paths(self, command: str) -> str:
        """Single-pass idempotent translation of root-anchored virtual container paths to `self.root_dir`."""
        if self.root_dir is None:
            raise RuntimeError("LocalHostEnvironment has not been started")
        r_posix = self.root_dir.as_posix()

        def _repl(m: re.Match[str]) -> str:
            seg = str(m.group(1))
            tail = command[m.start(1) :]
            if tail == r_posix or tail.startswith(f"{r_posix}/"):
                return seg
            return f"{r_posix}{seg}"

        return _VIRTUAL_CONTAINER_ROOT_RE.sub(_repl, command)

    @override
    async def start(self, force_build: bool) -> None:
        _ = force_build
        doc = read_authorized_seed(self.environment_dir, fixture=True)
        is_verifier_session = doc is None
        self._is_verifier_session = is_verifier_session
        self.root_dir = Path(
            tempfile.mkdtemp(prefix=f"swe_hb_env_{self.session_id[:24]}_")
        ).resolve()
        if not is_verifier_session:
            self._selftest_probe_dir = Path(
                tempfile.mkdtemp(prefix="swe_hb_st_probe_")
            ).resolve()
            self._selftest_receipt_dir = Path(
                tempfile.mkdtemp(prefix="swe_hb_st_rec_")
            ).resolve()
            plugin_fp = self._selftest_probe_dir / "_swe_hb_agent_selftest_plugin.py"
            plugin_fp.write_text(_AGENT_SELFTEST_PLUGIN_PY, encoding="utf-8")
            os.chmod(plugin_fp, 0o444)
            os.chmod(self._selftest_probe_dir, 0o555)
        for sub in (
            "workspace",
            "inputs",
            "tests",
            "solution",
            "tmp",
            "logs/agent",
            "logs/verifier",
            "logs/artifacts",
        ):
            (self.root_dir / sub).mkdir(parents=True, exist_ok=True)

        if doc is not None:
            populate_seed(doc, self.resolve_container_path)

    def _find_live_sandbox_pids(self) -> set[int]:
        """Scan `/proc` for any surviving process belonging to this sandbox instance (`B5`)."""
        if self.root_dir is None or not Path("/proc").is_dir():
            return set()
        my_pid = os.getpid()
        my_uid = os.getuid()
        tok_bytes = f"_SWE_HB_SANDBOX_TOKEN={self._sandbox_token}".encode()
        matched: set[int] = set()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                st = entry.stat()
                if st.st_uid != my_uid:
                    continue
                # Skip zombie processes (`Z`) that have already exited and cannot write
                stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat_txt.rfind(")")
                if (
                    rparen != -1
                    and len(stat_txt) > rparen + 2
                    and stat_txt[rparen + 2] == "Z"
                ):
                    continue
                env_raw = (entry / "environ").read_bytes()
                if tok_bytes in env_raw:
                    matched.add(pid)
                    continue
                cwd_target = Path(os.readlink(entry / "cwd"))
                if cwd_target == self.root_dir or cwd_target.is_relative_to(
                    self.root_dir
                ):
                    matched.add(pid)
            except OSError:
                continue
        return matched

    async def _terminate_all_sandbox_writers_and_wait(self) -> None:
        """SIGKILL all spawned PGIDs + `/proc`-discovered descendants and wait until `/proc` confirms 0 survivors (`B5`)."""
        deadline = time.monotonic() + 5.0
        while True:
            for pgid in list(self._all_spawned_pgids):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
            live_pids = self._find_live_sandbox_pids()
            for pid in live_pids:
                try:
                    pg = os.getpgid(pid)
                    if pg != os.getpgid(0):
                        os.killpg(pg, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            if not live_pids:
                break
            if time.monotonic() >= deadline:
                still_alive = self._find_live_sandbox_pids()
                if still_alive:
                    raise RuntimeError(
                        f"Failed to terminate lingering sandbox writer PIDs before freeze: {sorted(still_alive)}"
                    )
                break
            await asyncio.sleep(0.015)

    async def stop_writers_and_snapshot(
        self,
        *,
        writable_repo_roots: dict[str, str],
        excluded_untracked_dirs: dict[str, tuple[str, ...]],
        start_trees: dict[str, dict[str, bytes]],
        export_base_dir: str = EXPORT_CONTAINER_BASE,
    ) -> tuple[dict[str, RawRepoSnapshot], bytes | None, FreezeExecutionReceipt]:
        """Kill all writers (including detached grandchildren), wait for `/proc` exit, revoke write bits, and snapshot (`B5`)."""
        if self.root_dir is None:
            raise RuntimeError("LocalHostEnvironment is not running")

        self._writers_stopped = True
        await self._terminate_all_sandbox_writers_and_wait()

        host_roots: dict[str, Path] = {
            alias: self.resolve_container_path(croot)
            for alias, croot in sorted(writable_repo_roots.items())
        }
        exp_base_host = self.resolve_container_path(export_base_dir)
        snapshots: dict[str, RawRepoSnapshot] = {}

        # B6: First inspect & snapshot ALL writable repos SIDE-EFFECT-FREE (catching `st_nlink > 1`
        # hardlinks and unreadable `000` dirs BEFORE any `os.chmod`, so external hardlink targets are NEVER modified!)
        for alias, hroot in sorted(host_roots.items()):
            snap = capture_host_directory_snapshot(
                hroot,
                excluded_dirs=excluded_untracked_dirs.get(alias, ()),
                start_tree=start_trees.get(alias, {}),
            )
            snapshots[alias] = snap
            materialize_wire_projection(exp_base_host / alias, snap.files, snap.modes)

        # Now that every regular file in `host_roots` is proven `st_nlink == 1` and owned inside `root_dir`,
        # lock `hroot` read-only and re-check zero late writers!
        for _alias, hroot in sorted(host_roots.items()):
            if hroot.exists():
                for folder, _, fnames in os.walk(hroot, topdown=False):
                    for fn in fnames:
                        fp = Path(folder) / fn
                        st_f = fp.lstat()
                        if stat.S_ISREG(st_f.st_mode) and st_f.st_nlink == 1:
                            os.chmod(fp, st_f.st_mode & ~0o222)
                    cur_dm = Path(folder).lstat().st_mode
                    os.chmod(folder, cur_dm & ~0o222)

        if self._find_live_sandbox_pids():
            await self._terminate_all_sandbox_writers_and_wait()

        dec_p = self.resolve_container_path(
            f"/logs/artifacts/{DECISION_RELPATH_IN_ARTIFACTS}"
        )
        dec_bytes: bytes | None = None
        if dec_p.exists() or dec_p.is_symlink():
            st_dec = dec_p.lstat()
            if stat.S_ISLNK(st_dec.st_mode) or not stat.S_ISREG(st_dec.st_mode):
                raise BundleIntegrityError(
                    "Decision artifact is non-regular file",
                    code="invalid_decision_artifact",
                )
            if st_dec.st_nlink > 1:
                raise FreezeIntegrityError(
                    "Decision artifact has hardlink count > 1",
                    code="unsafe_agent_hardlink",
                    is_agent_violation=True,
                )
            dec_bytes = dec_p.read_bytes()
            os.chmod(dec_p, 0o444)

        patches_p = self.resolve_container_path(
            f"/logs/artifacts/{PATCHES_RELPATH_IN_ARTIFACTS}"
        )
        patch_present = False
        raw_patches_bytes: bytes | None = None
        if patches_p.exists() or patches_p.is_symlink():
            st_pat = patches_p.lstat()
            if stat.S_ISLNK(st_pat.st_mode) or not stat.S_ISREG(st_pat.st_mode):
                raise BundleIntegrityError(
                    "Patch artifact is non-regular file",
                    code="invalid_patch_artifact",
                )
            if st_pat.st_nlink > 1:
                raise FreezeIntegrityError(
                    "Patch artifact has hardlink count > 1",
                    code="unsafe_agent_hardlink",
                    is_agent_violation=True,
                )
            raw_patches_bytes = patches_p.read_bytes()
            raw_p_doc = json.loads(raw_patches_bytes.decode("utf-8"))
            if isinstance(raw_p_doc, dict) and raw_p_doc:
                patch_present = True
            os.chmod(patches_p, 0o444)

        if (
            self._selftest_receipt_dir is not None
            and self._selftest_receipt_dir.is_dir()
        ):
            for rp in sorted(self._selftest_receipt_dir.glob("selftest_*.json")):
                try:
                    rdoc = json.loads(rp.read_text(encoding="utf-8"))
                    if isinstance(rdoc, dict):
                        self._self_test_receipts.append(rdoc)
                except (OSError, ValueError):
                    continue

        final_primary_digest = (
            tree_and_mode_digest(snapshots["primary"].files, snapshots["primary"].modes)
            if "primary" in snapshots
            else ""
        )
        dedup_receipts: list[dict[str, Any]] = []
        seen_rec_keys: set[tuple[int, str]] = set()
        for rec in self._self_test_receipts:
            r_seq = int(rec.get("seq", -1))
            r_after = str(rec.get("tree_digest_after") or "")
            if (
                r_seq > self._last_mutating_seq
                and int(rec.get("return_code", -1)) == 0
                and rec.get("tree_digest_before") == final_primary_digest
                and r_after == final_primary_digest
                and bool(rec.get("passed_check_ids"))
                and (r_seq, r_after) not in seen_rec_keys
            ):
                seen_rec_keys.add((r_seq, r_after))
                dedup_receipts.append(rec)
        valid_self_test_receipts = tuple(dedup_receipts)

        exec_rec = FreezeExecutionReceipt(
            verified_agent_self_test=bool(valid_self_test_receipts),
            self_test_receipts=valid_self_test_receipts,
            agent_exec_commands_digest=canonical_sha256(self._agent_exec_history)
            if self._agent_exec_history
            else "",
            raw_patches_bytes=raw_patches_bytes if patch_present else None,
        )
        return snapshots, dec_bytes, exec_rec

    def spawn_tracked_background_process(
        self, argv: list[str], *, cwd: Path | None = None
    ) -> subprocess.Popen[bytes]:
        """Helper for adversarial tests simulating an agent leaving a background writer running after `agent.run()`."""
        if self.root_dir is None:
            raise RuntimeError("Environment not started")
        child_env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "_SWE_HB_SANDBOX_TOKEN": self._sandbox_token,
        }
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd or (self.root_dir / "workspace")),
            env=child_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._all_spawned_pgids.add(proc.pid)
        return proc

    @override
    async def stop(self, delete: bool) -> None:
        await self._terminate_all_sandbox_writers_and_wait()
        self._all_spawned_pgids.clear()
        if delete:
            for aux_d in (self._selftest_probe_dir, self._selftest_receipt_dir):
                if aux_d is not None and aux_d.exists():
                    _unlock_permissions_recursive(aux_d)
                    shutil.rmtree(aux_d, ignore_errors=True)
            self._selftest_probe_dir = None
            self._selftest_receipt_dir = None
        if delete and self.root_dir is not None and self.root_dir.exists():
            _unlock_permissions_recursive(self.root_dir)
            shutil.rmtree(self.root_dir, ignore_errors=True)
            self.root_dir = None

    @override
    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        src = Path(source_path)
        if src.is_symlink():
            raise ValueError(f"Refusing to upload host symlink: {src}")
        dst = self.resolve_container_path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        src = Path(source_dir)
        dst = self.resolve_container_path(target_dir)
        dst.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            return
        for item in src.iterdir():
            target_item = self._assert_inside_root(dst / item.name)
            if item.is_symlink():
                link_t = os.readlink(item)
                if link_t.startswith("/") or ".." in PurePosixPath(link_t).parts:
                    raise ValueError(
                        f"Refusing unsafe symlink in upload_dir: {link_t!r}"
                    )
                if target_item.exists() or target_item.is_symlink():
                    target_item.unlink()
                os.symlink(link_t, target_item)
            elif item.is_dir():
                shutil.copytree(item, target_item, symlinks=False, dirs_exist_ok=True)
            elif item.is_file():
                shutil.copy2(item, target_item)

    @override
    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        # B5: Strictly resolve inside `self.root_dir` — NEVER fall back to host `Path(source_path)`!
        src = self.resolve_container_path(source_path)
        if src.is_symlink():
            resolved_src = src.resolve(strict=False)
            if self.root_dir is None or not resolved_src.is_relative_to(self.root_dir):
                raise ValueError(
                    f"Container symlink escapes sandbox root: {source_path!r}"
                )
        if not src.is_file():
            raise FileNotFoundError(f"Container file not found: {source_path}")
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    @override
    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        src = self.resolve_container_path(source_dir)
        dst = Path(target_dir)
        dst.mkdir(parents=True, exist_ok=True)
        if not src.is_dir() or src.is_symlink():
            return
        for item in src.iterdir():
            target_item = dst / item.name
            if item.is_symlink():
                link_t = os.readlink(item)
                if link_t.startswith("/"):
                    raise ValueError(
                        f"Absolute symlink rejected in download_dir: {link_t!r}"
                    )
                if target_item.exists() or target_item.is_symlink():
                    target_item.unlink()
                os.symlink(link_t, target_item)
            elif item.is_dir():
                shutil.copytree(item, target_item, symlinks=True, dirs_exist_ok=True)
            elif item.is_file():
                shutil.copy2(item, target_item)

    @override
    async def download_dir_with_exclusions(
        self,
        *,
        source_dir: str,
        target_dir: Path | str,
        exclude: list[str],
    ) -> None:
        """Host-side directory copy avoiding post-freeze container `exec('tar ...')` and preserving `W`-tracked files (`B6`)."""
        norm_src = source_dir.rstrip("/")
        if norm_src == EXPORT_CONTAINER_BASE or norm_src.startswith(
            f"{EXPORT_CONTAINER_BASE}/"
        ):
            # `/tmp/.swe_harbor_export/<alias>` was ALREADY projected at AGENT_END with `W`-tracked ancestor preservation!
            await self.download_dir(source_dir, target_dir)
            return

        src = self.resolve_container_path(source_dir)
        dst = Path(target_dir)
        dst.mkdir(parents=True, exist_ok=True)
        if not src.is_dir() or src.is_symlink():
            return
        excl_clean = [p.strip("/") for p in exclude if p.strip("/")]

        def _is_excluded(rel_posix: str) -> bool:
            parts = PurePosixPath(rel_posix).parts
            return any(
                fnmatch.fnmatch(rel_posix, pat)
                or any(fnmatch.fnmatch(seg, pat) for seg in parts)
                for pat in excl_clean
            )

        def _raise_dl_walk_err(err: OSError) -> None:
            raise OSError(
                f"Unreadable path during download_dir_with_exclusions: {err}"
            ) from err

        for folder, dirs, fnames in os.walk(
            src, followlinks=False, onerror=_raise_dl_walk_err
        ):
            parent = Path(folder)
            rel_parent = parent.relative_to(src).as_posix() if parent != src else ""
            for d in list(dirs):
                rel_d = f"{rel_parent}/{d}" if rel_parent else d
                if _is_excluded(rel_d):
                    dirs.remove(d)
            for fn in fnames:
                rel_f = f"{rel_parent}/{fn}" if rel_parent else fn
                if _is_excluded(rel_f):
                    continue
                src_f = parent / fn
                dst_f = dst / rel_f
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                if src_f.is_symlink():
                    link_t = os.readlink(src_f)
                    if link_t.startswith("/"):
                        raise ValueError(
                            f"Absolute symlink rejected in download_dir_with_exclusions: {link_t!r}"
                        )
                    if dst_f.exists() or dst_f.is_symlink():
                        dst_f.unlink()
                    os.symlink(link_t, dst_f)
                elif src_f.is_file():
                    shutil.copy2(src_f, dst_f)

    def _snapshot_primary_ws_digest_safe(self) -> str | None:
        if self.root_dir is None:
            return None
        ws_p = self.root_dir / "workspace"
        if not ws_p.is_dir():
            return None
        try:
            snap = capture_host_directory_snapshot(
                ws_p, excluded_dirs=(), start_tree={}
            )
            return tree_and_mode_digest(snap.files, snap.modes)
        except Exception:  # noqa: BLE001
            return None

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self.root_dir is None:
            raise RuntimeError("LocalHostEnvironment is not started")
        if user is not None:
            allowed_users = {
                "root",
                "agent",
                "0",
                str(os.getuid()),
                getpass.getuser(),
            }
            if str(user) not in allowed_users:
                raise TrustedConfigError(
                    f"Unsupported user {user!r} on offline LocalHostEnvironment fixture",
                    code="unsupported_fixture_user",
                )
        if self._writers_stopped and not self._is_verifier_session:
            raise RuntimeError(
                "Execution forbidden in agent environment after AGENT_END writer freeze"
            )
        eff_cwd_str = cwd or self.task_env_config.workdir or "/workspace"
        host_cwd = self.resolve_container_path(eff_cwd_str)
        host_cwd.mkdir(parents=True, exist_ok=True)

        ws_digest_before = (
            self._snapshot_primary_ws_digest_safe()
            if not self._is_verifier_session
            else None
        )
        cur_seq = 0
        if not self._is_verifier_session:
            self._exec_seq += 1
            cur_seq = self._exec_seq

        translated_cmd = self._translate_command_paths(command)
        venv_bin = (Path(sys.prefix) / "bin").as_posix()
        host_path = os.environ.get("PATH", os.defpath)
        eff_path = (
            host_path
            if host_path.split(":")[0] == venv_bin
            else f"{venv_bin}:{host_path}"
        )
        clean_env = {
            "PATH": eff_path,
            "HOME": (self.root_dir / "tmp").as_posix(),
            "TMPDIR": (self.root_dir / "tmp").as_posix(),
            "TMP": (self.root_dir / "tmp").as_posix(),
            "TEMP": (self.root_dir / "tmp").as_posix(),
            "XDG_CACHE_HOME": (self.root_dir / "tmp").as_posix(),
            "PIP_NO_INDEX": "1",
            "UV_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "SWE_HARBOR_WORKSPACE_DIR": (self.root_dir / "workspace").as_posix(),
            "SWE_HARBOR_ARTIFACTS_DIR": (self.root_dir / "logs/artifacts").as_posix(),
            "_SWE_HB_SANDBOX_TOKEN": self._sandbox_token,
            "LC_ALL": "C.UTF-8",
            **self._persistent_env,
        }
        for overlay_env in getattr(self, "_exec_env_stack", ()):
            for ok, ov in overlay_env.items():
                if ok != "_SWE_HB_SANDBOX_TOKEN":
                    clean_env[ok] = (
                        ov if ok == "PATH" else self._translate_command_paths(str(ov))
                    )
        if env is not None:
            for ek, ev in env.items():
                if ek != "_SWE_HB_SANDBOX_TOKEN":
                    clean_env[ek] = (
                        ev if ek == "PATH" else self._translate_command_paths(str(ev))
                    )
        if (
            not self._is_verifier_session
            and self._selftest_probe_dir is not None
            and self._selftest_receipt_dir is not None
        ):
            prev_pp = clean_env.get("PYTHONPATH", "")
            probe_s = self._selftest_probe_dir.as_posix()
            clean_env["PYTHONPATH"] = f"{probe_s}:{prev_pp}" if prev_pp else probe_s
            prev_plug = clean_env.get("PYTEST_PLUGINS", "")
            clean_env["PYTEST_PLUGINS"] = (
                f"_swe_hb_agent_selftest_plugin,{prev_plug}"
                if prev_plug
                else "_swe_hb_agent_selftest_plugin"
            )
            clean_env["_SWE_HB_SELFTEST_RECEIPT_DIR"] = (
                self._selftest_receipt_dir.as_posix()
            )
            clean_env["_SWE_HB_EXEC_SEQ"] = str(cur_seq)

        proc = await asyncio.create_subprocess_exec(
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            translated_cmd,
            cwd=str(host_cwd),
            env=clean_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._all_spawned_pgids.add(proc.pid)
        try:
            if timeout_sec is not None:
                out_b, err_b = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_sec
                )
            else:
                out_b, err_b = await proc.communicate()
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            raise

        rc = proc.returncode or 0
        stdout_s = out_b.decode("utf-8", errors="replace")
        stderr_s = err_b.decode("utf-8", errors="replace")

        if not self._is_verifier_session:
            ws_digest_after = self._snapshot_primary_ws_digest_safe()
            if ws_digest_before != ws_digest_after:
                self._last_mutating_seq = cur_seq
            self._agent_exec_history.append(
                {
                    "seq": cur_seq,
                    "cmd": command[:256],
                    "rc": rc,
                    "ws_before": ws_digest_before,
                    "ws_after": ws_digest_after,
                }
            )
            runner = _detect_invoked_test_runner(command)
            if (
                rc == 0
                and runner in {"unittest", "cargo_test", "go_test", "ctest"}
                and ws_digest_before is not None
                and ws_digest_before == ws_digest_after
                and stdout_s.strip()
            ):
                self._self_test_receipts.append(
                    {
                        "seq": cur_seq,
                        "runner": runner,
                        "return_code": rc,
                        "tree_digest_before": ws_digest_before,
                        "tree_digest_after": ws_digest_after,
                        "passed_check_ids": [f"{runner}:rc0"],
                    }
                )

        return ExecResult(
            stdout=stdout_s,
            stderr=stderr_s,
            return_code=rc,
        )


def _apply_submission_to_physical_workspace(
    *,
    ws_root: Path,
    companion_roots: dict[str, Path],
    initial_ws: dict[str, bytes],
    initial_modes: dict[str, str],
    raw_sub: AgentSubmission,
    sealing_mode: str,
) -> None:
    """Reconcile `AgentPort.solve()` return value onto the physical `LocalHostEnvironment` workspace before `AGENT_END` freeze."""
    snap = capture_host_directory_snapshot(
        ws_root, excluded_dirs=(), start_tree=initial_ws
    )
    disk_mutated = (snap.files != initial_ws) or (snap.modes != initial_modes)

    use_physical = (
        sealing_mode == "physical"
        or raw_sub.submission_mode == "physical"
        or raw_sub.submitted_files is None
    )

    cleaned_raw_files: dict[str, bytes] | None = None
    if raw_sub.submitted_files is not None:
        cleaned_raw_files = {}
        for k, v in raw_sub.submitted_files.items():
            p_parts = PurePosixPath(k).parts
            if (
                len(p_parts) >= 2
                and p_parts[0] == ".git"
                and ".." not in p_parts
                and (ws_root / k).is_file()
                and not (ws_root / k).is_symlink()
                and (ws_root / k).read_bytes() == v
            ):
                continue
            cleaned_raw_files[k] = v

    if use_physical:
        if cleaned_raw_files is not None:
            reported = {
                validate_safe_relpath(k, forbid_git=True): v
                for k, v in cleaned_raw_files.items()
            }
            if reported != snap.files:
                raise BundleIntegrityError(
                    "Contradiction between physical worktree and self-reported submitted_files in physical mode",
                    code="contradictory_workspace_submission",
                )
    else:
        assert cleaned_raw_files is not None
        sub_files: dict[str, bytes] = {}
        sub_modes: dict[str, str] = {}
        for k, v in cleaned_raw_files.items():
            norm = validate_safe_bundle_relpath(k, forbid_git=True)
            sub_files[norm] = v
            m_val = (
                raw_sub.submitted_modes.get(k)
                or raw_sub.submitted_modes.get(norm)
                or initial_modes.get(norm, "100644")
            )
            if m_val not in {"100644", "100755", "120000"}:
                raise BundleIntegrityError(
                    f"Unsupported mode {m_val!r}", code="invalid_submitted_mode"
                )
            sub_modes[norm] = m_val

        validate_tree_structure_and_symlinks(sub_files, sub_modes)
        if disk_mutated and (
            sub_files != snap.files
            or (raw_sub.submitted_modes and sub_modes != snap.modes)
        ):
            raise BundleIntegrityError(
                "Contradiction between physical worktree modifications and self-reported submitted_files",
                code="contradictory_workspace_submission",
            )

        if not disk_mutated and (sub_files != snap.files or sub_modes != snap.modes):
            for item in list(ws_root.iterdir()):
                if item.name == ".git":
                    continue
                if item.is_dir() and not item.is_symlink():
                    shutil.rmtree(item)
                else:
                    item.unlink()
            for rel, raw in sorted(sub_files.items()):
                fp = ws_root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fmode = sub_modes[rel]
                if fmode == "120000":
                    os.symlink(raw.decode("utf-8", errors="surrogateescape"), fp)
                else:
                    fp.write_bytes(raw)
                    os.chmod(fp, 0o755 if fmode == "100755" else 0o644)

    for c_alias, c_files in sorted(raw_sub.submitted_companion_files.items()):
        c_root = companion_roots.get(c_alias)
        if c_root is None:
            raise BundleIntegrityError(
                f"Agent attempted to submit changes to readonly/undeclared companion {c_alias!r}",
                code="unauthorized_companion_write",
            )
        validate_tree_structure_and_symlinks(
            c_files, raw_sub.submitted_companion_modes.get(c_alias, {})
        )
        for item in list(c_root.iterdir()):
            if item.name == ".git":
                continue
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item)
            else:
                item.unlink()
        c_modes = raw_sub.submitted_companion_modes.get(c_alias) or {}
        for rel, raw in sorted(c_files.items()):
            norm = validate_safe_bundle_relpath(rel, forbid_git=True)
            fp = c_root / norm
            fp.parent.mkdir(parents=True, exist_ok=True)
            fmode = c_modes.get(rel) or c_modes.get(norm) or "100644"
            if fmode == "120000":
                os.symlink(raw.decode("utf-8", errors="surrogateescape"), fp)
            else:
                fp.write_bytes(raw)
                os.chmod(fp, 0o755 if fmode == "100755" else 0o644)


class AgentPortHarborAgent(BaseAgent):
    """Harbor `BaseAgent` adapter running an `AgentPort` inside a real `Trial.run()` execution."""

    capabilities = AgentCapabilities(windows=False)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        port_handle_id: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._port_handle_id = port_handle_id

    @staticmethod
    @override
    def name() -> str:
        return "swe-ark-agent-port"

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        _ = environment

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        _ = instruction
        _ = context
        entry = _REGISTERED_AGENT_PORTS.get(self._port_handle_id)
        if entry is None:
            raise TrustedConfigError(
                f"Unknown AgentPort handle {self._port_handle_id!r}",
                code="unknown_agent_port_handle",
            )
        agent_port, input_tmpl, sealing_mode = entry
        from harbor.swe_ark.docker_env import SWEArkDockerEnvironment

        if isinstance(environment, SWEArkDockerEnvironment):
            ws_root = Path("/workspace")
            snap_before = None
        elif (
            isinstance(environment, LocalHostEnvironment)
            and environment.root_dir is not None
        ):
            ws_root = environment.resolve_container_path("/workspace")
            snap_before = capture_host_directory_snapshot(
                ws_root, excluded_dirs=(), start_tree={}
            )
        else:
            raise TrustedConfigError(
                "AgentPort requires an initialized SWE-Ark environment",
                code="incompatible_agent_port_environment",
            )
        loop = asyncio.get_running_loop()

        def _sync_exec_in_sandbox(cmd: str) -> ExecResult:
            fut = asyncio.run_coroutine_threadsafe(
                environment.exec(cmd, cwd="/workspace"), loop
            )
            try:
                return fut.result(timeout=120)
            except TimeoutError:
                fut.cancel()
                raise

        live_input = input_tmpl.model_copy(
            update={
                "workspace_dir": str(ws_root),
                "exec_command": _sync_exec_in_sandbox,
            }
        )

        raw_sub = await asyncio.to_thread(agent_port.solve, live_input)
        if isinstance(environment, SWEArkDockerEnvironment):
            await environment.apply_port_submission(raw_sub, sealing_mode)
        else:
            if snap_before is None:
                raise TrustedConfigError(
                    "Missing the initial local workspace snapshot",
                    code="missing_agent_start_snapshot",
                )
            comp_base = environment.resolve_container_path("/companions")
            writable_comp_roots = (
                {
                    child.name: child
                    for child in comp_base.iterdir()
                    if child.is_dir() and (stat.S_IMODE(child.lstat().st_mode) & 0o200)
                }
                if comp_base.is_dir()
                else {}
            )
            _apply_submission_to_physical_workspace(
                ws_root=ws_root,
                companion_roots=writable_comp_roots,
                initial_ws=snap_before.files,
                initial_modes=snap_before.modes,
                raw_sub=raw_sub,
                sealing_mode=sealing_mode,
            )

        has_sidecar = any(
            [
                raw_sub.decision is not None,
                raw_sub.rationale is not None,
                raw_sub.self_verified_noop,
                bool(raw_sub.self_verification_evidence),
                raw_sub.has_unresolved_merge_conflicts,
            ]
        )
        if has_sidecar:
            dec_doc = {
                "decision": raw_sub.decision,
                "rationale": raw_sub.rationale,
                "self_verified_noop": raw_sub.self_verified_noop,
                "self_verification_evidence": raw_sub.self_verification_evidence,
                "has_unresolved_merge_conflicts": raw_sub.has_unresolved_merge_conflicts,
            }
            if isinstance(environment, SWEArkDockerEnvironment):
                await environment.write_decision(canonical_json_bytes(dec_doc))
                return
            dec_path = environment.resolve_container_path(
                f"/logs/artifacts/{DECISION_RELPATH_IN_ARTIFACTS}"
            )
            dec_path.parent.mkdir(parents=True, exist_ok=True)
            dec_path.write_bytes(canonical_json_bytes(dec_doc))
