"""Offline Docker transport for SWE-Harbor with a stopped-container freeze.

A protocol adapter supplies an authorized public seed. Containers never mount
host paths. The stopped agent's filesystem is read once and only the reconciled
wire projection and logs are subsequently visible to Harbor.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import tarfile
import tempfile
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, override
from uuid import uuid4

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths
from harbor.swe_harbor.agent_bundle import (
    AGENT_BUNDLE_CONTAINER_ROOT,
    ResolvedAgentBundle,
    resolve_agent_bundle,
    stage_agent_bundle_for_copy,
)
from harbor.swe_harbor.contracts import (
    canonical_json_bytes,
    canonical_sha256,
    tree_and_mode_digest,
    validate_safe_relpath,
)
from harbor.swe_harbor.errors import FreezeIntegrityError, TrustedConfigError
from harbor.swe_harbor.manifest import (
    _MAX_WIRE_ENTRIES,
    _MAX_WIRE_TOTAL_BYTES,
    DECISION_RELPATH_IN_ARTIFACTS,
    EXPORT_CONTAINER_BASE,
    PATCHES_RELPATH_IN_ARTIFACTS,
    FreezeExecutionReceipt,
    RawRepoSnapshot,
    capture_host_directory_snapshot,
    materialize_wire_projection,
)
from harbor.swe_harbor.network import (
    DEFAULT_EGRESS_SIDECAR_IMAGE,
    NETWORK_PREFLIGHT_SCRIPT,
    AgentNetworkPolicy,
    NetworkPreflightResult,
    build_preflight_probe_spec,
    host_matches_allowlist,
    parse_preflight_probe_output,
    validate_agent_network_policy,
)

_WRITER_UID = 65532
_AGENT = f"{_WRITER_UID}:{_WRITER_UID}"
_ARCHIVE_LIMIT = _MAX_WIRE_TOTAL_BYTES + 4096 * _MAX_WIRE_ENTRIES
_PIN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]*@sha256:[0-9a-f]{64}")
_SIDECAR_READY_FILE = "/tmp/harbor-docker-egress-control-sidecar.ready"
_AGENT_WRITABLE_UPLOAD_PREFIXES = ("/installed-agent/", "/tmp/", "/logs/agent/")


def is_pinned_docker_image(image_ref: str) -> bool:
    return _PIN.fullmatch(image_ref) is not None


def _loopback_args(labels: dict[str, str] | None) -> tuple[str, ...]:
    """Mirror the builder's offline service alias from the pinned image."""
    key = "io.swe-ark.loopback-host"
    fixture = "io.swe-ark.workflow-fixture"
    if labels is not None and fixture in labels:
        if (
            labels.get(key) != "raw.githubusercontent.com"
            or labels[fixture]
            != "ab85f2a91cc9c2e3f9744d17c08a4015aed65635e2b9e5ccad2372881d9f0834"
        ):
            raise TrustedConfigError(
                "Unsupported offline service fixture", code="unsupported_loopback_host"
            )
        return ("--add-host=raw.githubusercontent.com:127.0.0.1",)
    if labels is None or key not in labels:
        return ()
    if labels[key] != "demo.robustperception.io":
        raise TrustedConfigError(
            "Unsupported offline service alias", code="unsupported_loopback_host"
        )
    return ("--add-host=demo.robustperception.io:127.0.0.1",)


def _absolute(path: str) -> str:
    if (
        not path.startswith("/")
        or path.startswith("//")
        or ".." in PurePosixPath(path).parts
        or "\0" in path
    ):
        raise ValueError(f"Invalid container path {path!r}")
    return PurePosixPath(path).as_posix()


def _extract_copy(
    archive: bytes,
    source: str,
    dest: Path,
    *,
    directory: bool,
    allow_links: bool = False,
    skip_unsafe_links: bool = False,
) -> None:
    """Read a docker cp tar without extracting device nodes, owners or hardlinks.

    All entries must share the requested root. Create links last, so a link
    can never become a destination parent during extraction.
    """
    expected = PurePosixPath(source).name
    seen: set[str] = set()
    links: list[tuple[Path, str]] = []
    size = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tf:
        for info in tf:
            name = info.name.rstrip("/")
            root, _, tail = name.partition("/")
            if root != expected or name in seen or (not directory and tail):
                raise FreezeIntegrityError(
                    "Invalid Docker archive entry", code="unsafe_archive_entry"
                )
            seen.add(name)
            size += info.size
            if size > _MAX_WIRE_TOTAL_BYTES:
                raise FreezeIntegrityError(
                    "Container snapshot exceeds byte limit", code="byte_limit_exceeded"
                )
            if len(seen) > _MAX_WIRE_ENTRIES + 1:
                raise FreezeIntegrityError(
                    "Too many container entries", code="entry_limit_exceeded"
                )
            if tail:
                validate_safe_relpath(tail, forbid_git=False)
            target = dest / tail if tail else dest
            if info.islnk():
                if skip_unsafe_links:
                    continue
                raise FreezeIntegrityError(
                    "Hardlink in Docker archive", code="unsafe_agent_hardlink"
                )
            if info.issym():
                if not allow_links or not tail or info.linkname.startswith("/"):
                    if skip_unsafe_links:
                        continue
                    raise FreezeIntegrityError(
                        "Symlink in Docker archive", code="unsafe_symlink"
                    )
                links.append((target, info.linkname))
            elif info.isdir() and directory:
                target.mkdir(parents=True, exist_ok=True)
            elif info.isfile() and (tail or not directory):
                target.parent.mkdir(parents=True, exist_ok=True)
                content = tf.extractfile(info)
                if content is None:
                    raise ValueError("Missing regular file data")
                with target.open("xb") as out:
                    shutil.copyfileobj(content, out)
                target.chmod(0o755 if info.mode & 0o111 else 0o644)
            else:
                if skip_unsafe_links:
                    continue
                raise FreezeIntegrityError(
                    "Special file in Docker archive", code="unsafe_agent_special_file"
                )
    if expected not in seen:
        raise FreezeIntegrityError(
            "Missing Docker archive root", code="missing_workspace_root"
        )
    for target, link in links:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(link)


class SWEHarborDockerEnvironment(BaseEnvironment):
    """One disposable container per agent or verifier, pinned and offline (or allowlisted for agent)."""

    capabilities: ClassVar[EnvironmentCapabilities] = EnvironmentCapabilities(
        disable_internet=True,
        network_allowlist=True,
        network_allowlist_hostnames=True,
        network_allowlist_ipv4_addresses=True,
        network_allowlist_ipv6_addresses=True,
        network_allowlist_ipv4_cidrs=True,
        network_allowlist_ipv6_cidrs=True,
        mounted=False,
    )
    is_fixture: ClassVar[bool] = False
    verifier_writer_uid: ClassVar[int] = _WRITER_UID

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("mounts") or kwargs.get("auto_mounting"):
            raise TrustedConfigError(
                "Docker trials cannot mount host paths", code="custom_mounts_rejected"
            )
        if "skip_network_preflight" in kwargs:
            raise TrustedConfigError(
                "skip_network_preflight is forbidden; live network preflight is mandatory",
                code="network_preflight_bypass_forbidden",
            )
        self._egress_sidecar_image: str = str(
            kwargs.pop("egress_sidecar_image", None) or DEFAULT_EGRESS_SIDECAR_IMAGE
        )
        raw_bundle = kwargs.pop("agent_bundle_path", None)
        self._agent_bundle_path: Path | None = (
            Path(raw_bundle).expanduser() if raw_bundle else None
        )
        raw_expected_sha = kwargs.pop("expected_agent_bundle_sha256", None)
        self._expected_agent_bundle_sha256: str = (
            str(raw_expected_sha).strip() if raw_expected_sha else ""
        )
        raw_preflight_urls = kwargs.pop("preflight_urls", None) or ()
        self._preflight_urls: tuple[str, ...] = tuple(str(u) for u in raw_preflight_urls)
        self._force_preflight_on_offline: bool = False
        self._raise_on_preflight_failure: bool = True
        self._agent_network_policy = AgentNetworkPolicy()
        self._agent_bundle_info: ResolvedAgentBundle | None = None
        self._network_preflight_result: NetworkPreflightResult | None = None
        if kwargs.get("network_policy") is None:
            task_cfg = kwargs.get("task_env_config")
            if task_cfg is not None:
                raw_m = getattr(
                    getattr(task_cfg, "network_mode", None),
                    "value",
                    getattr(task_cfg, "network_mode", None),
                )
                if raw_m == "allowlist":
                    kwargs["network_policy"] = NetworkPolicy(
                        network_mode=NetworkMode.ALLOWLIST,
                        allowed_hosts=list(getattr(task_cfg, "allowed_hosts", ()) or ()),
                    )
                elif raw_m == "no-network":
                    kwargs["network_policy"] = NetworkPolicy(
                        network_mode=NetworkMode.NO_NETWORK
                    )
        super().__init__(*args, **kwargs)
        # Numeric UID works across all task images regardless of /etc/passwd entries,
        # allowing BaseInstalledAgent config uploads to chown without root privileges.
        self.default_user = str(_WRITER_UID)
        self._name = f"swe-harbor-{uuid4().hex}"
        self._sidecar_name: str | None = None
        self._created = False
        self._sidecar_created = False
        self._stopped = False
        self._verifier = False
        self._service_hosts: tuple[str, ...] = ()
        self._history: list[dict[str, Any]] = []
        self._receipts: list[dict[str, Any]] = []
        self._temp: tempfile.TemporaryDirectory[str] | None = None
        self.root_dir: Path | None = None
        self._roots: dict[str, str] = {}

    def _is_verifier_role(self) -> bool:
        """Structural verifier-role check immune to Harbor's 63-char session_id truncation."""
        return bool(
            not getattr(self, "_enable_environment_dir_upload", True)
            or getattr(self, "environment_dir", Path()).name == "tests"
        )

    @contextlib.contextmanager
    @override
    def with_default_user(self, user: str | int | None):
        previous = self.default_user
        self.default_user = str(_WRITER_UID) if not self._verifier else user
        try:
            yield
        finally:
            self.default_user = previous

    @property
    def network_preflight_result(self) -> NetworkPreflightResult | None:
        return self._network_preflight_result

    @property
    def agent_bundle_info(self) -> ResolvedAgentBundle | None:
        return self._agent_bundle_info

    @staticmethod
    @override
    def type() -> str:
        return "swe_harbor_docker"

    @override
    def _validate_definition(self) -> None:
        cfg = self.task_env_config
        if not is_pinned_docker_image(cfg.docker_image or ""):
            raise TrustedConfigError(
                "Docker evaluation requires a pinned image",
                code="unpinned_production_image",
            )
        is_verifier_role = self._is_verifier_role()
        effective_preflight_urls = () if is_verifier_role else self._preflight_urls
        # Defer require_preflight_urls until start() so RegradeTrial can construct (without starting)
        # an agent environment for a historical host.docker.internal/CIDR task on another host.
        policy = validate_agent_network_policy(
            cfg.network_mode,
            cfg.allowed_hosts,
            effective_preflight_urls,
            is_verifier=is_verifier_role,
            require_preflight_urls=False,
            egress_sidecar_image=self._egress_sidecar_image,
        )
        # Ensure Trial's merged runtime policy never broadens beyond the fingerprinted task policy
        # (for instance, auto-adding an unapproved inference host for an installed agent).
        runtime_policy = getattr(self, "_network_policy", None)
        if runtime_policy is not None:
            rt_mode = getattr(runtime_policy, "network_mode", None)
            rt_hosts = tuple(getattr(runtime_policy, "allowed_hosts", ()) or ())
            if rt_mode == NetworkMode.PUBLIC:
                raise TrustedConfigError(
                    "Docker evaluation forbids public network access",
                    code="network_forbidden",
                )
            if policy.network_mode == "no-network":
                if rt_mode == NetworkMode.ALLOWLIST or rt_hosts:
                    raise TrustedConfigError(
                        f"Agent requires network hosts {list(rt_hosts)!r} but task policy is strictly 'no-network'; "
                        "explicitly enable agent allowlist mode to permit them",
                        code="unapproved_agent_network_host",
                    )
            elif rt_mode == NetworkMode.ALLOWLIST:
                extra = sorted(
                    h
                    for h in rt_hosts
                    if not host_matches_allowlist(h, policy.allowed_hosts)
                )
                if extra:
                    raise TrustedConfigError(
                        f"Unapproved inference host(s) {extra!r} not present in configured allowed_hosts {list(policy.allowed_hosts)!r}",
                        code="unapproved_agent_network_host",
                    )
        self._agent_network_policy = policy
        if is_verifier_role:
            self._agent_bundle_info = None
        elif self._agent_bundle_path is not None:
            resolved_bundle = resolve_agent_bundle(self._agent_bundle_path)
            if (
                self._expected_agent_bundle_sha256
                and resolved_bundle.bundle_sha256 != self._expected_agent_bundle_sha256
            ):
                raise TrustedConfigError(
                    f"Agent bundle digest {resolved_bundle.bundle_sha256} disagrees with committed "
                    f"expected_agent_bundle_sha256 {self._expected_agent_bundle_sha256}",
                    code="agent_bundle_digest_mismatch",
                )
            self._agent_bundle_info = resolved_bundle

    @abstractmethod
    def stage_public_seed(self, root: Path) -> dict[str, str] | None:
        """Populate root, returning writable repo locations, or None for a verifier."""
        ...

    async def _docker(
        self,
        *args: str,
        stdin: bytes | None = None,
        check: bool = True,
        timeout: float | None = 120,
        limit: int = 16 * 1024 * 1024,
    ) -> tuple[int, bytes, bytes]:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            *args,
            stdin=asyncio.subprocess.PIPE
            if stdin is not None
            else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def read(stream: asyncio.StreamReader | None, cap: int) -> bytes:
            if stream is None:
                raise RuntimeError("Missing Docker output stream")
            result = bytearray()
            while chunk := await stream.read(65536):
                if len(result) + len(chunk) > cap:
                    raise FreezeIntegrityError(
                        "Docker output exceeds transfer limit",
                        code="byte_limit_exceeded",
                    )
                result.extend(chunk)
            return bytes(result)

        async def write() -> None:
            if proc.stdin is not None and stdin is not None:
                proc.stdin.write(stdin)
                await proc.stdin.drain()
                proc.stdin.close()

        try:
            async with asyncio.timeout(timeout), asyncio.TaskGroup() as tg:
                out = tg.create_task(read(proc.stdout, limit))
                err = tg.create_task(read(proc.stderr, 8 * 1024 * 1024))
                tg.create_task(write())
                rc = await proc.wait()
        except BaseException:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.communicate()
            raise
        if check and rc:
            raise RuntimeError(
                f"Docker {args[0]} failed ({rc}): {err.result()[-2048:].decode(errors='replace')}"
            )
        return rc, out.result(), err.result()

    async def _bootstrap(self, command: str) -> None:
        await self._docker(
            "exec",
            "--user",
            "0:0",
            "--workdir",
            "/",
            self._name,
            "/bin/sh",
            "-ec",
            command,
        )

    async def write_agent_data(self, script: str, data: bytes) -> None:
        """Run an adapter's fixed input decoder under the same UID as the agent."""
        if self._stopped or self._verifier or not self._created:
            raise RuntimeError("Agent workspace is unavailable")
        await self._docker(
            "exec",
            "-i",
            "--user",
            _AGENT,
            "--workdir",
            "/",
            self._name,
            "python3",
            "-I",
            "-c",
            script,
            stdin=data,
        )

    @override
    async def start(self, force_build: bool) -> None:
        if self._created or self._stopped or force_build:
            raise TrustedConfigError(
                "Use a fresh environment and a prebuilt image",
                code="invalid_docker_lifecycle",
            )
        self._temp = tempfile.TemporaryDirectory(prefix="swe_docker_")
        try:
            seed = Path(self._temp.name) / "seed"
            seed.mkdir()
            roots = self.stage_public_seed(seed)
            self._verifier = roots is None
            self._roots = roots or {}
            if self._verifier:
                validate_agent_network_policy(
                    getattr(self.task_env_config, "network_mode", "no-network"),
                    getattr(self.task_env_config, "allowed_hosts", ()),
                    (),
                    is_verifier=True,
                )
                self._agent_bundle_info = None
                self._preflight_urls = ()
            image = str(self.task_env_config.docker_image)
            _, info, _ = await self._docker("image", "inspect", image)
            spec = json.loads(info)[0]
            if spec["Config"].get("Volumes") or spec["Os"] != "linux":
                raise TrustedConfigError(
                    "Use a Linux image without volumes", code="unsupported_docker_image"
                )
            self._service_hosts = _loopback_args(spec["Config"].get("Labels"))
            net_policy = getattr(self, "_agent_network_policy", AgentNetworkPolicy())
            if not self._verifier and net_policy.uses_egress_sidecar:
                # Enforce require_preflight_urls right before starting any live allowlist container.
                net_policy = validate_agent_network_policy(
                    net_policy.network_mode,
                    net_policy.allowed_hosts,
                    net_policy.preflight_urls,
                    is_verifier=False,
                    require_preflight_urls=True,
                    egress_sidecar_image=net_policy.egress_sidecar_image,
                )
                self._agent_network_policy = net_policy
                await self._start_egress_sidecar()
            await self._create_container()
            if roots is not None:
                await self._docker("cp", f"{seed}/.", f"{self._name}:/")
                writable = " ".join(shlex.quote(_absolute(p)) for p in roots.values())
                await self._bootstrap(f"chown -R 65532:65532 -- {writable}")
                await self.check_public_seed(seed)
                # Run mandatory network preflight BEFORE installing any agent bundle so a bundle
                # can never shadow system python3 or spoof preflight results.
                if net_policy.uses_egress_sidecar or getattr(
                    self, "_force_preflight_on_offline", False
                ):
                    await self._run_network_preflight(
                        raise_on_failure=getattr(
                            self, "_raise_on_preflight_failure", True
                        )
                    )
                bundle_info = getattr(self, "_agent_bundle_info", None)
                if bundle_info is not None:
                    await self._install_agent_bundle(bundle_info)
        except BaseException:
            await asyncio.shield(self.stop(delete=True))
            raise

    async def _start_egress_sidecar(self) -> None:
        sidecar_img = self._agent_network_policy.egress_sidecar_image
        rc, _, _ = await self._docker("image", "inspect", sidecar_img, check=False)
        if rc != 0:
            raise TrustedConfigError(
                f"Egress control sidecar image {sidecar_img!r} is not available locally. "
                "Build it with: docker build -t "
                f"{sidecar_img} src/harbor/environments/docker/harbor-docker-egress-control-sidecar",
                code="missing_egress_sidecar_image",
            )
        sidecar_name = f"{self._name}-egress"
        self._sidecar_name = sidecar_name
        self._sidecar_created = True
        extra_hosts = list(self._service_hosts)
        if self._agent_network_policy.needs_host_gateway:
            extra_hosts.append("--add-host=host.docker.internal:host-gateway")
        await self._docker(
            "run",
            "-d",
            "--init",
            "--name",
            sidecar_name,
            "--label",
            "swe-harbor.trial=true",
            "--pull",
            "never",
            "--no-healthcheck",
            "--entrypoint",
            "/opt/egress-sidecar/entrypoint.sh",
            "--cap-add",
            "NET_ADMIN",
            "--cap-add",
            "NET_RAW",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "128",
            "--memory",
            "256m",
            "--cpus",
            "1",
            *extra_hosts,
            "--env",
            "EGRESS_CONTROL_INITIAL_NETWORK_MODE=allowlist",
            "--env",
            f"EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS={' '.join(self._agent_network_policy.allowed_hosts)}",
            sidecar_img,
        )
        deadline = asyncio.get_running_loop().time() + 15.0
        while True:
            rc_ready, _, _ = await self._docker(
                "exec", sidecar_name, "test", "-f", _SIDECAR_READY_FILE, check=False
            )
            if rc_ready == 0:
                return
            _, state_raw, _ = await self._docker(
                "inspect", "--format", "{{json .State}}", sidecar_name, check=False
            )
            running = True
            try:
                running = bool(json.loads(state_raw).get("Running"))
            except ValueError:
                running = False
            if not running or asyncio.get_running_loop().time() >= deadline:
                _, logs_out, logs_err = await self._docker(
                    "logs", sidecar_name, check=False
                )
                detail = (logs_err or logs_out).decode(errors="replace").strip()[-500:]
                raise TrustedConfigError(
                    f"Egress control sidecar failed to become ready: {detail or 'timeout'}",
                    code="egress_sidecar_not_ready",
                )
            await asyncio.sleep(0.2)

    async def _install_agent_bundle(self, bundle: ResolvedAgentBundle) -> None:
        assert self._temp is not None
        staged = Path(self._temp.name) / "agent_bundle"
        stage_agent_bundle_for_copy(bundle, staged)
        # Re-validate and re-hash the materialized staging directory to close any host TOCTOU gap.
        staged_resolved = resolve_agent_bundle(staged)
        expected_sha = (
            getattr(self, "_expected_agent_bundle_sha256", "") or bundle.bundle_sha256
        )
        if staged_resolved.bundle_sha256 != expected_sha:
            raise TrustedConfigError(
                f"Staged agent bundle digest {staged_resolved.bundle_sha256} changed from expected {expected_sha}",
                code="agent_bundle_digest_mismatch",
            )
        await self._bootstrap(
            f"rm -rf {AGENT_BUNDLE_CONTAINER_ROOT} && mkdir -p {AGENT_BUNDLE_CONTAINER_ROOT}"
        )
        await self._docker(
            "cp", f"{staged}/.", f"{self._name}:{AGENT_BUNDLE_CONTAINER_ROOT}"
        )
        # Refuse to overwrite pre-existing system binaries in /usr/local/bin.
        link_steps = []
        for name in staged_resolved.bin_names:
            src_bin = shlex.quote(f"{AGENT_BUNDLE_CONTAINER_ROOT}/bin/{name}")
            dst_bin = shlex.quote(f"/usr/local/bin/{name}")
            link_steps.append(
                f"if [ -e {dst_bin} ] && [ ! -L {dst_bin} ]; then "
                f"echo 'refusing to overwrite pre-existing system binary {name}' >&2; exit 2; fi; "
                f"ln -sf -- {src_bin} {dst_bin}"
            )
        await self._bootstrap(
            f"chown -R 0:0 {AGENT_BUNDLE_CONTAINER_ROOT} "
            f"&& chmod -R a+rX,go-w {AGENT_BUNDLE_CONTAINER_ROOT} "
            f"&& mkdir -p /usr/local/bin && {'; '.join(link_steps)}"
        )
        checks = " && ".join(
            f"test -x {shlex.quote(f'/usr/local/bin/{name}')}"
            for name in staged_resolved.bin_names
        )
        rc, out, err = await self._docker(
            "exec",
            "--user",
            _AGENT,
            "--workdir",
            "/workspace",
            self._name,
            "/bin/sh",
            "-ec",
            checks,
            check=False,
            timeout=15,
        )
        if rc != 0:
            detail = (err or out).decode(errors="replace").strip()
            raise TrustedConfigError(
                f"Injected agent bundle binaries are not executable as UID {_WRITER_UID}: {detail}",
                code="agent_bundle_not_executable",
            )

    async def _run_network_preflight(
        self, *, raise_on_failure: bool = True
    ) -> NetworkPreflightResult:
        loopback_hosts = [
            arg.removeprefix("--add-host=").split(":", 1)[0]
            for arg in self._service_hosts
            if arg.startswith("--add-host=")
        ]
        spec = build_preflight_probe_spec(
            self._agent_network_policy,
            loopback_hosts=loopback_hosts,
        )
        rc, out, err = await self._docker(
            "exec",
            "-i",
            "--user",
            _AGENT,
            "--workdir",
            "/workspace",
            self._name,
            "python3",
            "-I",
            "-c",
            NETWORK_PREFLIGHT_SCRIPT,
            stdin=canonical_json_bytes(spec),
            check=False,
            timeout=30,
        )
        result = parse_preflight_probe_output(
            policy=self._agent_network_policy,
            stdout=out.decode(errors="replace"),
            stderr=err.decode(errors="replace"),
            return_code=rc,
            expected_spec=spec,
        )
        self._network_preflight_result = result
        if raise_on_failure and not result.passed:
            raise TrustedConfigError(
                f"Agent network preflight failed: {result.error}",
                code="network_preflight_failed",
            )
        return result

    async def _create_container(self) -> None:
        cfg = self.task_env_config
        image = str(cfg.docker_image)
        caps = [
            "--cap-add",
            "CHOWN",
            "--cap-add",
            "DAC_OVERRIDE",
            "--cap-add",
            "FOWNER",
        ]
        sidecar_name = getattr(self, "_sidecar_name", None)
        if sidecar_name is not None and not self._verifier:
            network_args = ["--network", f"container:{sidecar_name}"]
        else:
            network_args = ["--network", "none", *self._service_hosts]
        self._created = True
        await self._docker(
            "create",
            "--name",
            self._name,
            "--label",
            "swe-harbor.trial=true",
            *network_args,
            "--pull",
            "never",
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            *caps,
            "--pids-limit",
            "512",
            "--memory",
            f"{cfg.memory_mb or 4096}m",
            "--cpus",
            str(cfg.cpus or 2),
            "--no-healthcheck",
            "--user",
            _AGENT,
            "--workdir",
            "/",
            "--entrypoint",
            "/bin/sh",
            image,
            "-c",
            "exec sleep infinity",
        )
        await self._docker("start", self._name)
        await self._bootstrap(
            "rm -rf /workspace /companions /inputs /tests /solution /logs /tmp/.swe_harbor_export /installed-agent; "
            "mkdir -p /workspace /companions /inputs /tests /solution /logs/agent /logs/verifier /logs/artifacts /tmp/swe-home /installed-agent; "
            "chown -R 65532:65532 /tmp/swe-home /logs /installed-agent"
        )

    async def _remove_container(self) -> None:
        errors: list[str] = []
        if self._created:
            try:
                rc, _, err = await self._docker(
                    "rm", "-f", "-v", self._name, check=False
                )
                self._created = False
                if rc and b"No such container" not in err:
                    errors.append(f"Failed to remove {self._name}: {err!r}")
            except Exception as exc:  # noqa: BLE001
                self._created = False
                errors.append(f"Failed to remove {self._name}: {exc}")
        if getattr(self, "_sidecar_created", False) and (
            sidecar_name := getattr(self, "_sidecar_name", None)
        ) is not None:
            try:
                rc_s, _, err_s = await self._docker(
                    "rm", "-f", "-v", sidecar_name, check=False
                )
                self._sidecar_created = False
                self._sidecar_name = None
                if rc_s and b"No such container" not in err_s:
                    errors.append(f"Failed to remove sidecar: {err_s!r}")
            except Exception as exc:  # noqa: BLE001
                self._sidecar_created = False
                self._sidecar_name = None
                errors.append(f"Failed to remove sidecar: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))

    async def begin_execution_group(self) -> None:
        """Start each group from the pinned image, discarding all writable layers.

        The initial verifier receives the wire upload. Neither that material
        nor any state written outside a previous group's workspace is inherited.
        """
        if not self._verifier or self._stopped or not self._created:
            raise RuntimeError("Verifier unavailable for group staging")
        await self._remove_container()
        self._name = f"swe-harbor-{uuid4().hex}"
        await self._create_container()

    async def check_public_seed(self, seed: Path) -> None:
        """Hook for checking protocol-specific Git views before agent access."""

    async def stop_group_writers(self) -> None:
        """Kill the entire verifier PID namespace before inspecting shared paths."""
        if not self._verifier or self._stopped or not self._created:
            raise RuntimeError("Verifier unavailable for group cleanup")
        await self._docker("restart", "--timeout", "0", self._name)

    async def _kill(self) -> None:
        if not self._stopped:
            # Always kill the agent container BEFORE the egress sidecar so a teardown trap
            # on the sidecar can never open a fail-open window while the agent is still alive.
            try:
                await self._docker("kill", self._name, check=False)
            finally:
                if getattr(self, "_sidecar_created", False) and (
                    sidecar_name := getattr(self, "_sidecar_name", None)
                ) is not None:
                    await self._docker("kill", sidecar_name, check=False)
            self._stopped = True
        _, state, _ = await self._docker(
            "inspect", "--format", "{{json .State}}", self._name
        )
        status = json.loads(state)
        if status["Running"] or status["Pid"] or status["Status"] != "exited":
            raise FreezeIntegrityError(
                "Agent writers still running", code="writers_not_stopped"
            )

    @override
    async def stop(self, delete: bool) -> None:
        # Never retain answer material in the daemon, even after cancellation.
        try:
            await self._remove_container()
        finally:
            self._stopped = True
            self.root_dir = None
            if self._temp:
                # Restore write bits on non-symlink directories (e.g. read-only 0555 dirs in agent bundles)
                # so cleanup never leaks /tmp/swe_docker_* on PermissionError.
                for folder, _, _ in os.walk(
                    self._temp.name, topdown=False, followlinks=False
                ):
                    dp = Path(folder)
                    if not dp.is_symlink():
                        with contextlib.suppress(OSError):
                            os.chmod(dp, 0o700)
                self._temp.cleanup()
                self._temp = None

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._stopped or not self._created:
            raise RuntimeError("Docker environment is stopped")
        is_admin = self._verifier and user in {"root", 0, "0"}
        effective = "0:0" if is_admin else _AGENT
        merged = (
            self._merge_env(env)
            if not self._verifier
            else {**self._persistent_env, **(env or {})}
        )
        values = {
            "HOME": "/tmp/swe-home",
            "PYTHONDONTWRITEBYTECODE": "1",
            **(merged or {}),
        }
        options = [arg for k, v in values.items() for arg in ("--env", f"{k}={v}")]
        try:
            rc, out, err = await self._docker(
                "exec",
                "--user",
                effective,
                "--workdir",
                _absolute(cwd or "/workspace"),
                *options,
                self._name,
                "/bin/bash",
                "--noprofile",
                "--norc",
                "-c",
                command,
                check=False,
                timeout=timeout_sec
                if timeout_sec is not None
                else (600 if self._verifier else None),
                limit=2 * _ARCHIVE_LIMIT if is_admin else 16 * 1024 * 1024,
            )
        except BaseException:
            await self._kill()
            raise
        if not self._verifier:
            self._history.append({"cmd": command, "rc": rc, "cwd": cwd})
        return ExecResult(
            return_code=rc,
            stdout=out.decode(errors="replace"),
            stderr=err.decode(errors="replace"),
        )

    async def _copy_out(
        self,
        source: str,
        target: Path,
        *,
        directory: bool,
        links: bool = False,
        skip_unsafe_links: bool = False,
    ) -> None:
        src = _absolute(source)
        _, data, _ = await self._docker(
            "cp", f"{self._name}:{src}", "-", limit=_ARCHIVE_LIMIT
        )
        _extract_copy(
            data,
            src,
            target,
            directory=directory,
            allow_links=links,
            skip_unsafe_links=skip_unsafe_links,
        )

    @staticmethod
    def _agent_upload_prefix_and_rel(dst: str, *, allow_root: bool = False) -> tuple[str, str]:
        for prefix in _AGENT_WRITABLE_UPLOAD_PREFIXES:
            root = prefix.rstrip("/")
            if allow_root and dst == root:
                return root, ""
            if dst.startswith(prefix):
                rel = dst.removeprefix(prefix)
                if rel:
                    validate_safe_relpath(rel, forbid_git=False)
                return root, rel
        raise TrustedConfigError(
            f"Agent container upload path {dst!r} is outside allowed agent runtime directories {_AGENT_WRITABLE_UPLOAD_PREFIXES}",
            code="unsafe_agent_upload_path",
        )

    @override
    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        dst = _absolute(target_path)
        if self._stopped:
            raise RuntimeError("Upload after freeze")
        if self._verifier:
            await self._bootstrap(
                f"mkdir -p -- {shlex.quote(str(PurePosixPath(dst).parent))}"
            )
            await self._docker(
                "cp", str(Path(source_path).resolve()), f"{self._name}:{dst}"
            )
            return

        # Agent container uploads stream directly as UID 65532 with O_NOFOLLOW/lstat checks
        # (never root docker cp or root chown) so symlinks cannot hijack root-owned files.
        prefix_root, rel_dst = self._agent_upload_prefix_and_rel(dst, allow_root=False)
        data = Path(source_path).resolve().read_bytes()
        await self._docker(
            "exec",
            "-i",
            "--user",
            _AGENT,
            "--workdir",
            "/",
            self._name,
            "python3",
            "-I",
            "-c",
            _AGENT_SAFE_WRITE_FILE,
            prefix_root,
            rel_dst,
            stdin=data,
        )

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        dst = _absolute(target_dir)
        if self.root_dir is not None and dst == "/logs/agent":
            # Harbor persists the host-side agent logs after AGENT_END. They
            # already exist on the host and cannot enter the frozen submission.
            return
        if self._stopped:
            raise RuntimeError("Upload after freeze")
        if self._verifier:
            await self._bootstrap(f"mkdir -p -- {shlex.quote(dst)}")
            await self._docker(
                "cp", f"{Path(source_dir).resolve()}/.", f"{self._name}:{dst}"
            )
            return

        prefix_root, rel_dst = self._agent_upload_prefix_and_rel(dst, allow_root=True)
        src_root = Path(source_dir).resolve()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tf:
            for folder, dirs, fnames in os.walk(
                src_root, topdown=True, followlinks=False
            ):
                dirs.sort()
                fnames.sort()
                parent = Path(folder)
                for fn in fnames:
                    fp = parent / fn
                    st = fp.lstat()
                    if not stat.S_ISREG(st.st_mode):
                        raise TrustedConfigError(
                            f"Non-regular file rejected in agent upload_dir: {fp}",
                            code="unsafe_agent_upload_path",
                        )
                    rel_f = validate_safe_relpath(
                        fp.relative_to(src_root).as_posix(), forbid_git=False
                    )
                    raw_b = fp.read_bytes()
                    info = tarfile.TarInfo(name=rel_f)
                    info.size = len(raw_b)
                    info.mode = 0o755 if (st.st_mode & 0o111) else 0o644
                    tf.addfile(info, io.BytesIO(raw_b))
        await self._docker(
            "exec",
            "-i",
            "--user",
            _AGENT,
            "--workdir",
            "/",
            self._name,
            "python3",
            "-I",
            "-c",
            _AGENT_SAFE_WRITE_TAR,
            prefix_root,
            rel_dst,
            stdin=buf.getvalue(),
        )

    def _frozen_path(self, source: str) -> Path:
        if self.root_dir is None:
            raise RuntimeError("No frozen workspace")
        source = _absolute(source)
        if not source.startswith(("/logs/", EXPORT_CONTAINER_BASE + "/")):
            raise ValueError(f"Undeclared frozen source {source!r}")
        return self.root_dir / source.lstrip("/")

    @override
    async def is_dir(self, path: str, user: str | int | None = None) -> bool:
        if self.root_dir is not None:
            return self._frozen_path(path).is_dir()
        return await super().is_dir(path, user=user)

    @override
    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.root_dir is not None:
            shutil.copyfile(self._frozen_path(source_path), target)
        else:
            with tempfile.TemporaryDirectory() as d:
                tmp = Path(d) / "file"
                await self._copy_out(source_path, tmp, directory=False)
                shutil.copyfile(tmp, target)

    @override
    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        if self.root_dir is not None:
            preserve_links = _absolute(source_dir) == "/logs/agent"
            shutil.copytree(
                self._frozen_path(source_dir),
                target_dir,
                symlinks=preserve_links,
                dirs_exist_ok=True,
            )
        else:
            with tempfile.TemporaryDirectory() as d:
                tmp = Path(d) / "data"
                await self._copy_out(source_dir, tmp, directory=True)
                shutil.copytree(tmp, target_dir, dirs_exist_ok=True)

    @override
    async def download_dir_with_exclusions(
        self, *, source_dir: str, target_dir: Path | str, exclude: list[str]
    ) -> None:
        if self.root_dir is not None and source_dir.startswith(
            EXPORT_CONTAINER_BASE + "/"
        ):
            # capture_host_directory_snapshot already applies untracked exclusions.
            await self.download_dir(source_dir, target_dir)
            return
        await super().download_dir_with_exclusions(
            source_dir=source_dir, target_dir=target_dir, exclude=exclude
        )

    async def stop_writers_and_snapshot(
        self,
        *,
        writable_repo_roots: dict[str, str],
        excluded_untracked_dirs: dict[str, tuple[str, ...]],
        start_trees: dict[str, dict[str, bytes]],
        export_base_dir: str = EXPORT_CONTAINER_BASE,
    ) -> tuple[dict[str, RawRepoSnapshot], bytes | None, FreezeExecutionReceipt]:
        if (
            self._verifier
            or not self._temp
            or self.root_dir
            or self._roots != writable_repo_roots
            or export_base_dir != EXPORT_CONTAINER_BASE
        ):
            raise FreezeIntegrityError(
                "Invalid agent snapshot request", code="invalid_freeze_request"
            )
        await self._kill()
        staging = Path(self._temp.name)
        frozen = staging / "frozen"
        frozen.mkdir()
        snapshots = {}
        for alias, croot in sorted(writable_repo_roots.items()):
            validate_safe_relpath(alias, forbid_git=True)
            path = staging / "repos" / alias
            await self._copy_out(croot, path, directory=True, links=True)
            snap = capture_host_directory_snapshot(
                path,
                excluded_dirs=excluded_untracked_dirs.get(alias, ()),
                start_tree=start_trees[alias],
            )
            snapshots[alias] = snap
            materialize_wire_projection(
                frozen / export_base_dir.lstrip("/") / alias, snap.files, snap.modes
            )
        # Copy /logs/artifacts strictly without symlinks; copy /logs/agent separately
        # and strip any symlink escaping /logs/agent so agent logs cannot leak host paths.
        (frozen / "logs").mkdir(parents=True, exist_ok=True)
        await self._copy_out(
            "/logs/artifacts",
            frozen / "logs" / "artifacts",
            directory=True,
            links=False,
        )
        agent_logs_dir = frozen / "logs" / "agent"
        await self._copy_out(
            "/logs/agent",
            agent_logs_dir,
            directory=True,
            links=True,
            skip_unsafe_links=True,
        )
        agent_logs_root = agent_logs_dir.resolve()
        for entry in list(agent_logs_dir.rglob("*")):
            if entry.is_symlink():
                try:
                    resolved_target = entry.resolve(strict=False)
                except (OSError, RuntimeError):
                    entry.unlink()
                    continue
                if not resolved_target.is_relative_to(agent_logs_root):
                    entry.unlink()

        def artifact(name: str) -> bytes | None:
            file = frozen / "logs/artifacts" / name
            return file.read_bytes() if file.is_file() else None

        primary = snapshots["primary"]
        final_digest = tree_and_mode_digest(primary.files, primary.modes)
        receipts = tuple(
            r
            for r in self._receipts
            if r.get("tree_digest_after") == final_digest
            and r.get("tree_digest_before") == final_digest
        )
        self.root_dir = frozen
        return (
            snapshots,
            artifact(DECISION_RELPATH_IN_ARTIFACTS),
            FreezeExecutionReceipt(
                verified_agent_self_test=bool(receipts),
                self_test_receipts=receipts,
                agent_exec_commands_digest=canonical_sha256(self._history)
                if self._history
                else "",
                raw_patches_bytes=artifact(PATCHES_RELPATH_IN_ARTIFACTS),
            ),
        )


_AGENT_SAFE_WRITE_FILE = r"""
import os, stat, sys, tempfile
from pathlib import Path

prefix = Path(sys.argv[1])
rel = sys.argv[2]
data = sys.stdin.buffer.read()

if not prefix.is_dir() or prefix.is_symlink():
    raise SystemExit(f"unsafe upload root: {prefix}")

cur = prefix
parts = [p for p in rel.split("/") if p]
if not parts or any(p in {".", ".."} for p in parts):
    raise SystemExit(f"unsafe relative upload path: {rel!r}")

for seg in parts[:-1]:
    nxt = cur / seg
    try:
        st = nxt.lstat()
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise SystemExit(f"symlink or non-dir component rejected: {nxt}")
    except FileNotFoundError:
        os.mkdir(nxt, 0o700)
    cur = nxt

dst = cur / parts[-1]
try:
    st_dst = dst.lstat()
    if stat.S_ISLNK(st_dst.st_mode) or stat.S_ISDIR(st_dst.st_mode):
        raise SystemExit(f"refusing to overwrite symlink or directory: {dst}")
except FileNotFoundError:
    pass

fd, tmp_name = tempfile.mkstemp(prefix=".swe_up_", dir=str(cur))
try:
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        os.fchmod(fh.fileno(), 0o600)
    os.replace(tmp_name, dst)
except BaseException:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
"""

_AGENT_SAFE_WRITE_TAR = r"""
import io, os, stat, sys, tarfile, tempfile
from pathlib import Path

prefix = Path(sys.argv[1])
rel = sys.argv[2]
raw = sys.stdin.buffer.read()

if not prefix.is_dir() or prefix.is_symlink():
    raise SystemExit(f"unsafe upload root: {prefix}")

def ensure_dir(base: Path, rel_path: str) -> Path:
    cur = base
    for seg in [p for p in rel_path.split("/") if p]:
        if seg in {".", ".."}:
            raise SystemExit(f"unsafe relative dir segment: {rel_path!r}")
        nxt = cur / seg
        try:
            st = nxt.lstat()
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise SystemExit(f"symlink or non-dir component rejected: {nxt}")
        except FileNotFoundError:
            os.mkdir(nxt, 0o700)
        cur = nxt
    return cur

dest_root = ensure_dir(prefix, rel) if rel else prefix
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
    for info in tf:
        if not info.isfile():
            raise SystemExit(f"non-regular tar entry rejected: {info.name!r}")
        parts = [p for p in info.name.split("/") if p]
        if not parts or any(p in {".", ".."} for p in parts):
            raise SystemExit(f"unsafe tar path: {info.name!r}")
        parent = ensure_dir(dest_root, "/".join(parts[:-1])) if len(parts) > 1 else dest_root
        dst = parent / parts[-1]
        try:
            st_dst = dst.lstat()
            if stat.S_ISLNK(st_dst.st_mode) or stat.S_ISDIR(st_dst.st_mode):
                raise SystemExit(f"refusing to overwrite symlink or directory: {dst}")
        except FileNotFoundError:
            pass
        fobj = tf.extractfile(info)
        if fobj is None:
            raise SystemExit(f"missing data for {info.name!r}")
        fd, tmp_name = tempfile.mkstemp(prefix=".swe_up_", dir=str(parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(fobj.read())
                os.fchmod(fh.fileno(), 0o755 if (info.mode & 0o111) else 0o644)
            os.replace(tmp_name, dst)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
"""


class _PreflightProbeDockerEnvironment(SWEHarborDockerEnvironment):
    @override
    def _is_verifier_role(self) -> bool:
        return False

    @override
    def stage_public_seed(self, root: Path) -> dict[str, str] | None:
        (root / "workspace").mkdir(parents=True, exist_ok=True)
        return {"primary": "/workspace"}


async def run_docker_network_preflight(
    *,
    image_ref: str,
    network_mode: str = "allowlist",
    allowed_hosts: Sequence[str] = (),
    preflight_urls: Sequence[str] = (),
    agent_bundle_path: str | Path | None = None,
    egress_sidecar_image: str = DEFAULT_EGRESS_SIDECAR_IMAGE,
    raise_on_probe_failure: bool = True,
) -> dict[str, Any]:
    """Spin up a disposable pinned agent container and prove network blocking, allowlist reachability, and bundle execution."""
    policy = validate_agent_network_policy(
        network_mode,
        allowed_hosts,
        preflight_urls,
        is_verifier=False,
        require_preflight_urls=True,
        egress_sidecar_image=egress_sidecar_image,
    )
    with tempfile.TemporaryDirectory(prefix="swe_hb_preflight_") as td:
        root = Path(td)
        env_dir = root / "environment"
        env_dir.mkdir(parents=True, exist_ok=True)
        tpaths = TrialPaths(trial_dir=root / "trial")
        tpaths.mkdir()
        task_env_cfg = EnvironmentConfig(
            docker_image=image_ref,
            network_mode=(
                NetworkMode.ALLOWLIST
                if policy.network_mode == "allowlist"
                else NetworkMode.NO_NETWORK
            ),
            allowed_hosts=list(policy.allowed_hosts),
        )
        env = _PreflightProbeDockerEnvironment(
            environment_dir=env_dir,
            environment_name="swe-preflight",
            session_id=f"preflight-{uuid4().hex[:12]}",
            trial_paths=tpaths,
            task_env_config=task_env_cfg,
            egress_sidecar_image=policy.egress_sidecar_image,
            agent_bundle_path=agent_bundle_path,
            preflight_urls=policy.preflight_urls,
        )
        env._force_preflight_on_offline = True
        env._raise_on_preflight_failure = raise_on_probe_failure
        try:
            await env.start(force_build=False)
            preflight = env.network_preflight_result
            assert preflight is not None
            bundle_info = env.agent_bundle_info
            return {
                "ok": preflight.passed,
                "image_ref": image_ref,
                "policy": policy.model_dump(mode="json"),
                "preflight": preflight.model_dump(mode="json"),
                "agent_bundle": (
                    bundle_info.model_dump(mode="json")
                    if bundle_info is not None
                    else None
                ),
            }
        finally:
            await asyncio.shield(env.stop(delete=True))
