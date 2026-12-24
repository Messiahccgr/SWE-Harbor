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
import re
import shlex
import shutil
import tarfile
import tempfile
from abc import abstractmethod
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, override
from uuid import uuid4

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.swe_harbor.contracts import (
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

_WRITER_UID = 65532
_AGENT = f"{_WRITER_UID}:{_WRITER_UID}"
_ARCHIVE_LIMIT = _MAX_WIRE_TOTAL_BYTES + 4096 * _MAX_WIRE_ENTRIES
_PIN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]*@sha256:[0-9a-f]{64}")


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
                raise FreezeIntegrityError(
                    "Hardlink in Docker archive", code="unsafe_agent_hardlink"
                )
            if info.issym():
                if not allow_links or not tail or info.linkname.startswith("/"):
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
    """One disposable container per agent or verifier, pinned and offline."""

    capabilities: ClassVar[EnvironmentCapabilities] = EnvironmentCapabilities(
        disable_internet=True, mounted=False
    )
    is_fixture: ClassVar[bool] = False
    verifier_writer_uid: ClassVar[int] = _WRITER_UID

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("mounts") or kwargs.get("auto_mounting"):
            raise TrustedConfigError(
                "Docker trials cannot mount host paths", code="custom_mounts_rejected"
            )
        super().__init__(*args, **kwargs)
        self._name = f"swe-harbor-{uuid4().hex}"
        self._created = False
        self._stopped = False
        self._verifier = False
        self._service_hosts: tuple[str, ...] = ()
        self._history: list[dict[str, Any]] = []
        self._receipts: list[dict[str, Any]] = []
        self._temp: tempfile.TemporaryDirectory[str] | None = None
        self.root_dir: Path | None = None
        self._roots: dict[str, str] = {}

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
        if getattr(cfg.network_mode, "value", cfg.network_mode) != "no-network":
            raise TrustedConfigError(
                "Docker evaluation requires no-network", code="network_forbidden"
            )

    @abstractmethod
    def stage_public_seed(self, root: Path) -> dict[str, str] | None:
        """Populate root, returning writable repo locations, or None for a verifier."""
        ...

    async def _docker(
        self,
        *args: str,
        stdin: bytes | None = None,
        check: bool = True,
        timeout: float = 120,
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
            image = str(self.task_env_config.docker_image)
            _, info, _ = await self._docker("image", "inspect", image)
            spec = json.loads(info)[0]
            if spec["Config"].get("Volumes") or spec["Os"] != "linux":
                raise TrustedConfigError(
                    "Use a Linux image without volumes", code="unsupported_docker_image"
                )
            self._service_hosts = _loopback_args(spec["Config"].get("Labels"))
            await self._create_container()
            if roots is not None:
                await self._docker("cp", f"{seed}/.", f"{self._name}:/")
                writable = " ".join(shlex.quote(_absolute(p)) for p in roots.values())
                await self._bootstrap(f"chown -R 65532:65532 -- {writable}")
                await self.check_public_seed(seed)
        except BaseException:
            await self.stop(delete=True)
            raise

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
        self._created = True
        await self._docker(
            "create",
            "--name",
            self._name,
            "--label",
            "swe-harbor.trial=true",
            "--network",
            "none",
            *self._service_hosts,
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
            "rm -rf /workspace /companions /inputs /tests /solution /logs /tmp/.swe_harbor_export; mkdir -p /workspace /companions /inputs /tests /solution /logs/agent /logs/verifier /logs/artifacts /tmp/swe-home; chown -R 65532:65532 /tmp/swe-home /logs"
        )

    async def _remove_container(self) -> None:
        if not self._created:
            return
        rc, _, err = await self._docker("rm", "-f", "-v", self._name, check=False)
        if rc and b"No such container" not in err:
            raise RuntimeError(f"Failed to remove {self._name}: {err!r}")
        self._created = False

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
            self._stopped = True
            await self._docker("kill", self._name, check=False)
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
        values = {
            "HOME": "/tmp/swe-home",
            "PYTHONDONTWRITEBYTECODE": "1",
            **self._persistent_env,
            **(env or {}),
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
                timeout=timeout_sec or 600,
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
        self, source: str, target: Path, *, directory: bool, links: bool = False
    ) -> None:
        src = _absolute(source)
        _, data, _ = await self._docker(
            "cp", f"{self._name}:{src}", "-", limit=_ARCHIVE_LIMIT
        )
        _extract_copy(data, src, target, directory=directory, allow_links=links)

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
            shutil.copytree(
                self._frozen_path(source_dir), target_dir, dirs_exist_ok=True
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
        await self._copy_out("/logs", frozen / "logs", directory=True)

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
