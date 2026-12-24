"""SWE-Ark's public-seed adapter for the SWE-Harbor Docker environment."""

from __future__ import annotations

import base64
import json
import secrets
import tempfile
from pathlib import Path
from typing import override

from harbor.environments.base import ExecResult
from harbor.swe_ark.local_env import (
    _AGENT_SELFTEST_PLUGIN_PY,
    _apply_submission_to_physical_workspace,
    _detect_invoked_test_runner,
    populate_seed,
    read_authorized_seed,
)
from harbor.swe_ark.models import AgentSubmission
from harbor.swe_harbor.contracts import (
    canonical_json_bytes,
    tree_and_mode_digest,
    validate_safe_relpath,
)
from harbor.swe_harbor.docker import SWEHarborDockerEnvironment
from harbor.swe_harbor.errors import TrustedConfigError
from harbor.swe_harbor.manifest import (
    DECISION_RELPATH_IN_ARTIFACTS,
    RawRepoSnapshot,
    capture_host_directory_snapshot,
)

DOCKER_IMPORT_PATH = "harbor.swe_ark.docker_env:SWEArkDockerEnvironment"


class SWEArkDockerEnvironment(SWEHarborDockerEnvironment):
    @override
    def _is_verifier_role(self) -> bool:
        return (
            not self._enable_environment_dir_upload
            or self.environment_dir.name == "tests"
        )

    @override
    def stage_public_seed(self, root: Path) -> dict[str, str] | None:
        doc = read_authorized_seed(self.environment_dir, fixture=False)
        if doc is None:
            return None
        roots: dict[str, str] = dict(doc["writable_repo_roots"])
        if roots.get("primary") != "/workspace" or any(
            name != "primary" and ("/" in name or path != f"/companions/{name}")
            for name, path in roots.items()
        ):
            raise TrustedConfigError(
                "Invalid Docker seed roots", code="invalid_seed_roots"
            )

        def destination(path: str) -> Path:
            rel = validate_safe_relpath(path.removeprefix("/"), forbid_git=True)
            if rel != "workspace" and not rel.startswith(("companions/", "inputs/")):
                raise TrustedConfigError(
                    "Invalid public seed destination", code="invalid_seed_roots"
                )
            return root / rel

        populate_seed(doc, destination)
        probe = root / "opt" / "swe-agent-probe"
        probe.mkdir(parents=True)
        plugin = probe / "_swe_hb_agent_selftest_plugin.py"
        plugin.write_text(_AGENT_SELFTEST_PLUGIN_PY)

        # Docker copies host modes and owns these files as root. Give the agent
        # read access to public resources even when the host uses umask 077.
        # Keep the private staging root and writable workspaces untouched.
        plugin.chmod(0o444)
        probe.chmod(0o755)
        probe.parent.chmod(0o755)
        companions = root / "companions"
        if companions.is_dir():
            companions.chmod(0o755)
        for directory, _, _ in (root / "inputs").walk():
            directory.chmod(0o755)
        return roots

    @override
    async def check_public_seed(self, seed: Path) -> None:
        self._seed_snapshots: dict[str, RawRepoSnapshot] = {}
        for alias, path in self._roots.items():
            expected = capture_host_directory_snapshot(seed / path.lstrip("/"))
            self._seed_snapshots[alias] = expected
            with tempfile.TemporaryDirectory() as td:
                copied = Path(td) / alias
                await self._copy_out(path, copied, directory=True, links=True)
                if expected != capture_host_directory_snapshot(copied):
                    raise TrustedConfigError(
                        "Docker seed differs from the authorized workspace",
                        code="docker_seed_mismatch",
                    )

    async def copy_git_view(self, target: Path) -> None:
        await self._copy_out("/workspace", target, directory=True, links=True)

    async def write_decision(self, data: bytes) -> None:
        await self.write_agent_data(
            f"import sys,os,tempfile; f=tempfile.NamedTemporaryFile(dir='/logs/artifacts',delete=False); f.write(sys.stdin.buffer.read()); f.close(); os.replace(f.name,'/logs/artifacts/{DECISION_RELPATH_IN_ARTIFACTS}')",
            data,
        )

    async def apply_port_submission(
        self, submission: AgentSubmission, sealing_mode: str
    ) -> None:
        if (
            submission.submitted_files is None
            and not submission.submitted_companion_files
        ):
            return
        # Reuse the exact same physical-vs-dictionary consistency rules. The
        # host copy is private and only changes agreed by both views are sent.
        with tempfile.TemporaryDirectory() as td:
            paths = {alias: Path(td) / alias for alias in self._roots}
            before = {}
            for alias, path in paths.items():
                await self._copy_out(
                    self._roots[alias], path, directory=True, links=True
                )
                before[alias] = capture_host_directory_snapshot(path)
            initial = self._seed_snapshots["primary"]
            _apply_submission_to_physical_workspace(
                ws_root=paths["primary"],
                companion_roots={a: p for a, p in paths.items() if a != "primary"},
                initial_ws=initial.files,
                initial_modes=initial.modes,
                raw_sub=submission,
                sealing_mode=sealing_mode,
            )
            for alias, path in paths.items():
                after = capture_host_directory_snapshot(path)
                if before[alias] == after:
                    continue
                payload = {
                    "root": self._roots[alias],
                    "files": {
                        k: base64.b64encode(v).decode("ascii")
                        for k, v in after.files.items()
                    },
                    "modes": after.modes,
                }
                await self.write_agent_data(_WRITE_TREE, canonical_json_bytes(payload))

    async def _workspace_digest(self) -> str:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "workspace"
            await self.copy_git_view(target)
            snap = capture_host_directory_snapshot(target)
            return tree_and_mode_digest(snap.files, snap.modes)

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._verifier or _detect_invoked_test_runner(command) != "pytest":
            return await super().exec(command, cwd, env, timeout_sec, user)
        seq = len(self._history) + 1
        before = await self._workspace_digest()
        receipts = "/tmp/swe-agent-check-" + secrets.token_hex(16)
        await self._bootstrap(f"mkdir {receipts} && chown 65532:65532 {receipts}")
        values = dict(env or {})
        values.update(
            {
                "PYTHONPATH": "/opt/swe-agent-probe:/workspace:"
                + values.get("PYTHONPATH", ""),
                "PYTEST_PLUGINS": "_swe_hb_agent_selftest_plugin",
                "_SWE_HB_SELFTEST_RECEIPT_DIR": receipts,
                "_SWE_HB_EXEC_SEQ": str(seq),
                "SWE_HARBOR_WORKSPACE_DIR": "/workspace",
                "PYTEST_ADDOPTS": "-p no:cacheprovider "
                + values.get("PYTEST_ADDOPTS", ""),
            }
        )
        result = await super().exec(command, cwd, values, timeout_sec, user)
        if result.return_code or before != await self._workspace_digest():
            return result
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "receipts"
            await self._copy_out(receipts, out, directory=True)
            for rec in out.glob(f"selftest_{seq}_*.json"):
                try:
                    doc = json.loads(rec.read_bytes())
                except (ValueError, OSError):
                    continue
                if (
                    isinstance(doc, dict)
                    and doc.get("seq") == seq
                    and doc.get("return_code") == 0
                    and doc.get("tree_digest_before") == before
                    and doc.get("tree_digest_after") == before
                    and isinstance(doc.get("passed_check_ids"), list)
                    and doc["passed_check_ids"]
                ):
                    self._receipts.append(doc)
        return result


_WRITE_TREE = r"""
import base64,json,os,shutil,sys
from pathlib import Path
payload=json.load(sys.stdin)
root=Path(payload["root"])
for child in root.iterdir():
    if child.name==".git":
        continue
    if child.is_symlink() or not child.is_dir():
        child.unlink()
    else:
        shutil.rmtree(child)
for rel,encoded in payload["files"].items():
    path=root/rel
    path.parent.mkdir(exist_ok=True,parents=True)
    data=base64.b64decode(encoded)
    mode=payload["modes"][rel]
    if mode=="120000":
        path.symlink_to(os.fsdecode(data))
    else:
        path.write_bytes(data)
        path.chmod(0o755 if mode=="100755" else 0o644)
"""
