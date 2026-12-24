"""Unit and live Docker integration tests for agent network allowlists, preflight probes, and offline agent bundles."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import shutil
import stat
import subprocess
import threading
from pathlib import Path
from typing import Any, override

import pytest
from typer.testing import CliRunner

from harbor.agents.agent_auth_resolution import ModelConnectionSpec, ProviderAccess
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import (
    ArtifactConfig,
    EnvironmentConfig,
    NetworkMode,
    NetworkPolicy,
)
from harbor.models.trial.config import (
    AgentConfig as TrialAgentConfig,
)
from harbor.models.trial.config import (
    EnvironmentConfig as TrialEnvironmentConfig,
)
from harbor.models.trial.config import (
    TaskConfig as TrialTaskConfig,
)
from harbor.models.trial.config import (
    TrialConfig,
)
from harbor.models.trial.config import (
    VerifierConfig as TrialVerifierConfig,
)
from harbor.models.trial.paths import TrialPaths
from harbor.swe_ark.cli import swe_ark_app
from harbor.swe_ark.docker_env import DOCKER_IMPORT_PATH, SWEArkDockerEnvironment
from harbor.swe_ark.exporter import (
    export_harbor_task_for_attempt,
    lint_exported_harbor_task,
)
from harbor.swe_ark.local_env import scoped_local_fixture_authorization
from harbor.swe_harbor.agent_bundle import (
    AGENT_BUNDLE_MANIFEST_NAME,
    pack_agent_bundle,
    resolve_agent_bundle,
)
from harbor.swe_harbor.contracts import (
    AnswerFingerprintInputs,
    AttemptContext,
    ExecutionGroupSpec,
    ExecutionPlan,
    GroupObservation,
    PreparedTrialMaterial,
    StartRef,
    SubmissionRef,
    SWEProtocolBackend,
    SWEVerdict,
    TaskRef,
    compute_answer_fingerprint,
    tree_and_mode_digest,
)
from harbor.swe_harbor.docker import (
    run_docker_network_preflight,
)
from harbor.swe_harbor.errors import RegradeGuardError, TrustedConfigError
from harbor.swe_harbor.network import (
    DEFAULT_EGRESS_SIDECAR_IMAGE,
    build_preflight_probe_spec,
    host_matches_allowlist,
    parse_preflight_probe_output,
    validate_agent_network_policy,
)
from harbor.swe_harbor.registry import TrustedControlStore, TrustedProtocolRegistry
from harbor.swe_harbor.regrade_guard import (
    compute_effective_task_dir_digest,
    validate_regrade_source,
)
from harbor.swe_harbor.verifier import wire_trial_trust_hooks
from harbor.trial.trial import Trial

_PINNED_FAKE_IMG = "example/repo@sha256:" + ("a" * 64)


def _has_docker_and_sidecar() -> bool:
    image = os.environ.get("SWE_ARK_DOCKER_IMAGE", "")
    if not image:
        return False
    p1 = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        check=False,
    )
    p2 = subprocess.run(
        ["docker", "image", "inspect", DEFAULT_EGRESS_SIDECAR_IMAGE],
        capture_output=True,
        check=False,
    )
    return p1.returncode == 0 and p2.returncode == 0


# ---------------------------------------------------------------------------
# 1. Static network allowlist & preflight unit tests
# ---------------------------------------------------------------------------


def test_network_policy_defaults_and_valid_allowlist() -> None:
    p_off = validate_agent_network_policy("no-network")
    assert p_off.network_mode == "no-network"
    assert p_off.allowed_hosts == ()
    assert p_off.uses_egress_sidecar is False

    p_allow = validate_agent_network_policy(
        "allowlist",
        ["Ark.CN-Beijing.Volces.com.", "203.0.113.10", "198.51.100.0/24"],
        ["https://ark.cn-beijing.volces.com/api/v3"],
    )
    assert p_allow.network_mode == "allowlist"
    assert p_allow.allowed_hosts == (
        "198.51.100.0/24",
        "203.0.113.10",
        "ark.cn-beijing.volces.com",
    )
    assert p_allow.preflight_urls == ("https://ark.cn-beijing.volces.com/api/v3",)
    assert p_allow.uses_egress_sidecar is True
    assert p_allow.needs_host_gateway is False

    p_gw = validate_agent_network_policy(
        "allowlist",
        ["host.docker.internal"],
        ["http://host.docker.internal:18080/v1/models"],
    )
    assert p_gw.needs_host_gateway is True


@pytest.mark.parametrize(
    ("mode", "hosts", "urls", "is_verifier", "expected_code"),
    [
        ("public", [], [], False, "network_forbidden"),
        ("no-network", ["api.openai.com"], [], False, "allowed_hosts_with_no_network"),
        (
            "no-network",
            [],
            ["https://api.openai.com"],
            False,
            "preflight_url_with_no_network",
        ),
        ("allowlist", [], [], False, "empty_network_allowlist"),
        ("allowlist", ["*.openai.com"], [], False, "wildcard_allowlist_forbidden"),
        ("allowlist", ["github.com"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["api.github.com"], [], False, "blocked_allowlist_domain"),
        (
            "allowlist",
            ["raw.githubusercontent.com"],
            [],
            False,
            "blocked_allowlist_domain",
        ),
        ("allowlist", ["pypi.org"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["registry.npmjs.org"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["www.google.com"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["huggingface.co"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["metadata.google.internal"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["127.0.0.1"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["169.254.169.254"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["::ffff:127.0.0.1"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["::ffff:169.254.169.254"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["::ffff:127.0.0.0/104"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["64:ff9b::127.0.0.1"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["2002:7f00:1::1"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["fd00:ec2::254"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["100.100.100.200"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["192.0.0.192"], [], False, "allowlist_reserved_ip"),
        ("allowlist", ["2001:db8::1%eth0"], [], False, "invalid_allowlist_host"),
        ("allowlist", ["0.0.0.0/0"], [], False, "allowlist_cidr_too_broad"),
        ("allowlist", ["10.0.0.0/8"], [], False, "allowlist_cidr_too_broad"),
        ("allowlist", ["198.51.100.0/24"], [], False, "missing_cidr_preflight_url"),
        ("allowlist", ["docs.github.io"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["pkg.go.dev"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["ghcr.io"], [], False, "blocked_allowlist_domain"),
        ("allowlist", ["instance-data.ec2.internal"], [], False, "blocked_allowlist_domain"),
        (
            "allowlist",
            ["https://ark.cn-beijing.volces.com"],
            [],
            False,
            "invalid_allowlist_host",
        ),
        (
            "allowlist",
            ["ark.cn-beijing.volces.com:443"],
            [],
            False,
            "invalid_allowlist_host",
        ),
        (
            "allowlist",
            ["host.docker.internal"],
            [],
            False,
            "missing_host_gateway_preflight_url",
        ),
        (
            "allowlist",
            ["ark.cn-beijing.volces.com"],
            ["https://api.openai.com/v1/models"],
            False,
            "preflight_url_not_in_allowlist",
        ),
        (
            "allowlist",
            ["ark.cn-beijing.volces.com"],
            ["https://user:secret@ark.cn-beijing.volces.com/v1"],
            False,
            "invalid_preflight_url",
        ),
        ("allowlist", ["ark.cn-beijing.volces.com"], [], True, "verifier_network_forbidden"),
        ("public", [], [], True, "verifier_network_forbidden"),
    ],
)
def test_network_policy_rejects_unsafe_inputs(
    mode: str,
    hosts: list[str],
    urls: list[str],
    is_verifier: bool,
    expected_code: str,
) -> None:
    with pytest.raises(TrustedConfigError) as exc_info:
        validate_agent_network_policy(
            mode, hosts, urls, is_verifier=is_verifier
        )
    assert exc_info.value.code == expected_code


def test_preflight_probe_spec_and_parser() -> None:
    policy = validate_agent_network_policy(
        "allowlist",
        ["ark.cn-beijing.volces.com"],
        ["https://ark.cn-beijing.volces.com/api/v3"],
    )
    spec = build_preflight_probe_spec(policy)
    assert [(p["host"], p["port"], p["scheme"]) for p in spec["negative_probes"]] == [
        ("github.com", 443, "tls"),
        ("1.1.1.1", 443, "tls"),
        ("github.com", 80, "http"),
        ("1.1.1.1", 80, "http"),
    ]
    assert spec["positive_probes"][0]["url"] == "https://ark.cn-beijing.volces.com/api/v3"

    ok_res = parse_preflight_probe_output(
        policy=policy,
        stdout=json.dumps(
            {
                "ok": True,
                "blocked_probes": [
                    {"host": "github.com", "port": 443, "scheme": "tls", "blocked": True},
                    {"host": "1.1.1.1", "port": 443, "scheme": "tls", "blocked": True},
                    {"host": "github.com", "port": 80, "scheme": "http", "blocked": True},
                    {"host": "1.1.1.1", "port": 80, "scheme": "http", "blocked": True},
                ],
                "allowed_probes": [
                    {
                        "url": "https://ark.cn-beijing.volces.com/api/v3",
                        "reachable": True,
                        "status": 401,
                    }
                ],
            }
        ),
        stderr="",
        return_code=0,
        expected_spec=spec,
    )
    assert ok_res.passed is True

    # Missing a required negative probe must fail 1:1 coverage check
    missing_neg = parse_preflight_probe_output(
        policy=policy,
        stdout=json.dumps(
            {
                "ok": True,
                "blocked_probes": [
                    {"host": "github.com", "port": 443, "scheme": "tls", "blocked": True},
                ],
                "allowed_probes": [
                    {
                        "url": "https://ark.cn-beijing.volces.com/api/v3",
                        "reachable": True,
                        "status": 401,
                    }
                ],
            }
        ),
        stderr="",
        return_code=0,
        expected_spec=spec,
    )
    assert missing_neg.passed is False
    assert "missing negative probe results" in (missing_neg.error or "")

    # CIDR and non-canonical IPv6 matching
    assert host_matches_allowlist("198.51.100.10", ("198.51.100.0/24",)) is True
    assert host_matches_allowlist("2001:0db8::0001", ("2001:db8::1",)) is True
    assert host_matches_allowlist("203.0.113.10", ("198.51.100.0/24",)) is False

    leaked_res = parse_preflight_probe_output(
        policy=policy,
        stdout=json.dumps(
            {
                "ok": False,
                "blocked_probes": [
                    {"host": "github.com", "port": 443, "blocked": False},
                ],
                "allowed_probes": [
                    {
                        "url": "https://ark.cn-beijing.volces.com/api/v3",
                        "reachable": True,
                        "status": 401,
                    }
                ],
            }
        ),
        stderr="",
        return_code=1,
    )
    assert leaked_res.passed is False
    assert "negative probe NOT blocked" in (leaked_res.error or "")


def test_docker_env_rejects_unapproved_runtime_policy_broadening(
    tmp_path: Path,
) -> None:
    tpaths = TrialPaths(trial_dir=tmp_path / "trial")
    tpaths.mkdir()

    # Task says no-network, but Trial tries to auto-add api.openai.com for an installed agent.
    with pytest.raises(TrustedConfigError) as exc_off:
        SWEArkDockerEnvironment(
            environment_dir=tmp_path / "env",
            environment_name="t",
            session_id="trial__env",
            trial_paths=tpaths,
            task_env_config=EnvironmentConfig(
                docker_image=_PINNED_FAKE_IMG,
                network_mode=NetworkMode.NO_NETWORK,
            ),
            network_policy=NetworkPolicy(
                network_mode=NetworkMode.ALLOWLIST,
                allowed_hosts=["api.openai.com"],
            ),
        )
    assert exc_off.value.code == "unapproved_agent_network_host"

    # Task allows ark.cn-beijing.volces.com, but runtime asks for api.openai.com too.
    with pytest.raises(TrustedConfigError) as exc_extra:
        SWEArkDockerEnvironment(
            environment_dir=tmp_path / "env",
            environment_name="t",
            session_id="trial__env",
            trial_paths=tpaths,
            task_env_config=EnvironmentConfig(
                docker_image=_PINNED_FAKE_IMG,
                network_mode=NetworkMode.ALLOWLIST,
                allowed_hosts=["ark.cn-beijing.volces.com"],
            ),
            network_policy=NetworkPolicy(
                network_mode=NetworkMode.ALLOWLIST,
                allowed_hosts=["ark.cn-beijing.volces.com", "api.openai.com"],
            ),
        )
    assert exc_extra.value.code == "unapproved_agent_network_host"

    # Separate verifier role inherits agent kwargs safely even when session_id is truncated past 63 chars
    bin_path = tmp_path / "dummy-agent"
    bin_path.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    bin_path.chmod(0o755)
    truncated_verifier_sid = "a" * 53 + "__12345678"
    assert "__verifier__" not in truncated_verifier_sid
    verifier_env = SWEArkDockerEnvironment(
        environment_dir=tmp_path / "tests",
        environment_name="t",
        session_id=truncated_verifier_sid,
        enable_environment_dir_upload=False,
        trial_paths=tpaths,
        task_env_config=EnvironmentConfig(
            docker_image=_PINNED_FAKE_IMG,
            network_mode=NetworkMode.NO_NETWORK,
        ),
        preflight_urls=["https://ark.cn-beijing.volces.com/api/v3"],
        agent_bundle_path=bin_path,
    )
    assert verifier_env.agent_bundle_info is None

    # Public skip_network_preflight kwarg is rejected
    with pytest.raises(TrustedConfigError) as exc_skip:
        SWEArkDockerEnvironment(
            environment_dir=tmp_path / "env",
            environment_name="t",
            session_id="trial__env",
            trial_paths=tpaths,
            task_env_config=EnvironmentConfig(
                docker_image=_PINNED_FAKE_IMG,
                network_mode=NetworkMode.NO_NETWORK,
            ),
            skip_network_preflight=True,
        )
    assert exc_skip.value.code == "network_preflight_bypass_forbidden"

    # CIDR allowlist accepts member IP requested by Trial runtime policy
    cidr_env = SWEArkDockerEnvironment(
        environment_dir=tmp_path / "env",
        environment_name="t",
        session_id="trial__env",
        trial_paths=tpaths,
        task_env_config=EnvironmentConfig(
            docker_image=_PINNED_FAKE_IMG,
            network_mode=NetworkMode.ALLOWLIST,
            allowed_hosts=["198.51.100.0/24"],
        ),
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST,
            allowed_hosts=["198.51.100.10"],
        ),
        preflight_urls=["http://198.51.100.10:8080/v1/models"],
    )
    assert cidr_env._agent_network_policy.allowed_hosts == ("198.51.100.0/24",)

    # Verifier role MUST reject allowlist even if task_env_config asks for it.
    with pytest.raises(TrustedConfigError) as exc_ver:
        SWEArkDockerEnvironment(
            environment_dir=tmp_path / "tests",
            environment_name="t",
            session_id=truncated_verifier_sid,
            enable_environment_dir_upload=False,
            trial_paths=tpaths,
            task_env_config=EnvironmentConfig(
                docker_image=_PINNED_FAKE_IMG,
                network_mode=NetworkMode.ALLOWLIST,
                allowed_hosts=["ark.cn-beijing.volces.com"],
            ),
        )
    assert exc_ver.value.code == "verifier_network_forbidden"


# ---------------------------------------------------------------------------
# 2. Offline agent bundle, fingerprint compatibility, and task.toml export tests
# ---------------------------------------------------------------------------


def test_agent_bundle_resolution_packaging_and_safety(tmp_path: Path) -> None:
    exe = tmp_path / "my-codex"
    exe.write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
    exe.chmod(0o755)
    link = tmp_path / "codex-link"
    link.symlink_to(exe)

    resolved_link = resolve_agent_bundle(link)
    assert resolved_link.is_single_file is True
    assert resolved_link.bin_names == ("codex-link",)
    assert len(resolved_link.bundle_sha256) == 64

    # Non-executable file rejected
    non_exec = tmp_path / "plain.txt"
    non_exec.write_text("hi", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(TrustedConfigError) as exc_ne:
        resolve_agent_bundle(non_exec)
    assert exc_ne.value.code == "invalid_agent_bundle"

    # Directory without bin/ executable rejected
    empty_dir = tmp_path / "empty_bundle"
    empty_dir.mkdir()
    (empty_dir / "README.md").write_text("nothing", encoding="utf-8")
    with pytest.raises(TrustedConfigError) as exc_nb:
        resolve_agent_bundle(empty_dir)
    assert exc_nb.value.code == "missing_agent_bundle_binaries"

    # Directory with escaping symlink rejected
    bad_dir = tmp_path / "bad_bundle"
    (bad_dir / "bin").mkdir(parents=True)
    (bad_dir / "bin" / "tool").write_text("#!/bin/sh\n", encoding="utf-8")
    (bad_dir / "bin" / "tool").chmod(0o755)
    (bad_dir / "escape").symlink_to("../../etc/passwd")
    with pytest.raises(TrustedConfigError) as exc_esc:
        resolve_agent_bundle(bad_dir)
    assert exc_esc.value.code == "invalid_agent_bundle"

    # pack_agent_bundle creates a valid, manifest-bearing directory
    out_dir = tmp_path / "packed"
    manifest = pack_agent_bundle(exe, out_dir, name="codex", version="0.180.0")
    assert manifest["bin_names"] == ["my-codex"]
    assert (out_dir / AGENT_BUNDLE_MANIFEST_NAME).is_file()
    assert (out_dir / "bin" / "my-codex").stat().st_mode & stat.S_IXUSR

    # Refuses overwrite by default
    with pytest.raises(TrustedConfigError) as exc_ow:
        pack_agent_bundle(exe, out_dir)
    assert exc_ow.value.code == "agent_bundle_output_exists"

    # Refuses overlapping source/output even with overwrite=True
    with pytest.raises(TrustedConfigError) as exc_ov:
        pack_agent_bundle(out_dir, out_dir, overwrite=True)
    assert exc_ov.value.code == "overlapping_agent_bundle_paths"

    # Reserved system binary name rejected as single-file bundle
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)
    with pytest.raises(TrustedConfigError) as exc_res:
        resolve_agent_bundle(fake_py)
    assert exc_res.value.code == "reserved_agent_binary_name"

    # Multi-file venv-style directory automatically excludes bin/python3 and bin/pip while exposing bin/mini-agent
    venv_bundle = tmp_path / "venv_bundle"
    (venv_bundle / "bin").mkdir(parents=True)
    for bname in ("python3", "pip", "mini-agent"):
        bp = venv_bundle / "bin" / bname
        bp.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        bp.chmod(0o755)
    resolved_venv = resolve_agent_bundle(venv_bundle)
    assert resolved_venv.bin_names == ("mini-agent",)

    # Expected bundle digest mismatch fails closed
    tpaths_b = TrialPaths(trial_dir=tmp_path / "trial_b")
    tpaths_b.mkdir()
    with pytest.raises(TrustedConfigError) as exc_dig:
        SWEArkDockerEnvironment(
            environment_dir=tmp_path / "env",
            environment_name="t",
            session_id="t__env",
            trial_paths=tpaths_b,
            task_env_config=EnvironmentConfig(
                docker_image=_PINNED_FAKE_IMG,
                network_mode=NetworkMode.NO_NETWORK,
            ),
            agent_bundle_path=exe,
            expected_agent_bundle_sha256="0" * 64,
        )
    assert exc_dig.value.code == "agent_bundle_digest_mismatch"

    # CLI pack-agent smoke test
    cli_out = tmp_path / "cli_packed"
    runner = CliRunner()
    res = runner.invoke(
        swe_ark_app,
        ["pack-agent", str(exe), "--output-dir", str(cli_out), "--name", "codex"],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    assert doc["ok"] is True
    assert doc["bin_names"] == ["my-codex"]


def test_answer_fingerprint_backward_compat_and_allowlist_export(
    tmp_path: Path,
) -> None:
    base_kwargs: dict[str, Any] = {
        "task_id": "t1",
        "task_version": "v1",
        "binding_id": "b1",
        "repo_start_digests": {"primary": "1" * 64},
        "git_view_digests": {"primary": "2" * 64},
        "statement_digest": "3" * 64,
        "public_inputs_digest": "4" * 64,
        "materials_digest": "5" * 64,
        "writable_roots": ("primary",),
        "allowed_roles": ("product",),
        "agent_image_ref": _PINNED_FAKE_IMG,
        "network_mode": "no-network",
    }
    fp_off = compute_answer_fingerprint(AnswerFingerprintInputs(**base_kwargs))
    fp_allow = compute_answer_fingerprint(
        AnswerFingerprintInputs(
            **{
                **base_kwargs,
                "network_mode": "allowlist",
                "allowed_hosts": ("ark.cn-beijing.volces.com",),
            }
        )
    )
    fp_bundle = compute_answer_fingerprint(
        AnswerFingerprintInputs(
            **{**base_kwargs, "agent_bundle_sha256": "f" * 64}
        )
    )
    assert fp_off != fp_allow
    assert fp_off != fp_bundle

    # Exported allowlist task.toml passes harbor lint and keeps verifier strictly offline.
    task_ref = TaskRef(
        bundle_root_sha256="b" * 64,
        release_id="rel-1",
        binding_id="b1",
        task_id="t1",
        task_version="v1",
        protocol_id="trinity/v1",
    )
    start_ref = StartRef(
        repo_trees={"primary": {"src/calc.py": b"def add(x): return x\n"}},
        repo_modes={"primary": {"src/calc.py": "100644"}},
        agent_network_mode="allowlist",
        agent_allowed_hosts=("ark.cn-beijing.volces.com",),
        agent_bundle_sha256="f" * 64,
    )
    prepared = PreparedTrialMaterial(
        task_ref=task_ref,
        public_instruction="Fix `add` so it returns `x + 2`.\n",
        artifact_configs=(
            ArtifactConfig(
                source="/tmp/.swe_harbor_export/primary",
                destination="submission",
            ),
        ),
        agent_image_ref=_PINNED_FAKE_IMG,
        verifier_image_ref=_PINNED_FAKE_IMG,
        verifier_private_token="tok",
        answer_fingerprint=fp_allow,
        grader_fingerprint="g" * 64,
    )
    task_dir = tmp_path / "exported_task"
    export_harbor_task_for_attempt(
        task_dir=task_dir,
        trial_alias="trial-allowlist",
        prepared=prepared,
        start_ref=start_ref,
        require_production_images=True,
    )
    toml_text = (task_dir / "task.toml").read_text(encoding="utf-8")
    assert 'network_mode = "allowlist"' in toml_text
    assert 'allowed_hosts = ["ark.cn-beijing.volces.com"]' in toml_text
    assert '[verifier.environment]\ndocker_image =' in toml_text
    assert toml_text.rstrip().endswith('network_mode = "no-network"')
    assert lint_exported_harbor_task(task_dir, include_all_rules=True) == []


# ---------------------------------------------------------------------------
# 3. Live Docker integration tests (allowlist sidecar + preflight + BaseInstalledAgent)
# ---------------------------------------------------------------------------


class _InstalledFakeCliAgent(BaseInstalledAgent):
    """Minimal BaseInstalledAgent exercising the exact Codex/ClaudeCode container lifecycle."""

    capabilities = AgentCapabilities(base_url=True)
    MODEL_CONNECTION = ModelConnectionSpec(
        default_provider="openai",
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=["OPENAI_API_KEY"],
            base_url_candidate_names=["OPENAI_BASE_URL"],
        ),
        api_key_destination_names={"default": "OPENAI_API_KEY"},
        base_url_destination_names={"default": "OPENAI_BASE_URL"},
    )

    @staticmethod
    @override
    def name() -> str:
        return "swe-test-installed-cli"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        raise AssertionError("install() must be skipped when offline bundle is injected")

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        _ = context
        cfg_path = "/installed-agent/test-cli/config.json"
        instr_path = "/tmp/test-cli-instruction.txt"
        await self._upload_config_text(
            environment,
            content=json.dumps({"endpoint": self._execution_base_url}),
            remote_path=cfg_path,
            filename="config.json",
        )
        await self._upload_config_text(
            environment,
            content=instruction,
            remote_path=instr_path,
            filename="instruction.txt",
        )
        await self.exec_as_agent(
            environment,
            command=f"fake-llm-agent {cfg_path} {instr_path}",
            cwd="/workspace",
        )

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        traj = self.logs_dir / "trajectory.json"
        if traj.is_file():
            context.n_input_tokens = 10
            context.n_output_tokens = 5


@pytest.mark.skipif(
    not _has_docker_and_sidecar(),
    reason="Requires SWE_ARK_DOCKER_IMAGE and local harbor-prebuilt:harbor-docker-egress-control-sidecar image",
)
def test_live_docker_allowlist_preflight_blocks_external_and_allows_gateway(
    tmp_path: Path,
) -> None:
    image = os.environ["SWE_ARK_DOCKER_IMAGE"]

    class _MockGateway(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"mock-deepseek"}]}')

        def log_message(self, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", 0), _MockGateway)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Positive allowlist check passes & negative controls (github.com, 1.1.1.1) blocked.
        report = asyncio.run(
            run_docker_network_preflight(
                image_ref=image,
                network_mode="allowlist",
                allowed_hosts=("host.docker.internal",),
                preflight_urls=(f"http://host.docker.internal:{port}/v1/models",),
            )
        )
        assert report["ok"] is True
        assert report["preflight"]["passed"] is True
        assert all(p["blocked"] for p in report["preflight"]["blocked_probes"])
        assert report["preflight"]["allowed_probes"][0]["reachable"] is True
        assert report["preflight"]["allowed_probes"][0]["status"] == 200

        # 2. Unreachable preflight URL fails closed.
        with pytest.raises(TrustedConfigError) as exc_fail:
            asyncio.run(
                run_docker_network_preflight(
                    image_ref=image,
                    network_mode="allowlist",
                    allowed_hosts=("host.docker.internal",),
                    preflight_urls=("http://host.docker.internal:1/unreachable",),
                )
            )
        assert exc_fail.value.code == "network_preflight_failed"

        # 3. Pure no-network preflight confirms all external targets blocked.
        off_report = asyncio.run(
            run_docker_network_preflight(
                image_ref=image,
                network_mode="no-network",
            )
        )
        assert off_report["ok"] is True
        assert all(p["blocked"] for p in off_report["preflight"]["blocked_probes"])
    finally:
        srv.shutdown()


@pytest.mark.skipif(
    not _has_docker_and_sidecar(),
    reason="Requires SWE_ARK_DOCKER_IMAGE and local harbor-prebuilt:harbor-docker-egress-control-sidecar image",
)
def test_live_docker_installed_agent_bundle_trial_and_offline_verifier(
    tmp_path: Path,
) -> None:
    """Full Trial.run() with a BaseInstalledAgent injected via offline bundle, allowlisted mock LLM,
    blocked github.com, trajectory retrieval, and strictly offline separate verifier."""
    image = os.environ["SWE_ARK_DOCKER_IMAGE"]
    seen_requests: list[str] = []

    class _MockLlmHandler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            seen_requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = {"code": "def add_two(x):\n    return x + 2\n"}
            self.wfile.write(json.dumps(payload).encode("utf-8"))

        def log_message(self, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", 0), _MockLlmHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    # Build an offline CLI bundle that fetches the solution from the allowlisted mock LLM,
    # verifies github.com is blocked and /opt/swe-agent is read-only, writes /workspace/src/calc.py,
    # and writes /logs/agent/trajectory.json.
    cli_src = tmp_path / "fake-llm-agent"
    cli_src.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, socket, ssl, sys, urllib.request\n"
        "from pathlib import Path\n"
        "cfg = json.loads(Path(sys.argv[1]).read_text())\n"
        "instr = Path(sys.argv[2]).read_text()\n"
        "assert 'add_two' in instr\n"
        "assert os.geteuid() == 65532\n"
        "# Verify injected bundle is read-only to agent UID\n"
        "try:\n"
        "    Path('/opt/swe-agent/bin/fake-llm-agent').write_text('pwn')\n"
        "    raise SystemExit('bundle unexpectedly writable')\n"
        "except PermissionError:\n"
        "    pass\n"
        "# Verify non-allowlisted github.com is blocked\n"
        "ctx = ssl.create_default_context()\n"
        "ctx.check_hostname = False\n"
        "ctx.verify_mode = ssl.CERT_NONE\n"
        "blocked = False\n"
        "try:\n"
        "    with socket.create_connection(('github.com', 443), timeout=3) as s:\n"
        "        with ctx.wrap_socket(s, server_hostname='github.com') as t:\n"
        "            t.sendall(b'HEAD / HTTP/1.1\\r\\nHost: github.com\\r\\n\\r\\n')\n"
        "            t.recv(16)\n"
        "except Exception:\n"
        "    blocked = True\n"
        "assert blocked, 'github.com was NOT blocked inside agent container'\n"
        "# Call allowlisted mock LLM gateway\n"
        "with urllib.request.urlopen(cfg['endpoint'] + '/completion', timeout=5) as resp:\n"
        "    data = json.loads(resp.read().decode())\n"
        "Path('/workspace/src/calc.py').write_text(data['code'])\n"
        "Path('/logs/agent/trajectory.json').write_text(json.dumps({'steps': [{'action': 'edit_calc'}]}))\n",
        encoding="utf-8",
    )
    cli_src.chmod(0o755)
    bundle_dir = tmp_path / "agent_bundle"
    packed = pack_agent_bundle(cli_src, bundle_dir, name="fake-llm-agent", version="1.0")

    try:
        task_ref = TaskRef(
            bundle_root_sha256="b" * 64,
            release_id="rel-docker-allowlist",
            binding_id="bind-1",
            task_id="t-1",
            task_version="v1",
            protocol_id="trinity/v1",
        )
        start_ref = StartRef(
            repo_trees={
                "primary": {
                    "src/__init__.py": b"",
                    "src/calc.py": b"def add_two(x):\n    return x\n",
                }
            },
            repo_modes={
                "primary": {
                    "src/__init__.py": "100644",
                    "src/calc.py": "100644",
                }
            },
            agent_network_mode="allowlist",
            agent_allowed_hosts=("host.docker.internal",),
            agent_bundle_sha256=packed["bundle_sha256"],
        )
        prepared = PreparedTrialMaterial(
            task_ref=task_ref,
            public_instruction="Fix `add_two(x)` in `src/calc.py` to return `x + 2`.\n",
            artifact_configs=(
                ArtifactConfig(
                    source="/tmp/.swe_harbor_export/primary",
                    destination="submission",
                ),
            ),
            agent_image_ref=image,
            verifier_image_ref=image,
            verifier_private_token="tok",
            answer_fingerprint="a" * 64,
            grader_fingerprint="g" * 64,
        )
        task_dir = tmp_path / "task"
        export_harbor_task_for_attempt(
            task_dir=task_dir,
            trial_alias="allowlist-installed-demo",
            prepared=prepared,
            start_ref=start_ref,
            require_production_images=True,
        )

        # Run a real Trial with our BaseInstalledAgent + SWEArkDockerEnvironment.
        # Disable verifier here only to assert agent freeze + trajectory; then test
        # verifier isolation explicitly right below.
        t_cfg = TrialConfig(
            task=TrialTaskConfig(path=task_dir),
            trial_name="allowlist-installed-demo__t1",
            trials_dir=tmp_path / "trials",
            agent=TrialAgentConfig(
                import_path=f"{_InstalledFakeCliAgent.__module__}:{_InstalledFakeCliAgent.__name__}",
                model_name="openai/mock-deepseek",
                base_url=f"http://host.docker.internal:{port}/v1",
                env={"OPENAI_API_KEY": "sk-mock-test-key"},
                kwargs={"skip_install": True},
            ),
            environment=TrialEnvironmentConfig(
                import_path=DOCKER_IMPORT_PATH,
                kwargs={
                    "agent_bundle_path": str(bundle_dir),
                    "preflight_urls": [f"http://host.docker.internal:{port}/v1/models"],
                },
            ),
            verifier=TrialVerifierConfig(disable=True),
        )

        async def _run_trial() -> Any:
            with scoped_local_fixture_authorization(task_dir):
                trial = await Trial.create(t_cfg)
                return await trial.run()

        res = asyncio.run(_run_trial())
        assert res.exception_info is None, res.exception_info
        assert "/v1/completion" in seen_requests

        # Verify host-side agent trajectory was downloaded back from /logs/agent
        traj_path = tmp_path / "trials" / "allowlist-installed-demo__t1" / "agent" / "trajectory.json"
        assert traj_path.is_file()
        assert json.loads(traj_path.read_text(encoding="utf-8")) == {
            "steps": [{"action": "edit_calc"}]
        }

        # Verify a separate verifier container is strictly offline and does NOT receive the agent bundle
        async def _check_verifier_isolation() -> None:
            v_paths = TrialPaths(trial_dir=tmp_path / "v_trial")
            v_paths.mkdir()
            v_env = SWEArkDockerEnvironment(
                environment_dir=task_dir / "tests",
                environment_name="v-iso",
                session_id="allowlist-installed-demo__verifier__trial",
                trial_paths=v_paths,
                task_env_config=EnvironmentConfig(
                    docker_image=image,
                    network_mode=NetworkMode.NO_NETWORK,
                ),
                agent_bundle_path=bundle_dir,
                preflight_urls=[f"http://host.docker.internal:{port}/v1/models"],
            )
            with scoped_local_fixture_authorization(task_dir):
                await v_env.start(force_build=False)
                try:
                    r_bin = await v_env.exec(
                        "test ! -e /opt/swe-agent && test ! -e /usr/local/bin/fake-llm-agent"
                    )
                    assert r_bin.return_code == 0
                    r_net = await v_env.exec(
                        f"python3 -c \"import urllib.request; urllib.request.urlopen('http://host.docker.internal:{port}/v1/models', timeout=2)\""
                    )
                    assert r_net.return_code != 0
                finally:
                    await v_env.stop(delete=True)

        asyncio.run(_check_verifier_isolation())
    finally:
        srv.shutdown()


class _MinimalPytestProtocolBackend(SWEProtocolBackend):
    """Protocol-agnostic backend for full agent-allowlist + offline-verifier end-to-end tests."""

    def __init__(self, *, image: str, test_file_bytes: bytes) -> None:
        self._image = image
        self._test_file_bytes = test_file_bytes

    @property
    @override
    def protocol_id(self) -> str:
        return "test_allowlist/v1"

    @property
    @override
    def backend_version(self) -> str:
        return "1.0.0"

    @property
    @override
    def supported_capabilities(self) -> frozenset[str]:
        return frozenset()

    @override
    def prepare(self, task_ref: TaskRef, start_ref: StartRef) -> PreparedTrialMaterial:
        ans_fp = compute_answer_fingerprint(
            AnswerFingerprintInputs(
                task_id=task_ref.task_id,
                task_version=task_ref.task_version,
                binding_id=task_ref.binding_id,
                repo_start_digests={
                    a: tree_and_mode_digest(t, start_ref.repo_modes.get(a))
                    for a, t in sorted(start_ref.repo_trees.items())
                },
                git_view_digests={},
                statement_digest="s" * 64,
                public_inputs_digest="p" * 64,
                materials_digest="m" * 64,
                writable_roots=("primary",),
                allowed_roles=("product",),
                agent_image_ref=self._image,
                network_mode=start_ref.agent_network_mode,
                allowed_hosts=start_ref.agent_allowed_hosts,
                agent_bundle_sha256=start_ref.agent_bundle_sha256,
                agent_timeout_sec=start_ref.agent_timeout_sec,
                agent_user=start_ref.agent_user,
                effective_task_digest=start_ref.effective_task_digest,
            )
        )
        return PreparedTrialMaterial(
            task_ref=task_ref,
            public_instruction="Fix `add_two(x)` in `src/calc.py` to return `x + 2`.\n",
            artifact_configs=(
                ArtifactConfig(
                    source="/tmp/.swe_harbor_export/primary",
                    destination="submission",
                ),
            ),
            agent_image_ref=self._image,
            verifier_image_ref=self._image,
            verifier_private_token="tok",
            answer_fingerprint=ans_fp,
            grader_fingerprint="g" * 64,
        )

    @override
    def plan(self, attempt: AttemptContext, submission: SubmissionRef) -> ExecutionPlan:
        merged = dict(submission.repo_trees["primary"])
        merged["tests/test_calc.py"] = self._test_file_bytes
        modes = {k: submission.repo_modes["primary"].get(k, "100644") for k in merged}
        grp = ExecutionGroupSpec(
            group_id="product_eval",
            group_kind="product_eval",
            base_digest=tree_and_mode_digest(
                attempt.start_ref.repo_trees["primary"],
                attempt.start_ref.repo_modes["primary"],
            ),
            assembled_repo_trees={"primary": merged},
            assembled_repo_modes={"primary": modes},
            role_description="Verify add_two returns x + 2",
            test_commands=(
                {
                    "step_id": "pytest_main",
                    "phase": "test",
                    "cwd": "/workspace",
                    "parser_kind": "pytest",
                    "argv": ["python3", "-m", "pytest", "-q", "tests/test_calc.py"],
                },
            ),
            required_targets=("tests/test_calc.py::test_add_two",),
        )
        return ExecutionPlan.create(
            attempt_id=attempt.attempt_id,
            trial_key=attempt.trial_key,
            run_generation=attempt.run_generation,
            answer_fingerprint=attempt.answer_fingerprint,
            grader_fingerprint=attempt.grader_fingerprint,
            submission_sha256=submission.submission_sha256,
            protocol_id=self.protocol_id,
            groups=(grp,),
        )

    @override
    def decide(
        self,
        attempt: AttemptContext,
        plan: ExecutionPlan,
        observations: tuple[GroupObservation, ...],
    ) -> SWEVerdict:
        passed = bool(observations) and all(
            obs.exec_status == "ok"
            and obs.instance_results.get("tests/test_calc.py::test_add_two") == "pass"
            for obs in observations
        )
        return SWEVerdict(
            attempt_id=attempt.attempt_id,
            trial_key=attempt.trial_key,
            protocol_id=self.protocol_id,
            run_generation=attempt.run_generation,
            outcome="resolved" if passed else "unresolved",
            reason="all_required_tests_passed" if passed else "test_failed",
            plan_sha256=plan.plan_sha256,
            submission_sha256=plan.submission_sha256,
            answer_fingerprint=attempt.answer_fingerprint,
            grader_fingerprint=attempt.grader_fingerprint,
            effective_grader_fingerprint=attempt.effective_grader_fingerprint,
        )


@pytest.mark.skipif(
    not _has_docker_and_sidecar(),
    reason="Requires SWE_ARK_DOCKER_IMAGE and local harbor-prebuilt:harbor-docker-egress-control-sidecar image",
)
def test_live_docker_full_trial_with_swe_harbor_verifier_and_regrade_guard(
    tmp_path: Path,
) -> None:
    """Full end-to-end Trial.run(): allowlisted agent + offline bundle -> freeze -> separate
    offline SWEHarborVerifier runs pytest -> reward=1 -> regrade guard rejects allowlist tampering."""
    from uuid import uuid4

    image = os.environ["SWE_ARK_DOCKER_IMAGE"]

    class _MockLlm(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"code": "def add_two(x):\n    return x + 2\n"}).encode()
            )

        def log_message(self, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", 0), _MockLlm)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    cli_src = tmp_path / "fake-llm-agent"
    cli_src.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, urllib.request\n"
        "from pathlib import Path\n"
        "assert os.environ.get('CUSTOM_TRIAL_ENV_CHECK') == 'passed-via-overlay'\n"
        "cfg = json.loads(Path(sys.argv[1]).read_text())\n"
        "with urllib.request.urlopen(cfg['endpoint'] + '/completion', timeout=5) as r:\n"
        "    data = json.loads(r.read().decode())\n"
        "Path('/workspace/src/calc.py').write_text(data['code'])\n"
        "Path('/logs/agent/trajectory.json').write_text(json.dumps({'steps': [{'done': True}]}))\n"
        "# Create cyclic and absolute symlinks in /logs/agent to prove freeze sanitizes them cleanly\n"
        "Path('/logs/agent/loop_a').symlink_to('loop_b')\n"
        "Path('/logs/agent/loop_b').symlink_to('loop_a')\n"
        "Path('/logs/agent/abs_leak').symlink_to('/etc/passwd')\n",
        encoding="utf-8",
    )
    cli_src.chmod(0o755)
    bundle_dir = tmp_path / "bundle"
    pack_agent_bundle(cli_src, bundle_dir, name="fake-llm-agent", version="1.0")
    # Also make a read-only subdirectory inside bundle to prove cleanup restores dir perms
    ro_sub = bundle_dir / "ro_assets"
    ro_sub.mkdir()
    (ro_sub / "note.txt").write_text("immutable", encoding="utf-8")
    ro_sub.chmod(0o555)
    packed_after_ro = resolve_agent_bundle(bundle_dir)

    try:
        test_py = (
            b"from src.calc import add_two\n"
            b"def test_add_two():\n"
            b"    assert add_two(3) == 5\n"
        )
        backend = _MinimalPytestProtocolBackend(image=image, test_file_bytes=test_py)
        registry = TrustedProtocolRegistry()
        registry.register(backend)
        control_root = tmp_path / "control_plane"
        work_root = tmp_path / "work"
        store = TrustedControlStore(
            control_root=control_root,
            registry=registry,
            forbidden_overlap_roots=(work_root,),
        )
        try:
            task_ref = TaskRef(
                bundle_root_sha256="b" * 64,
                release_id="rel-full",
                binding_id="bind-full-1",
                task_id="t-full",
                task_version="v1",
                protocol_id=backend.protocol_id,
            )
            prelim_start = StartRef(
                repo_trees={
                    "primary": {
                        "src/__init__.py": b"",
                        "src/calc.py": b"def add_two(x):\n    return x\n",
                    }
                },
                repo_modes={
                    "primary": {"src/__init__.py": "100644", "src/calc.py": "100644"}
                },
                agent_network_mode="allowlist",
                agent_allowed_hosts=("host.docker.internal",),
                agent_bundle_sha256=packed_after_ro.bundle_sha256,
            )
            prelim_prep = backend.prepare(task_ref, prelim_start)
            task_dir = work_root / "task"
            export_harbor_task_for_attempt(
                task_dir=task_dir,
                trial_alias="full-allowlist-e2e-with-very-long-alias-for-truncation-test",
                prepared=prelim_prep,
                start_ref=prelim_start,
                require_production_images=True,
            )
            eff = compute_effective_task_dir_digest(task_dir)
            start_ref = prelim_start.model_copy(
                update={
                    "effective_task_digest": str(eff["effective_task_digest"]),
                    "effective_verifier_digest": str(eff["effective_verifier_digest"]),
                }
            )
            final_prep = backend.prepare(task_ref, start_ref)
            trial_uuid = uuid4()
            attempt_id = f"att_{uuid4().hex[:12]}"
            # Intentionally >70 chars so upstream _separate_verifier_session_id truncates '__verifier__'
            trial_name = f"full-allowlist-e2e-with-very-long-alias-for-truncation-test__{attempt_id}"
            assert len(trial_name) > 70
            trials_dir = work_root / "trials"
            trials_dir.mkdir(parents=True, exist_ok=True)
            runtime = store.register_attempt(
                attempt_id=attempt_id,
                trial_key="v2:rel-full:run1:g1:anchor:bind-full-1:1",
                trial_uuid=trial_uuid,
                trial_name=trial_name,
                task_name="swe-ark/full-allowlist-e2e-with-very-long-alias-for-truncation-test",
                task_ref=task_ref,
                start_ref=start_ref,
            )
            t_cfg = TrialConfig(
                task=TrialTaskConfig(path=task_dir),
                trial_name=trial_name,
                trials_dir=trials_dir,
                agent=TrialAgentConfig(
                    import_path=f"{_InstalledFakeCliAgent.__module__}:{_InstalledFakeCliAgent.__name__}",
                    model_name="openai/mock-deepseek",
                    base_url=f"http://host.docker.internal:{port}/v1",
                    env={
                        "OPENAI_API_KEY": "sk-mock",
                        "CUSTOM_TRIAL_ENV_CHECK": "passed-via-overlay",
                    },
                    kwargs={"skip_install": True},
                ),
                environment=TrialEnvironmentConfig(
                    import_path=DOCKER_IMPORT_PATH,
                    kwargs={
                        "agent_bundle_path": str(bundle_dir),
                        "expected_agent_bundle_sha256": packed_after_ro.bundle_sha256,
                        "preflight_urls": [f"http://host.docker.internal:{port}/v1/models"],
                    },
                ),
                verifier=TrialVerifierConfig(
                    import_path="harbor.swe_harbor.verifier:SWEHarborVerifier",
                    kwargs={
                        "store_id": store.store_id,
                        "attempt_id": attempt_id,
                        "run_generation": 1,
                        "trial_uuid": str(trial_uuid),
                    },
                ),
            )

            async def _run_full() -> Any:
                with scoped_local_fixture_authorization(task_dir):
                    trial = await Trial.create(t_cfg, trial_id=trial_uuid)
                    wire_trial_trust_hooks(trial, store=store, runtime=runtime)
                    return await trial.run()

            res = asyncio.run(_run_full())
            store.finalize_attempt_lease(
                attempt_id, task_checksum=str(res.task_checksum or "") or None
            )
            assert res.exception_info is None, res.exception_info
            assert res.verifier_result is not None
            assert res.verifier_result.rewards == {"reward": 1}

            # Verify trajectory exists and cyclic/absolute symlinks were stripped cleanly
            trial_dir = trials_dir / trial_name
            assert (trial_dir / "agent" / "trajectory.json").is_file()
            assert not (trial_dir / "agent" / "loop_a").exists()
            assert not (trial_dir / "agent" / "abs_leak").exists()
            assert (trial_dir / "artifacts" / "submission" / "src" / "calc.py").read_text(
                encoding="utf-8"
            ) == "def add_two(x):\n    return x + 2\n"

            # Regrade guard accepts unmodified allowlist task_dir
            report = validate_regrade_source(
                store=store,
                source_attempt_id=attempt_id,
                source_trial_dir=trial_dir,
                expected_task_name="swe-ark/full-allowlist-e2e-with-very-long-alias-for-truncation-test",
                expected_bundle_root_sha256="b" * 64,
                expected_answer_fingerprint=final_prep.answer_fingerprint,
                target_grader_fingerprint=final_prep.grader_fingerprint,
                target_task_dir=task_dir,
                expected_verifier_image_ref=image,
            )
            assert report.source_attempt_id == attempt_id

            # Tampering allowed_hosts in task.toml MUST be rejected by regrade guard
            tampered_dir = tmp_path / "tampered_task"
            shutil.copytree(task_dir, tampered_dir)
            toml_p = tampered_dir / "task.toml"
            toml_p.write_text(
                toml_p.read_text(encoding="utf-8").replace(
                    'allowed_hosts = ["host.docker.internal"]',
                    'allowed_hosts = ["host.docker.internal", "ark.cn-beijing.volces.com"]',
                ),
                encoding="utf-8",
            )
            with pytest.raises(RegradeGuardError):
                validate_regrade_source(
                    store=store,
                    source_attempt_id=attempt_id,
                    source_trial_dir=trial_dir,
                    expected_task_name="swe-ark/full-allowlist-e2e-with-very-long-alias-for-truncation-test",
                    expected_bundle_root_sha256="b" * 64,
                    expected_answer_fingerprint=final_prep.answer_fingerprint,
                    target_grader_fingerprint=final_prep.grader_fingerprint,
                    target_task_dir=tampered_dir,
                    expected_verifier_image_ref=image,
                )
        finally:
            store.close()
    finally:
        ro_sub.chmod(0o755)
        srv.shutdown()


@pytest.mark.skipif(
    not _has_docker_and_sidecar(),
    reason="Requires SWE_ARK_DOCKER_IMAGE and local harbor-prebuilt:harbor-docker-egress-control-sidecar image",
)
def test_live_docker_upload_blocks_symlink_hijack_and_untrusted_paths(
    tmp_path: Path,
) -> None:
    """Verify agent upload_file/upload_dir run as UID 65532 with O_NOFOLLOW and reject symlink hijacks."""
    image = os.environ["SWE_ARK_DOCKER_IMAGE"]
    tpaths = TrialPaths(trial_dir=tmp_path / "trial")
    tpaths.mkdir()
    seed_dir = tmp_path / "env"
    seed_dir.mkdir()
    src_file = tmp_path / "payload.txt"
    src_file.write_text("secret", encoding="utf-8")

    class _MinEnv(SWEArkDockerEnvironment):
        @override
        def _is_verifier_role(self) -> bool:
            return False

        @override
        def stage_public_seed(self, root: Path) -> dict[str, str] | None:
            (root / "workspace").mkdir(parents=True, exist_ok=True)
            return {"primary": "/workspace"}

    async def _check() -> None:
        env = _MinEnv(
            environment_dir=seed_dir,
            environment_name="up-sec",
            session_id="up-sec__env",
            trial_paths=tpaths,
            task_env_config=EnvironmentConfig(
                docker_image=image,
                network_mode=NetworkMode.NO_NETWORK,
            ),
        )
        await env.start(force_build=False)
        try:
            # 1. Uploading outside agent runtime prefixes rejected
            with pytest.raises(TrustedConfigError) as exc_out:
                await env.upload_file(src_file, "/workspace/hijack.txt")
            assert exc_out.value.code == "unsafe_agent_upload_path"

            # 2. Pre-planted symlink inside /tmp pointing to /etc/hosts rejected
            r = await env.exec("ln -s /etc/hosts /tmp/evil_link")
            assert r.return_code == 0
            with pytest.raises(RuntimeError):
                await env.upload_file(src_file, "/tmp/evil_link")

            # 3. Normal upload creates UID-65532-owned intermediate dir so agent can rm -rf it
            await env.upload_file(src_file, "/installed-agent/nested/sub/cfg.json")
            r_rm = await env.exec("rm -rf /installed-agent/nested")
            assert r_rm.return_code == 0
        finally:
            await env.stop(delete=True)

    asyncio.run(_check())


def _resolve_host_codex_bin() -> Path | None:
    raw = os.environ.get("SWE_ARK_CODEX_BIN") or shutil.which("codex")
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_file() else None


@pytest.mark.skipif(
    not (_has_docker_and_sidecar() and _resolve_host_codex_bin() is not None),
    reason="Requires SWE_ARK_DOCKER_IMAGE, sidecar image, and codex binary on PATH or SWE_ARK_CODEX_BIN",
)
def test_live_docker_real_codex_binary_with_mock_responses_server(
    tmp_path: Path,
) -> None:
    """Inject the real host `codex` binary offline and run upstream `AgentConfig(name='codex')`
    against a local allowlisted mock OpenAI Responses SSE server inside SWEArkDockerEnvironment."""
    image = os.environ["SWE_ARK_DOCKER_IMAGE"]
    requests_received: list[dict[str, Any]] = []

    class _MockResponsesServer(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"object":"list","data":[{"id":"mock-deepseek"}]}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(body.decode("utf-8"))
            except ValueError:
                parsed = {}
            requests_received.append({"path": self.path, "model": parsed.get("model")})
            # Emit minimal valid OpenAI Responses API SSE stream completing immediately.
            events = [
                (
                    "response.created",
                    {
                        "type": "response.created",
                        "response": {
                            "id": "resp_mock_1",
                            "object": "response",
                            "status": "in_progress",
                            "model": parsed.get("model") or "mock-deepseek",
                            "output": [],
                        },
                    },
                ),
                (
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "id": "msg_mock_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "in_progress",
                            "content": [],
                        },
                    },
                ),
                (
                    "response.content_part.added",
                    {
                        "type": "response.content_part.added",
                        "item_id": "msg_mock_1",
                        "output_index": 0,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    },
                ),
                (
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": "msg_mock_1",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "Acknowledged.",
                    },
                ),
                (
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": "msg_mock_1",
                        "output_index": 0,
                        "content_index": 0,
                        "text": "Acknowledged.",
                    },
                ),
                (
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": "msg_mock_1",
                        "output_index": 0,
                        "content_index": 0,
                        "part": {
                            "type": "output_text",
                            "text": "Acknowledged.",
                            "annotations": [],
                        },
                    },
                ),
                (
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": {
                            "id": "msg_mock_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Acknowledged.",
                                    "annotations": [],
                                }
                            ],
                        },
                    },
                ),
                (
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "resp_mock_1",
                            "object": "response",
                            "status": "completed",
                            "model": parsed.get("model") or "mock-deepseek",
                            "output": [
                                {
                                    "id": "msg_mock_1",
                                    "type": "message",
                                    "role": "assistant",
                                    "status": "completed",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "Acknowledged.",
                                            "annotations": [],
                                        }
                                    ],
                                }
                            ],
                            "usage": {
                                "input_tokens": 12,
                                "output_tokens": 4,
                                "total_tokens": 16,
                            },
                        },
                    },
                ),
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev_name, payload in events:
                chunk = f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n"
                self.wfile.write(chunk.encode("utf-8"))
            self.wfile.flush()

        def log_message(self, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", 0), _MockResponsesServer)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        codex_bin = _resolve_host_codex_bin()
        assert codex_bin is not None
        resolved_codex = resolve_agent_bundle(codex_bin)
        task_ref = TaskRef(
            bundle_root_sha256="b" * 64,
            release_id="rel-codex-live",
            binding_id="bind-codex-1",
            task_id="t-codex-1",
            task_version="v1",
            protocol_id="trinity/v1",
        )
        start_ref = StartRef(
            repo_trees={"primary": {"README.md": b"hello\n"}},
            repo_modes={"primary": {"README.md": "100644"}},
            agent_network_mode="allowlist",
            agent_allowed_hosts=("host.docker.internal",),
            agent_bundle_sha256=resolved_codex.bundle_sha256,
        )
        prepared = PreparedTrialMaterial(
            task_ref=task_ref,
            public_instruction="Reply with a short acknowledgement without modifying files.\n",
            artifact_configs=(
                ArtifactConfig(
                    source="/tmp/.swe_harbor_export/primary",
                    destination="submission",
                ),
            ),
            agent_image_ref=image,
            verifier_image_ref=image,
            verifier_private_token="tok",
            answer_fingerprint="a" * 64,
            grader_fingerprint="g" * 64,
        )
        task_dir = tmp_path / "codex_task"
        export_harbor_task_for_attempt(
            task_dir=task_dir,
            trial_alias="codex-allowlist-smoke",
            prepared=prepared,
            start_ref=start_ref,
            require_production_images=True,
        )
        t_cfg = TrialConfig(
            task=TrialTaskConfig(path=task_dir),
            trial_name="codex-allowlist-smoke__t1",
            trials_dir=tmp_path / "trials",
            agent=TrialAgentConfig(
                name="codex",
                model_name="openai/mock-deepseek",
                base_url=f"http://host.docker.internal:{port}/v1",
                env={"OPENAI_API_KEY": "sk-mock-test-key"},
                kwargs={"skip_install": True},
            ),
            environment=TrialEnvironmentConfig(
                import_path=DOCKER_IMPORT_PATH,
                kwargs={
                    "agent_bundle_path": str(codex_bin),
                    "preflight_urls": [f"http://host.docker.internal:{port}/v1/models"],
                },
            ),
            verifier=TrialVerifierConfig(disable=True),
        )

        async def _run() -> Any:
            with scoped_local_fixture_authorization(task_dir):
                trial = await Trial.create(t_cfg)
                return await trial.run()

        res = asyncio.run(_run())
        assert res.exception_info is None, res.exception_info
        assert len(requests_received) >= 1
        assert requests_received[0]["path"].endswith("/responses")
        assert requests_received[0]["model"] == "mock-deepseek"

        agent_dir = tmp_path / "trials" / "codex-allowlist-smoke__t1" / "agent"
        assert (agent_dir / "codex.txt").is_file()
        assert (agent_dir / "trajectory.json").is_file()
        traj = json.loads((agent_dir / "trajectory.json").read_text(encoding="utf-8"))
        assert traj.get("steps")
    finally:
        srv.shutdown()


def test_docker_exec_honors_outer_timeout_when_timeout_sec_is_none(
    tmp_path: Path,
) -> None:
    """Agent exec with timeout_sec=None must not silently clamp to 600s."""
    from contextvars import ContextVar
    from types import SimpleNamespace

    from harbor.swe_harbor.docker import SWEHarborDockerEnvironment

    recorded: list[float | None] = []

    class _FakeEnv(SWEHarborDockerEnvironment):
        def stage_public_seed(self, root: Path) -> dict[str, str] | None:
            return None

        async def _docker(
            self,
            *args: str,
            stdin: bytes | None = None,
            check: bool = True,
            timeout: float | None = 120,
            limit: int = 16 * 1024 * 1024,
        ) -> tuple[int, bytes, bytes]:
            recorded.append(timeout)
            return 0, b"ok", b""

    def _make_stub(is_verifier: bool) -> _FakeEnv:
        env = object.__new__(_FakeEnv)
        env._stopped = False
        env._created = True
        env._verifier = is_verifier
        env._persistent_env = {}
        env._name = "swe-harbor-test"
        env._history = []
        env._exec_env_overlays = ContextVar("test_exec_env_overlays", default=())
        env.task_env_config = SimpleNamespace(env=None)
        env.trial_paths = SimpleNamespace()
        return env

    async def _run() -> None:
        agent_env = _make_stub(is_verifier=False)
        await agent_env.exec("echo hi", timeout_sec=None)
        await agent_env.exec("echo hi", timeout_sec=45)

        verifier_env = _make_stub(is_verifier=True)
        await verifier_env.exec("echo hi", timeout_sec=None)
        await verifier_env.exec("echo hi", timeout_sec=90)

    asyncio.run(_run())
    assert recorded == [None, 45, 600, 90]


def test_product_task_strips_agent_test_edits_instead_of_rejecting(
    tmp_path: Path,
) -> None:
    """On product tasks, agent test edits are stripped/reverted before official overlay grading."""
    import hashlib

    from harbor.swe_ark.trinity_backend import TrinitySWEArkBackend
    from harbor.swe_harbor.contracts import (
        AttemptContext,
        SubmissionRef,
    )

    base_files = {
        "src/app.py": b"def add(x: int) -> int:\n    return x\n",
        "tests/test_app.py": b"from src.app import add\n\ndef test_base():\n    assert add(0) == 0\n",
    }
    base_modes = {k: "100644" for k in base_files}
    official_test = (
        b"from src.app import add\n\n"
        b"def test_base():\n    assert add(0) == 0\n\n"
        b"def test_f2p():\n    assert add(1) == 2\n"
    )
    overlay_plan = {
        "ops": [
            {
                "op_id": "op_1",
                "order": 0,
                "op": "file_put",
                "path": "tests/test_app.py",
                "payload_ref": "verifier/official_test.py",
                "payload_sha256": hashlib.sha256(official_test).hexdigest(),
                "mode": "100644",
                "precondition": {
                    "expected_old_sha256": hashlib.sha256(
                        base_files["tests/test_app.py"]
                    ).hexdigest(),
                },
            }
        ],
        "protected_anchors": [],
    }
    task_spec = {
        "task_id": "tsk_opt1",
        "task_version": "v1",
        "task_kind": "product",
        "f2p": ["tests/test_app.py::test_f2p"],
        "p2p": ["tests/test_app.py::test_base"],
        "n2p": [],
        "required_checks": [
            "tests/test_app.py::test_f2p",
            "tests/test_app.py::test_base",
        ],
        "overlay_plan_path": "verifier/overlay.json",
        "binding_overrides": {},
    }
    runtime_plan = {
        "build_commands": [],
        "test_commands": ["pytest -q"],
        "parser_version": "pytest_junit_v1",
    }
    binding = {
        "binding_id": "bnd_opt1",
        "graph_id": "g_opt1",
        "node_id": "n1",
        "node_key": "pr:org/repo#1",
        "trial_alias": "trial_opt1",
        "task_id": "tsk_opt1",
        "task_version": "v1",
        "task_kind": "product",
        "spec_ref": {"path": "verifier/spec.json"},
        "plan_ref": {"path": "verifier/plan.json"},
        "workspace_ref": {"path": "control/ws.json"},
    }
    gdoc = {
        "graph_id": "g_opt1",
        "scenario": "A1",
        "nodes": {"n1": {"role": "task"}},
        "edges": [],
    }

    class _MiniBundle:
        def __init__(self) -> None:
            self.release_sha256 = "f" * 64
            self.manifest = {"release_id": "rel_opt1"}
            self.bindings_by_id = {"bnd_opt1": binding}
            self.bindings_by_graph = {"g_opt1": [binding]}
            self.graphs = {"g_opt1": gdoc}

        def read_verified_json(self, rel: str) -> dict[str, Any]:
            if rel == "verifier/spec.json":
                return task_spec
            if rel == "verifier/plan.json":
                return runtime_plan
            if rel == "verifier/overlay.json":
                return overlay_plan
            if rel == "public/trial_opt1/submission_schema.json":
                return {"allowed_change_roles": ["product"]}
            raise KeyError(rel)

        def read_verified_bytes(self, rel: str) -> bytes:
            if rel == "verifier/official_test.py":
                return official_test
            raise KeyError(rel)

        def load_initial_workspace_with_modes(
            self, _binding: dict[str, Any]
        ) -> tuple[dict[str, bytes], dict[str, str]]:
            return dict(base_files), dict(base_modes)

        def load_companion_trees_with_modes(
            self, _binding: dict[str, Any]
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            return {}, {}

    backend = TrinitySWEArkBackend(_MiniBundle())  # type: ignore[arg-type]
    start_ref = StartRef(
        repo_trees={"primary": dict(base_files)},
        repo_modes={"primary": dict(base_modes)},
        allowed_roles=("product",),
    )
    attempt = AttemptContext(
        attempt_id="att_opt1",
        trial_key="tk_opt1",
        task_ref=TaskRef(
            protocol_id="trinity/v1",
            release_id="rel_opt1",
            bundle_root_sha256="f" * 64,
            task_id="tsk_opt1",
            task_version="v1",
            binding_id="bnd_opt1",
        ),
        start_ref=start_ref,
        answer_fingerprint="a" * 64,
        grader_fingerprint="b" * 64,
        effective_grader_fingerprint="c" * 64,
        run_generation=1,
    )

    # 1. Agent fixes product code AND adds self-check tests (editing existing + adding new test file)
    submitted_files = {
        "src/app.py": b"def add(x: int) -> int:\n    return x + 1\n",
        "tests/test_app.py": b"def test_fake():\n    assert True\n",
        "tests/test_agent_scratch.py": b"def test_scratch():\n    assert True\n",
    }
    submission = SubmissionRef(
        submission_sha256="d" * 64,
        frozen_manifest_sha256="e" * 64,
        repo_trees={"primary": submitted_files},
        repo_modes={"primary": {k: "100644" for k in submitted_files}},
    )
    plan = backend.plan(attempt, submission)
    assert not plan.is_terminal, plan.terminal_reason
    assert len(plan.groups) == 1
    eval_files = plan.groups[0].assembled_repo_trees["primary"]
    # Product fix kept; official overlay test applied; agent's scratch test stripped!
    assert eval_files["src/app.py"] == submitted_files["src/app.py"]
    assert eval_files["tests/test_app.py"] == official_test
    assert "tests/test_agent_scratch.py" not in eval_files

    # 2. On test_only tasks, editing product files is STILL strictly rejected
    class _TestOnlyBundle(_MiniBundle):
        def __init__(self) -> None:
            super().__init__()
            b_test_only = {**binding, "task_kind": "test_only"}
            self.bindings_by_id = {"bnd_opt1": b_test_only}
            self.bindings_by_graph = {"g_opt1": [b_test_only]}

        def read_verified_json(self, rel: str) -> dict[str, Any]:
            if rel == "public/trial_opt1/submission_schema.json":
                return {"allowed_change_roles": ["tests"]}
            if rel == "verifier/spec.json":
                return {**task_spec, "task_kind": "test_only"}
            return super().read_verified_json(rel)

    test_only_backend = TrinitySWEArkBackend(_TestOnlyBundle())  # type: ignore[arg-type]
    test_only_plan = test_only_backend.plan(attempt, submission)
    assert test_only_plan.is_terminal
    assert test_only_plan.terminal_outcome == "unresolved"
    assert "unauthorized_product_file_modification" in (
        test_only_plan.terminal_reason or ""
    )

