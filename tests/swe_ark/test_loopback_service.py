import json
import os
import runpy
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from harbor.swe_ark.docker_env import SWEArkDockerEnvironment
from harbor.swe_harbor.docker import _loopback_args
from harbor.swe_harbor.errors import TrustedConfigError
from harbor.swe_harbor.native import NATIVE_COMMANDS, NATIVE_PROBE, native_probe_for

_LABEL = "io.swe-ark.loopback-host"
_HOST = "demo.robustperception.io"
_FIXTURE = "io.swe-ark.workflow-fixture"
_SOURCE = "ab85f2a91cc9c2e3f9744d17c08a4015aed65635e2b9e5ccad2372881d9f0834"
_WORKFLOW = "raw.githubusercontent.com"


@pytest.mark.parametrize("labels", [None, {}, {"other": _HOST}])
def test_unlabelled_images_have_no_alias(labels):
    assert _loopback_args(labels) == ()


@pytest.mark.parametrize("host", ["", "localhost", f"{_HOST}:1.2.3.4", "host-gateway"])
def test_unsupported_alias_fails_closed(host):
    with pytest.raises(TrustedConfigError, match="Unsupported offline service"):
        _loopback_args({_LABEL: host})


@pytest.mark.parametrize(
    "labels",
    [
        {_LABEL: _WORKFLOW},
        {_LABEL: _HOST, _FIXTURE: _SOURCE},
        {_LABEL: _WORKFLOW, _FIXTURE: "0" * 64},
        {_FIXTURE: _SOURCE},
    ],
)
def test_workflow_host_needs_matching_service(labels):
    with pytest.raises(TrustedConfigError, match="Unsupported offline service"):
        _loopback_args(labels)


def test_only_the_workflow_suite_uses_a_logical_project_directory():
    go = NATIVE_COMMANDS["go_test_json"]
    env = {"PWD": "/tmp/sdk-go", "SSL_CERT_FILE": "/tmp/workflow-test.pem"}
    assert native_probe_for(go) == NATIVE_PROBE
    for name, value in env.items():
        assert native_probe_for(go, env={name: value}) == NATIVE_PROBE
    assert (
        native_probe_for(NATIVE_COMMANDS["cargo_test_output"], env=env) == NATIVE_PROBE
    )
    probe = native_probe_for(go, env=env)
    assert probe != NATIVE_PROBE
    compile(probe, "<workflow>", "exec")


@pytest.mark.parametrize("different_tree", [True, False])
def test_workflow_project_alias_binds_the_test_to_discovered_files(
    tmp_path, monkeypatch, different_tree
):
    root = tmp_path / "workspace"
    temp = tmp_path / "tmp"
    root.mkdir()
    temp.mkdir()
    (root / "source.go").write_text("package example\n")
    alias = temp / "sdk-go"
    alias.symlink_to(temp if different_tree else root)
    pem = temp / "workflow-test.pem"
    pem.touch()
    report = temp / "report.json"
    group = {
        "SWE_HARBOR_" + field: "1"
        for field in (
            "ATTEMPT_ID",
            "RUN_GENERATION",
            "PLAN_SHA256",
            "GROUP_ID",
            "STEP_IDX",
            "REPO_ALIAS",
            "STEP_NONCE",
        )
    }
    group.update(
        SWE_HARBOR_GROUP_ROOT=str(tmp_path),
        SWE_HARBOR_WORKSPACE_DIR=str(root),
        SWE_HARBOR_REPORT_PATH=str(report),
        SSL_CERT_FILE=str(pem),
    )
    go = NATIVE_COMMANDS["go_test_json"]
    env = {"PWD": "/tmp/sdk-go", "SSL_CERT_FILE": "/tmp/workflow-test.pem"}
    probe = native_probe_for(go, env=env)
    script = tmp_path / "native_probe.py"
    script.write_text(probe)
    package = {"Dir": str(root), "GoFiles": ["source.go"], "ImportPath": "example"}

    def discovery(command, *, env):
        assert command[:2] == ["go", "list"]
        assert env["PWD"] == str(root)
        return json.dumps(package).encode()

    def run(command, *, env, capture_output):
        assert tuple(command) == go and capture_output
        assert env["PWD"] == str(alias)
        event = b'{"Package":"example","Test":"TestOne","Action":"run"}'
        return subprocess.CompletedProcess(command, 0, event, b"")

    monkeypatch.chdir(root)
    with (
        patch.dict(os.environ, group, clear=True),
        patch("sys.argv", ["-c", "go_test_json", *go]),
        patch("subprocess.check_output", discovery),
        patch("subprocess.run", run),
    ):
        if different_tree:
            with pytest.raises(AssertionError):
                runpy.run_path(str(script))
            assert not report.exists()
        else:
            with pytest.raises(SystemExit) as stopped:
                runpy.run_path(str(script))
            assert stopped.value.code == 0
            assert list(json.loads(report.read_bytes())["files"]) == ["source.go"]


@pytest.mark.parametrize(
    "labels", [{_LABEL: _HOST}, {_LABEL: _WORKFLOW, _FIXTURE: _SOURCE}]
)
async def test_each_verifier_group_gets_the_same_offline_service(labels):
    env = object.__new__(SWEArkDockerEnvironment)
    env._created = env._stopped = False
    env._name = "test"
    image = "example.org/offline@sha256:" + "1" * 64
    env.task_env_config = SimpleNamespace(docker_image=image, cpus=2, memory_mb=1024)
    info = json.dumps([{"Config": {"Labels": labels}, "Os": "linux"}])
    docker = AsyncMock(return_value=(0, info.encode(), b""))
    with (
        patch.object(env, "_docker", docker),
        patch.object(env, "_bootstrap", AsyncMock()),
        patch.object(env, "stage_public_seed", return_value=None),
    ):
        try:
            await env.start(force_build=False)
            await env.begin_execution_group()
        finally:
            await env.stop(delete=True)
    docker.assert_any_await("image", "inspect", image)
    creates = [call.args for call in docker.await_args_list if call.args[0] == "create"]
    assert len(creates) == 2
    for args in creates:
        assert args[args.index("--network") + 1] == "none"
        assert args[args.index("--pull") + 1] == "never"
        assert [a for a in args if a.startswith("--add-host")] == [
            f"--add-host={labels[_LABEL]}:127.0.0.1"
        ]
