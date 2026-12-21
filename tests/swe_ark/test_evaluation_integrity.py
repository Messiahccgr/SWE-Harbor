"""End-to-end checks for trustworthy grading, resume and task isolation."""

from __future__ import annotations

import base64
import io
import json
import os
import tarfile
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, override
from unittest.mock import patch

import pytest

import harbor.swe_ark.orchestrator as orch
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig
from harbor.swe_ark.bundle import load_release_bundle
from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.grader.similarity import build_filtered_tree_diff
from harbor.swe_ark.models import AgentSubmission
from harbor.swe_ark.orchestrator import SWEArkGraphOrchestrator
from harbor.swe_ark.trinity_backend import TrinitySWEArkBackend
from harbor.swe_harbor.registry import TrustedControlStore, TrustedProtocolRegistry

TEST_OK = (
    b"from src.calc import add_two\ndef test_add_two():\n    assert add_two(3) == 5\n"
)
CORRECT = {"src/calc.py": b"def add_two(x):\n    return x + 2\n"}


class _WriteAgent(BaseAgent):
    PAYLOAD_FILES: ClassVar[dict[str, bytes]] = {}

    @staticmethod
    @override
    def name() -> str:
        return "fixture-writer"

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        _ = environment

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        _ = instruction
        _ = context
        encoded = {
            rel: base64.b64encode(raw).decode("ascii")
            for rel, raw in self.PAYLOAD_FILES.items()
        }
        payload_b64 = base64.b64encode(json.dumps(encoded).encode()).decode("ascii")
        res = await environment.exec(
            'python3 -c "'
            "import base64, json; from pathlib import Path; "
            f"items = json.loads(base64.b64decode('{payload_b64}').decode()); "
            "[Path('/workspace/' + k).write_bytes(base64.b64decode(v)) for k, v in items.items()]"
            '"'
        )
        assert res.return_code == 0, res.stderr


def _bundle(
    root,
    tests=TEST_OK,
    step=None,
    image=None,
    *,
    missing_product=False,
    build=False,
    companion=None,
):
    ws = {
        "src/__init__.py": b"",
        "src/calc.py": b"def add_two(x):\n    return x\n",
        "tests/test_calc.py": tests,
    }
    if missing_product:
        del ws["src/calc.py"]
    # Build a two-position calculator graph entirely in the pytest temporary directory.
    root = root / "example"
    image = image or "swe-ark/calculator:v1"
    hashes = {}

    def write(rel, data):
        raw = (
            data
            if isinstance(data, bytes)
            else json.dumps(data, sort_keys=True).encode()
        )
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        hashes[rel] = sha256(raw).hexdigest()
        return {"path": rel, "sha256": hashes[rel]}

    def tree(files):
        return {
            "format": "b64_tree.v1",
            "entries": {
                k: {
                    "mode": "100644",
                    "sha256": sha256(v).hexdigest(),
                    "b64": base64.b64encode(v).decode(),
                }
                for k, v in files.items()
            },
        }

    test_step = {
        "step_id": "pytest_run",
        "phase": "test",
        "side": "primary",
        "unit": "u_test",
        "parser_kind": "pytest",
        "argv": ["pytest", "-q"],
        "cwd": "/workspace",
        "env_allowlist": {},
        "timeout_sec": 60,
        **(step or {}),
    }
    steps = [test_step]
    if build:
        steps.insert(
            0,
            dict(
                test_step,
                phase="build",
                step_id="copy_python",
                parser_kind=None,
                argv=[
                    "python3",
                    "-c",
                    (
                        "import os,shutil,sys; assert os.geteuid() != 0; "
                        "open('src/calc.py', 'r+b').close(); shutil.copy(sys.executable, 'python3-local')"
                    ),
                ],
            ),
        )
    gid = "r:org__calc#demo"
    order = ["pr:org/calc#1", "pr:org/calc#2"]
    f2p = ["tests/test_calc.py::test_add_two"]
    nodes = {
        k: {
            "role": "task",
            "kind": "pr",
            "repo": "org/calc",
            "created_at": f"2026-04-0{1 + i * 2}T00:00:00Z",
            "merged_at": f"2026-04-0{2 + i * 2}T00:00:00Z",
            "f2p": f2p,
            "p2p": [],
        }
        for i, k in enumerate(order)
    }
    graph_ref = write(
        "control/final_graphs/C1/demo.json",
        {
            "graph_id": gid,
            "stage": "final",
            "scenario": "C1",
            "topology": "chain",
            "order": order,
            "nodes": nodes,
            "key_connectors": [],
            "edges": [{"edge_kind": "dev", "source": order[0], "target": order[1]}],
        },
    )
    order_ref = write("control/order.jsonl", {"graph_id": gid, "order": order})
    policy = {
        "diff_profile": "git-myers-no-renames-u3",
        "f2_max_coverage_exclusive": 0.7,
        "filter_id": "non_test_non_irrelevant_v1",
        "g2_max_coverage_exclusive": 0.7,
        "git_view_policy": "git_view_policy.v1",
        "hunk_sim": 0.7,
        "similarity_policy_id": "d2t-similarity-v1",
        "tokenizer_id": "d2t_line_tokens_v1",
    }
    policy_digest = sha256(
        json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    bindings = []
    for i, k in enumerate(order):
        alias = f"trial_{i:020x}"
        task = f"tsk_{i:024x}"
        binding = f"bnd_{i:024x}"
        prefix = f"verifier/{task}/v1"
        pub = f"public/{alias}"
        companions = []
        if companion:
            ref = write(
                f"control/assets/companions/{binding}_partner.json", tree(companion)
            )
            companions.append(
                {
                    "alias": "partner",
                    "asset_path": ref["path"],
                    "mount_path": "/companions/partner",
                    "tree_digest": ref["sha256"],
                }
            )
        write(
            f"{pub}/workspace_manifest.json",
            {
                "git_view_receipt": {"mode": "A"},
                "image_ref": image,
                "readonly_companions": companions,
                "trial_alias": alias,
                "workdir": "/workspace",
                "writable_roots": ["."],
            },
        )
        write(
            f"{pub}/submission_schema.json",
            {
                "allowed_change_roles": ["product"],
                "decision_options": [],
                "requires_explicit_decision": False,
                "requires_workspace_tree": True,
            },
        )
        statement = write(
            f"{pub}/instruction.md", b"Fix add_two so it adds two to the input."
        )
        overlay = write(
            f"{prefix}/overlay/overlay_plan.json",
            {
                "copy_id": "copy_ac2fbbcd",
                "ops": [],
                "overlay_version": 1,
                "protected_anchors": [
                    {
                        "anchor_id": "anc_regr_0",
                        "expected_sha256": sha256(tests).hexdigest(),
                        "kind": "whole_file",
                        "path": "tests/test_calc.py",
                        "region_text": None,
                    }
                ],
            },
        )
        witness = write(
            f"{prefix}/reference/witness_tree.json", tree({**ws, **CORRECT})
        )
        spec_ref = write(
            f"{prefix}/task_spec.json",
            {
                "binding_overrides": {},
                "f2p": f2p,
                "n2p": [],
                "node_key": k,
                "overlay_plan_path": overlay["path"],
                "p2p": [],
                "required_checks": f2p,
                "task_id": task,
                "task_kind": "product",
                "task_version": "v1",
                "witness_patch_path": witness["path"],
                "wrong_impl_mutants": [],
            },
        )
        bindings.append(
            {
                "binding_id": binding,
                "graph_id": gid,
                "node_id": k,
                "node_key": k,
                "order_index": i,
                "task_id": task,
                "task_kind": "product",
                "task_version": "v1",
                "trial_alias": alias,
                "dev_predecessors": order[:i],
                "git_view_mode": "A",
                "scenario": "C1",
                "completed_at": nodes[k]["merged_at"],
                "task_time": nodes[k]["created_at"],
                "statement_digest": statement["sha256"],
                "plan_ref": write(
                    f"{prefix}/runtime_plan.json",
                    {"image_ref": image, "plan_version": 1, "steps": steps},
                ),
                "spec_ref": spec_ref,
                "workspace_ref": write(
                    f"control/assets/workspaces/{task}_v1.json", tree(ws)
                ),
                "materials_ref": write(
                    f"control/materials/{alias}.json", {"items": []}
                ),
                "policy_ref": f"swe-ark-policy.v1:{policy_digest}",
            }
        )
    rows = write(
        "control/bindings.jsonl",
        b"".join(json.dumps(row).encode() + b"\n" for row in bindings),
    )
    manifest = write(
        "control/release.json",
        {
            "assets_index": dict(hashes),
            "bindings_digest": rows["sha256"],
            "bundle_version": 1,
            "graph_index": [
                dict(**graph_ref, graph_id=gid, scenario="C1", task_count=len(order))
            ],
            "order_digest": order_ref["sha256"],
            "policy_versions": policy,
            "protocol": 2,
            "release_id": "demo",
            "required_capabilities": ["argv_exec", "timeout", "env_allowlist"],
        },
    )
    write("audit/checksums.json", dict(hashes))
    return load_release_bundle(root, expected_release_sha256=manifest["sha256"])


async def _run(root, bun, files, idx=0, **opts):
    registry = TrustedProtocolRegistry()
    registry.register(TrinitySWEArkBackend(bun))
    store = TrustedControlStore(control_root=root / "control", registry=registry)
    engine = SWEArkGraphOrchestrator(bun, **opts)
    try:
        bid = next(iter(bun.bindings_by_graph.values()))[idx]["binding_id"]
        with patch.object(_WriteAgent, "PAYLOAD_FILES", files):
            out = await engine.run_single_binding_trial_async(
                binding_id=bid,
                attempt_id="initial",
                store=store,
                work_root=root / "work",
                agent_config=AgentConfig(import_path=f"{__name__}:_WriteAgent")
                if files
                else AgentConfig(name="nop"),
            )
        assert out.trial_result.exception_info is None, out.trial_result.exception_info
        replay = store.replay_attempt_decision("initial")
        regrade = await engine.regrade_binding_trial_async(
            source_attempt_id="initial",
            source_trial_dir=out.trial_dir,
            task_dir=out.task_dir,
            store=store,
            work_root=root / "regrade",
        )
        assert regrade.trial_result.exception_info is None
        assert out.grade.resolved == regrade.grade.resolved
        assert (
            replay.outcome
            == {None: "indeterminate", 0: "unresolved", 1: "resolved"}[
                out.grade.resolved
            ]
        )
        return out.grade
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tests,step",
    [
        (
            b"import pytest\n@pytest.fixture\ndef data(tmp_path):\n    return (tmp_path/'absent.json').read_bytes()\n"
            + TEST_OK.replace(b"add_two():", b"add_two(data):"),
            {},
        ),
        (b"import unavailable_fixture_data_library\n" + TEST_OK, {}),
        (TEST_OK, {"parser_kind": "junit_xml", "event_file": "junit.xml"}),
        (TEST_OK, {"required_local_binary": "/workspace/missing/bin/calc"}),
    ],
)
async def test_missing_evidence_never_becomes_a_score(tmp_path, tests, step):
    result = await _run(tmp_path, _bundle(tmp_path, tests, step), CORRECT)
    assert result.resolved is None, result


def test_sealed_diff_ignores_repository_rules_and_handles_type_changes():
    before = {"pkg/code.py": b"old\n"}
    after = {"pkg": b"new\n", "generated/main.py": b"important\n"}
    rules = {".gitignore": b"generated/\n", ".gitattributes": b"*.py -diff\n"}
    diff = build_filtered_tree_diff(before, after)
    assert diff == build_filtered_tree_diff({**rules, **before}, {**rules, **after})
    assert "+important" in diff and "-old" in diff and "+new" in diff
    assert "new mode 100755" in build_filtered_tree_diff(
        after, after, submitted_modes={"pkg": "100755"}
    )


def test_trial_key_round_trip_with_colons():
    from harbor.swe_ark.models import TrialKey

    key = TrialKey(
        release_id="release",
        run_id="r:1",
        stream_id="graph_r:org#1",
        mode="continuous",
        binding_id="b:1",
        attempt=2,
    )
    assert TrialKey.from_str(key.as_str()) == key
    assert key.as_str() != key.model_copy(update={"run_id": "r%3A1"}).as_str()


class _FixAgent:
    def __init__(self):
        self.calls = 0

    def solve(self, inp):
        self.calls += 1
        path = Path(inp.workspace_dir) / "src/calc.py"
        assert path.read_bytes() == b"def add_two(x):\n    return x\n"
        assert "first-position-only" not in inp.model_dump_json()
        path.write_bytes(CORRECT["src/calc.py"])
        return AgentSubmission(
            rationale="first-position-only" if self.calls == 1 else None
        )


@pytest.mark.asyncio
async def test_recover_native_seal_without_reanswer_and_repeat_independently(tmp_path):
    bundle = _bundle(tmp_path)
    state = tmp_path / "state"
    agent = _FixAgent()
    write = orch.atomic_write_json

    def interrupt(path, *args, **kw):
        if path.name == "sealed_submission.json":
            raise OSError("simulated crash")
        return write(path, *args, **kw)

    with (
        patch.object(orch, "atomic_write_json", interrupt),
        pytest.raises(OSError, match="simulated crash"),
    ):
        await SWEArkGraphOrchestrator(bundle, state_dir=state).evaluate_async(
            run_id="same", agent=agent
        )
    assert agent.calls == 1
    engine = SWEArkGraphOrchestrator(bundle, state_dir=state)
    (native_result,) = state.rglob("result.json")
    missing = native_result.rename(native_result.with_suffix(".saved"))
    with pytest.raises(BundleIntegrityError) as err:
        await engine.evaluate_async(run_id="same", agent=agent)
    assert err.value.code == "incomplete_registered_attempt"
    assert agent.calls == 1
    missing.rename(native_result)
    result = await engine.evaluate_async(run_id="same", agent=agent)
    assert [g.resolved for g in result.grades] == [1, 1]
    assert agent.calls == 2
    for prompt in state.rglob("instruction.md"):
        assert "first-position-only" not in prompt.read_text()
    assert len(list(state.rglob("attempt_registration.json"))) == 2
    again = _FixAgent()
    await engine.evaluate_async(run_id="same", agent=again)
    assert not again.calls
    await engine.evaluate_async(run_id="same", agent=again, attempt=2)
    assert again.calls == 2


@pytest.mark.runtime
@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("SWE_ARK_DOCKER_IMAGE"),
    reason="Set SWE_ARK_DOCKER_IMAGE to an offline pytest image digest",
)
@pytest.mark.parametrize(
    "files,expected",
    [
        ({}, 0),
        (CORRECT, 1),
        ({"src/calc.py": b"def add_two(x):\n    return x - 2\n"}, 0),
    ],
)
async def test_pinned_docker_freeze_transfer_replay_and_regrade(
    tmp_path, files, expected
):
    from harbor.models.trial.config import EnvironmentConfig

    bundle = _bundle(tmp_path, image=os.environ["SWE_ARK_DOCKER_IMAGE"])
    result = await _run(
        tmp_path, bundle, files, environment_config=EnvironmentConfig(type="docker")
    )
    assert result.resolved == expected, result


@pytest.mark.runtime
@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("SWE_ARK_DOCKER_IMAGE"),
    reason="Requires a pinned offline pytest Docker image",
)
async def test_docker_graph_isolation_self_test_and_resume(tmp_path):
    from harbor.models.trial.config import EnvironmentConfig

    bundle = _bundle(tmp_path, image=os.environ["SWE_ARK_DOCKER_IMAGE"])
    calls = []

    class RemoteAgent:
        def solve(self, inp):
            assert inp.workspace_dir == "/workspace"
            calls.append(inp.instruction_markdown)
            check = inp.exec_command(
                'test "$(id -u)" != 0 && test ! -e /var/run/docker.sock && test ! -e /tests/test.sh && test ! -e /tmp/.swe_harbor_export'
            )
            assert check.return_code == 0, check
            assert (
                inp.exec_command("grep -Fxq '    return x' src/calc.py").return_code
                == 0
            )
            if len(calls) == 1:
                assert (
                    inp.exec_command(
                        "sed -i 's/return x$/return x + 2/' src/calc.py"
                    ).return_code
                    == 0
                )
                test = inp.exec_command("python3 -m pytest -q")
                assert test.return_code == 0, test
                assert (
                    inp.exec_command(
                        "(sleep 5 && rm -f src/calc.py) >/dev/null 2>&1 &"
                    ).return_code
                    == 0
                )
                return AgentSubmission()
            return AgentSubmission(
                submitted_files={
                    **CORRECT,
                    "tests/test_calc.py": TEST_OK,
                    "src/__init__.py": b"",
                }
            )

    state = tmp_path / "state"
    for _ in range(2):
        engine = SWEArkGraphOrchestrator(
            bundle, state_dir=state, environment_config=EnvironmentConfig(type="docker")
        )
        result = await engine.evaluate_async(run_id="graph", agent=RemoteAgent())
        assert [(g.resolved, g.reason) for g in result.grades] == [
            (1, "all_scenario_and_regression_checks_passed")
        ] * 2
        assert len(calls) == 2
    assert len(list(state.rglob("attempt_registration.json"))) == 2
    assert any(
        json.loads(p.read_bytes())["verified_agent_self_test"]
        for p in state.rglob("swe_harbor_frozen_manifest.json")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step",
    [
        {"parser_kind": "unknown_v9"},
        {"parser_kind": "junit_xml", "event_file": "../raw.xml"},
    ],
)
async def test_bad_plan_rejected_before_agent(tmp_path, step):
    from harbor.swe_harbor.errors import TrustedConfigError

    bundle = _bundle(tmp_path, step=step)
    agent = _FixAgent()
    with pytest.raises(TrustedConfigError):
        await SWEArkGraphOrchestrator(bundle).evaluate_async(
            run_id="preflight", agent=agent
        )
    assert not agent.calls


def test_legacy_parser_alias_conflict():
    from harbor.swe_harbor.errors import TrustedConfigError
    from harbor.swe_harbor.verifier import resolve_test_parser

    with pytest.raises(TrustedConfigError):
        resolve_test_parser({"parser_kind": "pytest", "parser": "junit_xml"})


@pytest.mark.asyncio
async def test_junit_and_authenticated_report_agree(tmp_path):
    bundle = _bundle(
        tmp_path,
        step={
            "parser_kind": "junit_xml",
            "event_file": "results.xml",
            "argv": ["pytest", "-q", "--junitxml=results.xml"],
        },
    )
    grade = await _run(tmp_path, bundle, CORRECT)
    assert grade.resolved == 1, grade.reason
    assert len(list((tmp_path / "control").rglob("raw_reports/*.xml"))) >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("junit", [False, True])
async def test_missing_local_product_confirmed_by_witness(tmp_path, junit):
    step = (
        {
            "parser_kind": "junit_xml",
            "event_file": "/tmp/collection.xml",
            "argv": ["pytest", "-q", "--junitxml=/tmp/collection.xml"],
        }
        if junit
        else {}
    )
    bundle = _bundle(tmp_path, step=step, missing_product=True)
    grade = await _run(tmp_path, bundle, {})
    assert grade.resolved == 0 and grade.reason == "collection_error_in_product_eval"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_partner", [True, False])
async def test_declared_companion_needs_real_import(tmp_path, use_partner):
    partner = {"partner.py": b"def expected():\n    return 5\n"}
    tests = (
        (b"from partner import expected\n" + TEST_OK.replace(b"== 5", b"== expected()"))
        if use_partner
        else TEST_OK
    )
    bundle = _bundle(
        tmp_path,
        tests,
        {"env_allowlist": {"PYTHONPATH": "/companions/partner"}},
        companion=partner,
    )
    grade = await _run(tmp_path, bundle, CORRECT)
    assert grade.resolved == (1 if use_partner else None), grade.reason
    if not use_partner:
        assert "unverified_companion" in grade.reason


@pytest.mark.asyncio
async def test_source_import_is_not_a_binary_load(tmp_path):
    bundle = _bundle(tmp_path, step={"required_local_binary": "/workspace/src/calc.py"})
    result = await _run(tmp_path, bundle, CORRECT)
    assert result.resolved is None and "binary" in result.reason


@pytest.mark.runtime
@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("SWE_ARK_DOCKER_IMAGE"),
    reason="Requires a pinned offline pytest Docker image",
)
async def test_real_binary_loaded_from_build_step(tmp_path):
    from harbor.models.trial.config import EnvironmentConfig
    from harbor.swe_harbor.docker import SWEHarborDockerEnvironment

    binary = "/workspace/python3-local"
    bundle = _bundle(
        tmp_path,
        step={"required_local_binary": binary, "argv": [binary, "-m", "pytest", "-q"]},
        image=os.environ["SWE_ARK_DOCKER_IMAGE"],
        build=True,
    )
    stop_writers = SWEHarborDockerEnvironment.stop_group_writers
    stops = []

    async def probe_stop(self):
        writer = await self.exec("sleep 300 </dev/null >/dev/null 2>&1 & echo $!")
        pid = int(writer.stdout)
        await stop_writers(self)
        check = await self.exec(f"test ! -d /proc/{pid}")
        assert check.return_code == 0
        stops.append(pid)

    with patch.object(SWEHarborDockerEnvironment, "stop_group_writers", probe_stop):
        result = await _run(
            tmp_path,
            bundle,
            CORRECT,
            environment_config=EnvironmentConfig(type="docker"),
        )
    assert len(stops) >= 2
    assert result.resolved == 1, result.reason


def test_production_requires_independent_release_pin(tmp_path):
    from typer.testing import CliRunner

    from harbor.models.trial.config import EnvironmentConfig
    from harbor.swe_ark.cli import swe_ark_app

    bundle = _bundle(tmp_path, image="offline@sha256:" + "1" * 64)
    unpinned = load_release_bundle(bundle.root)
    with pytest.raises(BundleIntegrityError, match="SHA-256"):
        SWEArkGraphOrchestrator(
            unpinned, environment_config=EnvironmentConfig(type="docker")
        )
    args = [
        "export-tasks",
        str(bundle.root),
        "--output-dir",
        str(tmp_path / "tasks"),
        "--json",
        "--require-production-images",
    ]
    cli = CliRunner()
    assert cli.invoke(swe_ark_app, args).exit_code == 1
    assert (
        cli.invoke(swe_ark_app, [*args, "--expected-sha256", "0" * 64]).exit_code == 1
    )
    assert not (tmp_path / "tasks").exists()
    good = cli.invoke(swe_ark_app, [*args, "--expected-sha256", bundle.release_sha256])
    assert good.exit_code == 0, good.output
    assert json.loads(good.stdout)["root_verified"] is True


@pytest.mark.parametrize(
    "path,kind",
    [
        ("workspace/../outside", tarfile.REGTYPE),
        ("workspace/link", tarfile.LNKTYPE),
        ("workspace/device", tarfile.CHRTYPE),
        ("other/repo", tarfile.REGTYPE),
    ],
)
def test_docker_rejects_invalid_copy_entries(tmp_path, path, kind):
    from harbor.swe_harbor.docker import _extract_copy
    from harbor.swe_harbor.errors import SWEHarborError

    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, entry_type in (("workspace", tarfile.DIRTYPE), (path, kind)):
            entry = tarfile.TarInfo(name)
            entry.type = entry_type
            archive.addfile(entry)
    with pytest.raises((SWEHarborError, ValueError)):
        _extract_copy(
            data.getvalue(),
            "/workspace",
            tmp_path / "dest",
            directory=True,
            allow_links=True,
        )
    assert not (tmp_path / "outside").exists()


@pytest.mark.runtime
@pytest.mark.skipif(
    not os.getenv("SWE_ARK_DOCKER_IMAGE"),
    reason="Requires a pinned offline pytest Docker image",
)
def test_run_docker_cli_with_builder_junit_plan_and_cached_results(tmp_path):
    from typer.testing import CliRunner

    from harbor.swe_ark.cli import swe_ark_app

    event_file = "/tmp/tb_junit_py_primary.xml"
    bundle = _bundle(
        tmp_path,
        step={
            "side": "primary",
            "parser_kind": "junit_xml",
            "event_file": event_file,
            "env_allowlist": {"PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C.UTF-8"},
            "argv": ["pytest", "-q", f"--junitxml={event_file}"],
        },
        image=os.environ["SWE_ARK_DOCKER_IMAGE"],
    )
    config = tmp_path / "agent.json"
    config.write_text(
        AgentConfig(name="nop", override_timeout_sec=59).model_dump_json()
    )
    state = tmp_path / "state"
    args = [
        "run-docker",
        str(bundle.root),
        "--state-dir",
        str(state),
        "--run-id",
        "docker-cli",
        "--expected-sha256",
        bundle.release_sha256,
        "--agent-config",
        str(config),
    ]
    runner = CliRunner()
    for _ in range(2):
        result = runner.invoke(swe_ark_app, args)
        assert result.exit_code == 0, (result.exception, result.output)
        doc = json.loads(result.stdout)
        assert doc["ok"] and doc["accounting"]["judgeable_count"] == 2
        assert [g["resolved"] for g in doc["grades"]] == [0, 0]
        assert len(list(state.rglob("attempt_registration.json"))) == 2
        assert len(list(state.rglob("raw_reports/*.xml"))) == 2
    config.write_text(
        AgentConfig(name="nop", override_timeout_sec=60).model_dump_json()
    )
    stale = runner.invoke(swe_ark_app, args)
    assert stale.exit_code == 1
    assert json.loads(stale.stderr)["code"] == "mismatched_recovery_context"
    assert len(list(state.rglob("attempt_registration.json"))) == 2


@pytest.mark.parametrize(
    "step",
    [
        {"argv": "pytest"},
        {"phase": "build"},
        {"argv": ["npm", "test"], "parser_kind": "junit_xml"},
        {"cwd": "/workspace/../host"},
        {"timeout_sec": 0},
    ],
)
def test_docker_preflight_validates_execution_capability(step):
    from harbor.swe_ark.trinity_backend import validate_runtime_plan
    from harbor.swe_harbor.errors import TrustedConfigError

    with pytest.raises(TrustedConfigError):
        validate_runtime_plan(
            {"steps": [{"phase": "test", "argv": ["pytest"], **step}]},
            require_source_probe=True,
        )
