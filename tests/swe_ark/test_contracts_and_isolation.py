"""Contract, import-isolation, fork-identity, `LocalHostEnvironment` factory, and `SWE-Rectify` protocol readiness tests."""

from __future__ import annotations

import ast
import importlib.metadata
from pathlib import Path

import pytest

import harbor
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import ArtifactConfig, EnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from harbor.swe_ark.grader.similarity import (
    check_strict_directional_coverage_below,
)
from harbor.swe_ark.local_env import LocalHostEnvironment
from harbor.swe_harbor.contracts import (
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
    canonical_sha256,
    map_verdict_to_harbor_result,
)
from harbor.swe_harbor.errors import TrustedConfigError
from harbor.swe_harbor.overlay import apply_unified_patch_to_tree
from harbor.swe_harbor.registry import TrustedProtocolRegistry


def test_fork_identity_and_ast_import_isolation() -> None:
    """Verify imported `harbor` is the local `0.28.0+trinity` fork and respects strict package boundaries."""
    harbor_init = Path(harbor.__file__).resolve()
    expected_src = (Path(__file__).resolve().parents[2] / "src" / "harbor").resolve()
    assert harbor_init.is_relative_to(expected_src)
    assert importlib.metadata.version("harbor") == "0.28.0+trinity"

    swe_hb_files = sorted((expected_src / "swe_harbor").rglob("*.py"))
    swe_ark_files = sorted((expected_src / "swe_ark").rglob("*.py"))
    assert len(swe_hb_files) >= 8
    assert len(swe_ark_files) >= 9

    # 1. Neither `swe_harbor` nor `swe_ark` may import `task_builder` or `dev2task` at runtime.
    for pyf in [*swe_hb_files, *swe_ark_files]:
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    assert root_pkg not in {"task_builder", "dev2task"}, (
                        f"Forbidden import {alias.name} in {pyf}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_pkg = node.module.split(".")[0]
                assert root_pkg not in {"task_builder", "dev2task"}, (
                    f"Forbidden import {node.module} in {pyf}"
                )

    # 2. Common protocol layer `swe_harbor` must NEVER import scenario layer `harbor.swe_ark`!
    for pyf in swe_hb_files:
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("harbor.swe_ark"), (
                        f"Layer violation {alias.name} in {pyf}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("harbor.swe_ark"), (
                    f"Layer violation {node.module} in {pyf}"
                )


def test_directional_coverage_threshold() -> None:
    ten_line_patch = "+++ b/src/core.py\n@@ -1,10 +1,10 @@\n" + "".join(
        f"+result_{i} = compute_val(arg_{i}) + {i}\n" for i in range(10)
    )
    six_line_patch = "+++ b/src/core.py\n@@ -1,6 +1,6 @@\n" + "".join(
        f"+result_{i} = compute_val(arg_{i}) + {i}\n" for i in range(6)
    )
    seven_line_patch = "+++ b/src/core.py\n@@ -1,7 +1,7 @@\n" + "".join(
        f"+result_{i} = compute_val(arg_{i}) + {i}\n" for i in range(7)
    )
    eight_line_patch = "+++ b/src/core.py\n@@ -1,8 +1,8 @@\n" + "".join(
        f"+result_{i} = compute_val(arg_{i}) + {i}\n" for i in range(8)
    )
    assert (
        check_strict_directional_coverage_below(ten_line_patch, six_line_patch).passed
        is True
    )
    assert (
        check_strict_directional_coverage_below(ten_line_patch, seven_line_patch).passed
        is False
    )
    assert (
        check_strict_directional_coverage_below(ten_line_patch, eight_line_patch).passed
        is False
    )


def test_local_host_environment_loads_via_factory_and_enforces_fixture_bounds(
    tmp_path: Path,
) -> None:
    env_cls = EnvironmentFactory.get_environment_class(
        import_path="harbor.swe_ark.local_env:LocalHostEnvironment"
    )
    assert env_cls is LocalHostEnvironment
    assert env_cls.is_fixture is True
    assert env_cls.capabilities.mounted is False
    assert env_cls.capabilities.disable_internet is True

    tpaths = TrialPaths(trial_dir=tmp_path / "trial")
    with pytest.raises(TrustedConfigError) as exc_info:
        env_cls(
            environment_dir=tmp_path / "env",
            environment_name="t",
            session_id="s1",
            trial_paths=tpaths,
            task_env_config=EnvironmentConfig(),
            mounts=[{"type": "bind", "source": "/tmp", "target": "/mnt"}],
        )
    assert exc_info.value.code == "custom_mounts_rejected"


def test_protocol_registry_preflight_and_synthetic_rectify_v1_contract() -> None:
    """Codex Merge Gate #4: verify unknown/reserved protocol & capability deficit fail pre-agent,
    and verify `SWEProtocolBackend` covers SWE-Rectify patch replay, subset pass, empty labels, and stale binary checks.
    """
    reg = TrustedProtocolRegistry()

    # Unknown protocol fails before any agent launches
    with pytest.raises(TrustedConfigError) as exc_unk:
        reg.resolve("unknown/v9")
    assert exc_unk.value.code == "unknown_protocol"

    # Reserved `rectify/v1` fails cleanly before activation
    with pytest.raises(TrustedConfigError) as exc_res:
        reg.resolve("rectify/v1")
    assert exc_res.value.code == "reserved_protocol_inactive"

    class SyntheticRectifyBackend(SWEProtocolBackend):
        def __init__(
            self,
            caps: frozenset[str],
            required_f2p: tuple[str, ...],
            expected_so_sha: str,
        ) -> None:
            self._caps = caps
            self._f2p = required_f2p
            self._expected_so_sha = expected_so_sha

        @property
        def protocol_id(self) -> str:
            return "rectify/v1"

        @property
        def backend_version(self) -> str:
            return "0.1.0-synth"

        @property
        def supported_capabilities(self) -> frozenset[str]:
            return self._caps

        def prepare(
            self, task_ref: TaskRef, start_ref: StartRef
        ) -> PreparedTrialMaterial:
            return PreparedTrialMaterial(
                task_ref=task_ref,
                public_instruction="Fix C extension coords.c",
                artifact_configs=(
                    ArtifactConfig(
                        source="/tmp/.swe_harbor_export/primary",
                        destination="submission",
                    ),
                ),
                agent_image_ref="rectify/pygeos:v1",
                verifier_image_ref="rectify/pygeos:v1@sha256:" + ("a" * 64),
                verifier_private_token="tok",
                answer_fingerprint="ans_fp_1",
                grader_fingerprint="grd_fp_1",
                required_capabilities=task_ref.required_capabilities,
            )

        def plan(
            self, attempt: AttemptContext, submission: SubmissionRef
        ) -> ExecutionPlan:
            if not self._f2p:
                return ExecutionPlan.create(
                    attempt_id=attempt.attempt_id,
                    submission_sha256=submission.submission_sha256,
                    protocol_id=self.protocol_id,
                    is_terminal=True,
                    terminal_outcome="indeterminate",
                    terminal_reason="empty_rectify_f2p_labels",
                )
            base_tree = attempt.start_ref.repo_trees["primary"]
            if submission.submission_kind == "patch":
                ok, applied_tree, reason = apply_unified_patch_to_tree(
                    base_tree, submission.unified_patch or ""
                )
                if not ok:
                    return ExecutionPlan.create(
                        attempt_id=attempt.attempt_id,
                        submission_sha256=submission.submission_sha256,
                        protocol_id=self.protocol_id,
                        is_terminal=True,
                        terminal_outcome="unresolved",
                        terminal_reason=reason,
                    )
            else:
                applied_tree = submission.repo_trees["primary"]
            grp = ExecutionGroupSpec(
                group_id="rectify_product_eval",
                group_kind="product_eval",
                base_digest="base_d",
                assembled_repo_trees={"primary": applied_tree},
                assembled_repo_modes={"primary": {k: "100644" for k in applied_tree}},
                role_description="Rectify C-extension rebuild + subset verification",
                native_rebuild_commands=(
                    {
                        "step_id": "rebuild_c_ext",
                        "argv": ["python", "setup.py", "build_ext", "-i"],
                    },
                ),
                test_commands=({"step_id": "pytest", "argv": ["pytest"]},),
                required_targets=self._f2p,
            )
            return ExecutionPlan.create(
                attempt_id=attempt.attempt_id,
                submission_sha256=submission.submission_sha256,
                protocol_id=self.protocol_id,
                groups=(grp,),
            )

        def decide(
            self,
            attempt: AttemptContext,
            plan: ExecutionPlan,
            observations: tuple[GroupObservation, ...],
        ) -> SWEVerdict:
            if plan.is_terminal:
                return SWEVerdict(
                    attempt_id=attempt.attempt_id,
                    trial_key=attempt.trial_key,
                    protocol_id=self.protocol_id,
                    outcome=plan.terminal_outcome or "indeterminate",
                    reason=plan.terminal_reason or "terminal",
                    plan_sha256=plan.plan_sha256,
                    submission_sha256=plan.submission_sha256,
                    answer_fingerprint=attempt.answer_fingerprint,
                    grader_fingerprint=attempt.grader_fingerprint,
                )
            obs = observations[0]
            # Catch stale prebuilt C-extension binary (`pygeos__pygeos-221` / `traits-1393` failure mode!)
            if obs.loaded_sources.get("lib_coords.so") != self._expected_so_sha:
                return SWEVerdict(
                    attempt_id=attempt.attempt_id,
                    trial_key=attempt.trial_key,
                    protocol_id=self.protocol_id,
                    outcome="indeterminate",
                    reason="stale_prebuilt_binary_loaded",
                    plan_sha256=plan.plan_sha256,
                    submission_sha256=plan.submission_sha256,
                    answer_fingerprint=attempt.answer_fingerprint,
                    grader_fingerprint=attempt.grader_fingerprint,
                )
            # Subset pass check (extra passing tests are welcomed, unlike SWE-rebench exact-set bug!)
            passed_set = {k for k, v in obs.instance_results.items() if v == "pass"}
            ok = set(self._f2p).issubset(passed_set)
            return SWEVerdict(
                attempt_id=attempt.attempt_id,
                trial_key=attempt.trial_key,
                protocol_id=self.protocol_id,
                outcome="resolved" if ok else "unresolved",
                reason="ok" if ok else "f2p_missing",
                plan_sha256=plan.plan_sha256,
                submission_sha256=plan.submission_sha256,
                answer_fingerprint=attempt.answer_fingerprint,
                grader_fingerprint=attempt.grader_fingerprint,
                submetrics={"extra_passed_count": len(passed_set - set(self._f2p))},
            )

    reg.register(
        SyntheticRectifyBackend(frozenset({"argv_exec"}), ("test_3d",), "new_so_sha")
    )

    # Capability deficit rejected BEFORE agent startup
    with pytest.raises(TrustedConfigError) as exc_cap:
        reg.resolve(
            "rectify/v1", required_capabilities=("argv_exec", "native_ext_rebuild")
        )
    assert exc_cap.value.code == "insufficient_backend_capabilities"

    # Activate full capabilities and test: (1) empty label -> None, (2) stale .so -> None, (3) extra passing test -> reward=1 (single key!)
    reg_full = TrustedProtocolRegistry()
    backend_empty = SyntheticRectifyBackend(
        frozenset({"argv_exec", "native_ext_rebuild"}), (), "new_so_sha"
    )
    tref = TaskRef(
        bundle_root_sha256="r",
        release_id="rel",
        binding_id="b1",
        task_id="t1",
        task_version="v1",
        protocol_id="rectify/v1",
        required_capabilities=("argv_exec", "native_ext_rebuild"),
    )
    sref = StartRef(
        repo_trees={"primary": {"src/coords.c": b"int dim = 2;\n"}},
        repo_modes={"primary": {"src/coords.c": "100644"}},
    )
    ctx = AttemptContext(
        attempt_id="a1",
        trial_key="tk1",
        task_ref=tref,
        start_ref=sref,
        answer_fingerprint="ans_fp_1",
        grader_fingerprint="grd_fp_1",
    )
    from harbor.swe_harbor.contracts import tree_and_mode_digest

    patch_sub = SubmissionRef(
        submission_kind="patch",
        submission_sha256="sub1",
        frozen_manifest_sha256="fm1",
        unified_patch="--- a/src/coords.c\n+++ b/src/coords.c\n@@ -1,1 +1,1 @@\n-int dim = 2;\n+int dim = 3;\n",
        patch_base_digests={
            "primary": tree_and_mode_digest(
                sref.repo_trees["primary"], sref.repo_modes["primary"]
            )
        },
    )

    p_empty = backend_empty.plan(ctx, patch_sub)
    v_empty = backend_empty.decide(ctx, p_empty, ())
    assert map_verdict_to_harbor_result(v_empty).rewards is None

    backend_ok = SyntheticRectifyBackend(
        frozenset({"argv_exec", "native_ext_rebuild"}), ("test_3d",), "new_so_sha"
    )
    reg_full.register(backend_ok)
    resolved_b = reg_full.resolve(
        "rectify/v1", required_capabilities=("argv_exec", "native_ext_rebuild")
    )
    plan = resolved_b.plan(ctx, patch_sub)
    assert not plan.is_terminal and plan.groups[0].native_rebuild_commands

    obs_stale = GroupObservation(
        attempt_id="a1",
        submission_sha256="sub1",
        plan_sha256=plan.plan_sha256,
        group_id="rectify_product_eval",
        exec_status="ok",
        loaded_sources={"lib_coords.so": "old_unrebuilt_so_sha"},
        instance_results={"test_3d": "pass", "test_extra_new": "pass"},
        raw_report_sha256=canonical_sha256({"r": 1}),
    )
    v_stale = resolved_b.decide(ctx, plan, (obs_stale,))
    assert v_stale.reason == "stale_prebuilt_binary_loaded"
    assert map_verdict_to_harbor_result(v_stale).rewards is None

    obs_fresh = obs_stale.model_copy(
        update={"loaded_sources": {"lib_coords.so": "new_so_sha"}}
    )
    v_fresh = resolved_b.decide(ctx, plan, (obs_fresh,))
    hb_res = map_verdict_to_harbor_result(v_fresh)
    # Single-key reward enforcement!
    assert hb_res.rewards == {"reward": 1}
    assert v_fresh.submetrics["extra_passed_count"] == 1
