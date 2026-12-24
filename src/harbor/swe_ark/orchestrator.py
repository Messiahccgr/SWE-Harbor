"""SWE-Ark 20-scenario DevScape graph orchestrator running real Terminal-Bench Harbor `Trial`s & `RegradeTrial`s.

Every task position attempt executes through unmodified upstream Harbor:
`trial = await Trial.create(config, trial_id=...)` -> `await trial.run()` (`SingleStepTrial` or `RegradeTrial`),
using `SWEHarborVerifier(BaseVerifier)` in `VerifierEnvironmentMode.SEPARATE` (never Harbor `MultiStepTrial` averaging).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import subprocess
import tempfile
from collections.abc import Coroutine, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Literal
from uuid import UUID, uuid4

from harbor.environments.base import BaseEnvironment
from harbor.models.trial.config import (
    AgentConfig as TrialAgentConfig,
)
from harbor.models.trial.config import (
    EnvironmentConfig as TrialEnvironmentConfig,
)
from harbor.models.trial.config import (
    SourceTrialConfig,
    TrialConfig,
)
from harbor.models.trial.config import (
    TaskConfig as TrialTaskConfig,
)
from harbor.models.trial.config import (
    VerifierConfig as TrialVerifierConfig,
)
from harbor.models.trial.result import TrialResult
from harbor.swe_ark.bundle import (
    LoadedReleaseBundle,
    _materialize_workspace_and_git_view,
    build_neutral_git_admin,
    decode_tree_asset,
    derive_graph_identity,
    materialize_workspace_and_git_view,
    sha256_bytes,
    validate_safe_bundle_relpath,
)
from harbor.swe_ark.docker_env import DOCKER_IMPORT_PATH, SWEArkDockerEnvironment
from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.exporter import (
    export_harbor_task_for_attempt,
    validate_binding_execution,
    validate_release_execution,
)
from harbor.swe_ark.grader import (
    VerifierTestExecutor,
    apply_e2_continuous_handoff,
)
from harbor.swe_ark.grader.scenario_grader import verdict_to_grade_result
from harbor.swe_ark.grader.similarity import is_test_file
from harbor.swe_ark.local_env import (
    LocalHostEnvironment,
    register_agent_port_handle,
    scoped_local_fixture_authorization,
    unregister_agent_port_handle,
)
from harbor.swe_ark.metrics import summarize_benchmark_run
from harbor.swe_ark.models import (
    AgentPort,
    AgentSubmission,
    AgentTrialInput,
    BenchmarkSummary,
    E2EvalMode,
    GradeResult,
    TrialKey,
)
from harbor.swe_ark.statement import public_statement, verify_final_instruction
from harbor.swe_ark.trinity_backend import (
    TrinitySWEArkBackend,
    parse_writable_repo_roots,
)
from harbor.swe_harbor.accounting import (
    AttemptAccountingSummary,
    reconcile_attempt_ledger,
)
from harbor.swe_harbor.agent_bundle import resolve_agent_bundle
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
    tree_and_mode_digest,
)
from harbor.swe_harbor.errors import RegradeGuardError, TrustedConfigError
from harbor.swe_harbor.manifest import capture_host_directory_snapshot
from harbor.swe_harbor.network import (
    DEFAULT_EGRESS_SIDECAR_IMAGE,
    AgentNetworkMode,
    validate_agent_network_policy,
)
from harbor.swe_harbor.registry import (
    RegisteredAttemptRecord,
    TrustedControlStore,
    TrustedProtocolRegistry,
    atomic_write_json,
    encode_collision_free_id,
)
from harbor.swe_harbor.regrade_guard import (
    RegradeValidationReport,
    assert_source_trial_unmodified,
    compute_effective_task_dir_digest,
    validate_regrade_source,
    validate_task_dir_verifier_policy,
)
from harbor.swe_harbor.verifier import GroupExecutorFn, wire_trial_trust_hooks
from harbor.trial.hooks import HookCallback, TrialEvent, TrialHookEvent
from harbor.trial.trial import Trial

_PUBLIC_GIT_RECEIPT_WHITELIST = frozenset({"mode", "structural_fingerprint"})


def run_swe_ark_regrade_preflight(
    *,
    bundle: LoadedReleaseBundle,
    store: TrustedControlStore,
    source_attempt_id: str,
    source_trial_dir: Path,
    target_task_dir: Path | None = None,
    target_backend: SWEProtocolBackend | None = None,
    expected_task_name: str | None = None,
    caller_expected_answer_fingerprint: str | None = None,
    caller_target_grader_fingerprint: str | None = None,
) -> tuple[
    RegradeValidationReport,
    RegisteredAttemptRecord,
    TaskRef,
    StartRef,
    PreparedTrialMaterial,
    str,
]:
    """Single shared regrade preflight used identically by `regrade_binding_trial_async`, recovery cache, and CLI (`R7`, `R14`)."""
    reg_file = store.attempt_dir(source_attempt_id) / "attempt_registration.json"
    inputs_file = store.attempt_dir(source_attempt_id) / "attempt_inputs.json"
    if not reg_file.is_file() or not inputs_file.is_file():
        validate_regrade_source(
            store=store,
            source_attempt_id=source_attempt_id,
            source_trial_dir=source_trial_dir,
            expected_task_name=expected_task_name or "",
            expected_bundle_root_sha256=bundle.release_sha256,
            expected_answer_fingerprint=caller_expected_answer_fingerprint or "",
            target_grader_fingerprint=caller_target_grader_fingerprint or "",
            target_task_dir=target_task_dir,
        )
    src_rec, src_task_ref, src_start_ref = store.load_attempt_inputs(source_attempt_id)
    eff_task_name = (
        expected_task_name
        if (expected_task_name is not None and expected_task_name != "")
        else src_rec.task_name
    )
    backend: SWEProtocolBackend = target_backend or TrinitySWEArkBackend(bundle)

    base_task_ref = src_task_ref
    base_start_ref = src_start_ref
    if (
        src_task_ref.binding_id in bundle.bindings_by_id
        and src_rec.bundle_root_sha256
        and bundle.release_sha256 != src_rec.bundle_root_sha256
    ):
        cand_b = bundle.bindings_by_id[src_task_ref.binding_id]
        b_ws, b_modes, b_git = bundle.load_initial_workspace_full(cand_b)
        b_comps, b_comp_modes = bundle.load_companion_trees_with_modes(cand_b)
        b_w_comps, b_w_comp_modes = bundle.load_writable_companion_trees_with_modes(
            cand_b
        )
        base_task_ref = src_task_ref.model_copy(
            update={"bundle_root_sha256": bundle.release_sha256}
        )
        base_start_ref = src_start_ref.model_copy(
            update={
                "repo_trees": {"primary": b_ws, **b_w_comps},
                "repo_modes": {"primary": b_modes, **b_w_comp_modes},
                "repo_git_admin": {"primary": b_git} if b_git else {},
                "readonly_companions": b_comps,
                "readonly_companion_modes": b_comp_modes,
            }
        )

    if target_task_dir is not None:
        target_eff = compute_effective_task_dir_digest(target_task_dir)
        baseline_prepared = backend.prepare(base_task_ref, base_start_ref)
        baseline_instr_sha = sha256_bytes(
            baseline_prepared.public_instruction.encode("utf-8")
        )
        target_version = str(
            target_eff["task_version_toml"] or base_task_ref.task_version
        )
        target_task_ref = (
            base_task_ref.model_copy(update={"task_version": target_version})
            if target_version == base_task_ref.task_version
            else base_task_ref
        )
        eff_digest_for_fp = base_start_ref.effective_task_digest
        if (
            base_start_ref.effective_task_digest
            or target_eff["instruction_sha256"] != baseline_instr_sha
            or (
                target_eff["task_version_toml"]
                and target_eff["task_version_toml"] != src_task_ref.task_version
            )
            or float(target_eff["agent_timeout_sec"])
            != float(base_start_ref.agent_timeout_sec)
            or str(target_eff["agent_user"]) != str(base_start_ref.agent_user)
            or str(target_eff.get("environment_network_mode") or "no-network")
            != str(base_start_ref.agent_network_mode)
            or tuple(target_eff.get("environment_allowed_hosts") or ())
            != tuple(base_start_ref.agent_allowed_hosts)
        ):
            eff_digest_for_fp = str(target_eff["effective_task_digest"])
        eff_ver_for_fp = (
            str(target_eff["effective_verifier_digest"])
            if (
                base_start_ref.effective_verifier_digest
                or str(target_eff["effective_verifier_digest"])
                != base_start_ref.effective_verifier_digest
            )
            else ""
        )
        target_net_mode = str(
            target_eff.get("environment_network_mode") or base_start_ref.agent_network_mode
        )
        target_allowed_hosts = tuple(
            str(x) for x in (target_eff.get("environment_allowed_hosts") or ())
        )
        target_start_ref = base_start_ref.model_copy(
            update={
                "effective_task_digest": eff_digest_for_fp,
                "effective_verifier_digest": eff_ver_for_fp,
                "agent_timeout_sec": float(target_eff["agent_timeout_sec"]),
                "agent_user": str(target_eff["agent_user"]),
                "agent_network_mode": (
                    "allowlist" if target_net_mode == "allowlist" else "no-network"
                ),
                "agent_allowed_hosts": (
                    target_allowed_hosts if target_net_mode == "allowlist" else ()
                ),
            }
        )
        target_prepared = backend.prepare(target_task_ref, target_start_ref)
        report = validate_regrade_source(
            store=store,
            source_attempt_id=source_attempt_id,
            source_trial_dir=source_trial_dir,
            expected_task_name=eff_task_name,
            expected_bundle_root_sha256=bundle.release_sha256,
            expected_answer_fingerprint=target_prepared.answer_fingerprint,
            target_grader_fingerprint=target_prepared.grader_fingerprint,
            expected_task_id=src_task_ref.task_id,
            expected_task_version=target_version,
            target_task_dir=target_task_dir,
            expected_verifier_image_ref=target_prepared.verifier_image_ref,
        )
        if (
            caller_expected_answer_fingerprint is not None
            and caller_expected_answer_fingerprint != ""
            and caller_expected_answer_fingerprint != target_prepared.answer_fingerprint
        ):
            raise RegradeGuardError(
                f"Caller answer_fingerprint {caller_expected_answer_fingerprint!r} disagrees with derived target {target_prepared.answer_fingerprint!r}",
                code="caller_answer_fingerprint_mismatch",
            )
        if (
            caller_target_grader_fingerprint is not None
            and caller_target_grader_fingerprint != ""
            and caller_target_grader_fingerprint != target_prepared.grader_fingerprint
        ):
            raise RegradeGuardError(
                f"Caller grader_fingerprint {caller_target_grader_fingerprint!r} disagrees with derived target {target_prepared.grader_fingerprint!r}",
                code="caller_grader_fingerprint_mismatch",
            )
        return (
            report,
            src_rec,
            target_task_ref,
            target_start_ref,
            target_prepared,
            "full_source_and_target_task_dir",
        )

    target_task_ref = base_task_ref
    target_start_ref = base_start_ref
    target_prepared = backend.prepare(target_task_ref, target_start_ref)
    eff_target_gfp = (
        caller_target_grader_fingerprint
        if (
            caller_target_grader_fingerprint is not None
            and caller_target_grader_fingerprint != ""
        )
        else target_prepared.grader_fingerprint
    )
    report = validate_regrade_source(
        store=store,
        source_attempt_id=source_attempt_id,
        source_trial_dir=source_trial_dir,
        expected_task_name=eff_task_name,
        expected_bundle_root_sha256=bundle.release_sha256,
        expected_answer_fingerprint=target_prepared.answer_fingerprint,
        target_grader_fingerprint=eff_target_gfp,
        expected_task_id=src_task_ref.task_id,
        expected_task_version=src_task_ref.task_version,
        target_task_dir=None,
        expected_verifier_image_ref=target_prepared.verifier_image_ref,
    )
    if (
        caller_expected_answer_fingerprint is not None
        and caller_expected_answer_fingerprint != ""
        and caller_expected_answer_fingerprint != target_prepared.answer_fingerprint
    ):
        raise RegradeGuardError(
            f"Caller answer_fingerprint {caller_expected_answer_fingerprint!r} disagrees with derived target {target_prepared.answer_fingerprint!r}",
            code="caller_answer_fingerprint_mismatch",
        )
    return (
        report,
        src_rec,
        target_task_ref,
        target_start_ref,
        target_prepared,
        "source_only_no_target_task_dir",
    )


@dataclass(frozen=True)
class OrchestrationRunResult:
    summary: BenchmarkSummary
    grades: tuple[GradeResult, ...]
    accounting: AttemptAccountingSummary | None = None


@dataclass(frozen=True)
class SingleHarborTrialOutcome:
    attempt_id: str
    trial_dir: Path
    task_dir: Path
    trial_result: TrialResult
    verdict: SWEVerdict | None
    grade: GradeResult


CalibrationCategory = Literal[
    "calibrated_discriminating",
    "calibrated_noop_already_satisfied",
    "calibration_failed_oracle_not_resolved",
    "calibration_failed_unexpected_nop_state",
]


def classify_calibration_pair(
    *,
    nop_outcome: SingleHarborTrialOutcome,
    oracle_outcome: SingleHarborTrialOutcome,
) -> CalibrationCategory:
    """Classify `(nop, oracle)` calibration outcomes against the frozen start `W` (Codex §6.2 & m2).

    - Verifies `nop_outcome` and `oracle_outcome` evaluated the exact same binding, task, and `answer_fingerprint`.
    - Standard discriminating bindings: `nop -> {"reward": 0}` and `oracle -> {"reward": 1}`
      -> `"calibrated_discriminating"`.
    - Bindings whose frozen starting workspace `W` already satisfies the target checks (e.g. inherited
      `E2` continuous restraint steps, where `nop` runs tests and gets `{"reward": 1}` with `noop_restraint=False`):
      `nop -> {"reward": 1}` and `oracle -> {"reward": 1}` -> `"calibrated_noop_already_satisfied"`.
    """
    if (
        nop_outcome.grade.binding_id != oracle_outcome.grade.binding_id
        or nop_outcome.trial_result.task_name != oracle_outcome.trial_result.task_name
    ):
        raise TrustedConfigError(
            "Calibration pair mismatch: nop and oracle outcomes belong to different bindings or tasks",
            code="calibration_pair_mismatch",
        )
    if (
        nop_outcome.verdict is not None
        and oracle_outcome.verdict is not None
        and nop_outcome.verdict.answer_fingerprint
        != oracle_outcome.verdict.answer_fingerprint
    ):
        raise TrustedConfigError(
            "Calibration pair mismatch: nop and oracle outcomes ran on different answer_fingerprints",
            code="calibration_pair_mismatch",
        )
    orc_rewards = (
        oracle_outcome.trial_result.verifier_result.rewards
        if oracle_outcome.trial_result.verifier_result is not None
        else None
    )
    if orc_rewards != {"reward": 1}:
        return "calibration_failed_oracle_not_resolved"
    nop_rewards = (
        nop_outcome.trial_result.verifier_result.rewards
        if nop_outcome.trial_result.verifier_result is not None
        else None
    )
    if nop_rewards == {"reward": 0}:
        return "calibrated_discriminating"
    if nop_rewards == {"reward": 1}:
        return "calibrated_noop_already_satisfied"
    return "calibration_failed_unexpected_nop_state"


def _collect_referenced_code_names(code_obj: Any) -> set[str]:
    import types

    names: set[str] = {str(n) for n in code_obj.co_names}
    for c in code_obj.co_consts:
        if isinstance(c, types.CodeType):
            names.update(_collect_referenced_code_names(c))
    return names


_PURE_STDLIB_EXECUTOR_MODULES: frozenset[str] = frozenset(
    {
        "ast",
        "base64",
        "builtins",
        "collections",
        "copy",
        "functools",
        "hashlib",
        "itertools",
        "json",
        "math",
        "operator",
        "posixpath",
        "re",
        "shlex",
        "stat",
        "string",
        "textwrap",
        "types",
        "typing",
    }
)
_DYNAMIC_EXTERNAL_CODE_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "access",
        "compile",
        "environ",
        "eval",
        "exec",
        "exists",
        "getattr",
        "getcwd",
        "getenv",
        "glob",
        "globals",
        "import_module",
        "is_dir",
        "is_fifo",
        "is_file",
        "is_mount",
        "is_socket",
        "is_symlink",
        "iterdir",
        "listdir",
        "locals",
        "lstat",
        "open",
        "read_bytes",
        "read_text",
        "readlink",
        "rglob",
        "samefile",
        "scandir",
        "stat",
        "urlopen",
        "vars",
        "walk",
    }
)
_IGNORED_CLASS_DICT_KEYS: frozenset[str] = frozenset(
    {
        "__annotate__",
        "__annotations__",
        "__dict__",
        "__doc__",
        "__firstlineno__",
        "__module__",
        "__orig_bases__",
        "__parameters__",
        "__qualname__",
        "__slots__",
        "__static_attributes__",
        "__weakref__",
    }
)


def _canonicalize_user_class_mro(
    cls: type, *, seen: tuple[int, ...]
) -> tuple[bool, list[Any]]:
    """Canonicalize all methods, classmethods, staticmethods, properties, descriptors, and class attributes across `cls.__mro__` (`R8`)."""
    import types

    if cls.__module__ == "builtins":
        return False, []
    mro_entries: list[Any] = []
    for base_cls in cls.__mro__:
        if base_cls is object:
            continue
        if base_cls.__module__ == "builtins":
            return False, []
        members: list[list[Any]] = []
        for attr_k, attr_v in sorted(base_cls.__dict__.items()):
            if attr_k in _IGNORED_CLASS_DICT_KEYS or isinstance(
                attr_v, types.MemberDescriptorType
            ):
                continue
            if isinstance(attr_v, (classmethod, staticmethod)):
                ok_m, cm = _canonicalize_executor_state(attr_v.__func__, seen=seen)
                if not ok_m:
                    return False, []
                members.append([str(attr_k), type(attr_v).__name__, cm])
            elif isinstance(attr_v, property):
                ok_p, cp = _canonicalize_executor_state(
                    (attr_v.fget, attr_v.fset, attr_v.fdel), seen=seen
                )
                if not ok_p:
                    return False, []
                members.append([str(attr_k), "property", cp])
            else:
                ok_a, ca = _canonicalize_executor_state(attr_v, seen=seen)
                if not ok_a:
                    return False, []
                members.append([str(attr_k), "attr", ca])
        mro_entries.append(
            [str(base_cls.__module__), str(base_cls.__qualname__), members]
        )
    return True, mro_entries


def _canonicalize_executor_state(
    obj: Any, *, seen: tuple[int, ...] = ()
) -> tuple[bool, Any]:
    """Recursively canonicalize callable/instance/global/slot configuration (`B10b`, `R8`); return `(False, None)` if opaque."""
    import dis
    import functools
    import math
    import re
    import types

    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return False, None
        return True, ["prim", type(obj).__name__, obj]
    if isinstance(obj, bytes):
        return True, ["bytes", sha256_bytes(obj)]
    if isinstance(obj, os.PathLike):
        # R8: Concrete filesystem `Path` / `os.PathLike` handles read external disk state (`exists`, `is_file`, `stat`, etc.)
        # that can change without mutating the Python object; only pure non-OS `PurePath` is value-closed!
        if isinstance(obj, PurePath) and not isinstance(obj, Path):
            return True, ["pure_path", obj.as_posix()]
        return False, None
    if isinstance(obj, re.Pattern):
        return True, ["regex", str(obj.pattern), int(obj.flags)]
    if isinstance(obj, types.ModuleType):
        # R8: Only pure stateless stdlib modules can be fingerprinted by name; any external/config/user module
        # (e.g. `import policy_fixture as cfg` or `os`/`sys`) has mutable state and MUST declare explicit
        # `executor_fingerprint` or disable stale grade cache reuse!
        mod_name = str(getattr(obj, "__name__", ""))
        if mod_name.split(".", 1)[0] in _PURE_STDLIB_EXECUTOR_MODULES:
            return True, ["stdlib_module", mod_name]
        return False, None

    obj_id = id(obj)
    if obj_id in seen:
        return True, ["cycle_ref", seen.index(obj_id)]

    next_seen = (*seen, obj_id)
    if isinstance(obj, (types.BuiltinFunctionType, types.MethodWrapperType)):
        # R8: Bound built-in methods (`cfg.get`, `cfg.__getitem__`, `path.is_file`) carry their receiver on `__self__`!
        # Must canonicalize `__self__` so mutating `cfg["good"]` changes the fingerprint and impure receivers fail closed!
        b_self = getattr(obj, "__self__", None)
        c_self: Any = None
        if b_self is not None:
            ok_bs, c_self = _canonicalize_executor_state(b_self, seen=next_seen)
            if not ok_bs:
                return False, None
        return True, [
            "builtin_callable",
            str(getattr(obj, "__module__", "")),
            str(getattr(obj, "__qualname__", obj.__name__)),
            c_self,
        ]
    if isinstance(obj, (tuple, list)):
        items: list[Any] = []
        for x in obj:
            ok, c_val = _canonicalize_executor_state(x, seen=next_seen)
            if not ok:
                return False, None
            items.append(c_val)
        return True, ["seq", type(obj).__name__, items]

    if isinstance(obj, (set, frozenset)):
        s_items: list[Any] = []
        for x in obj:
            ok, c_val = _canonicalize_executor_state(x, seen=next_seen)
            if not ok:
                return False, None
            s_items.append(c_val)
        s_items.sort(key=canonical_sha256)
        return True, ["set", type(obj).__name__, s_items]

    if isinstance(obj, dict):
        d_items: list[list[Any]] = []
        for k, v in obj.items():
            ok_k, ck = _canonicalize_executor_state(k, seen=next_seen)
            ok_v, cv = _canonicalize_executor_state(v, seen=next_seen)
            if not ok_k or not ok_v:
                return False, None
            d_items.append([ck, cv])
        d_items.sort(key=lambda pair: canonical_sha256(pair[0]))
        return True, ["dict", d_items]

    if isinstance(obj, types.CodeType):
        # R8: Reject function-local imports (`IMPORT_NAME`) of non-pure-stdlib modules and dynamic external lookups!
        if any(str(n) in _DYNAMIC_EXTERNAL_CODE_NAMES for n in obj.co_names):
            return False, None
        instrs = list(dis.get_instructions(obj))
        for idx_i, instr in enumerate(instrs):
            if instr.opname == "IMPORT_NAME":
                mod_arg = str(instr.argval or "")
                top_mod = mod_arg.split(".", 1)[0]
                if (
                    idx_i >= 2
                    and instrs[idx_i - 2].opname == "LOAD_CONST"
                    and instrs[idx_i - 2].argval != 0
                ):
                    return False, None
                if not mod_arg or top_mod not in _PURE_STDLIB_EXECUTOR_MODULES:
                    return False, None
        consts: list[Any] = []
        for c in obj.co_consts:
            ok_c, cc = _canonicalize_executor_state(c, seen=next_seen)
            if not ok_c:
                return False, None
            consts.append(cc)
        return True, [
            "code",
            base64.b64encode(obj.co_code).decode("ascii"),
            list(obj.co_names),
            list(obj.co_varnames),
            list(obj.co_freevars),
            list(obj.co_cellvars),
            obj.co_argcount,
            obj.co_kwonlyargcount,
            consts,
        ]

    if isinstance(obj, functools.partial):
        ok_f, cf = _canonicalize_executor_state(obj.func, seen=next_seen)
        ok_a, ca = _canonicalize_executor_state(obj.args, seen=next_seen)
        ok_kw, ckw = _canonicalize_executor_state(obj.keywords or {}, seen=next_seen)
        if not (ok_f and ok_a and ok_kw):
            return False, None
        return True, ["partial", cf, ca, ckw]

    if isinstance(obj, types.MethodType):
        ok_fn, cfn = _canonicalize_executor_state(obj.__func__, seen=next_seen)
        ok_self, cself = _canonicalize_executor_state(obj.__self__, seen=next_seen)
        if not (ok_fn and ok_self):
            return False, None
        return True, ["method", cfn, cself]

    if isinstance(obj, types.FunctionType):
        ok_code, ccode = _canonicalize_executor_state(obj.__code__, seen=next_seen)
        ok_def, cdef = _canonicalize_executor_state(
            obj.__defaults__ or (), seen=next_seen
        )
        ok_kw, ckw = _canonicalize_executor_state(
            obj.__kwdefaults__ or {}, seen=next_seen
        )
        if not (ok_code and ok_def and ok_kw):
            return False, None
        cells: list[Any] = []
        for cell in obj.__closure__ or ():
            try:
                val = cell.cell_contents
            except ValueError:
                cells.append(["empty_cell"])
                continue
            ok_cl, ccl = _canonicalize_executor_state(val, seen=next_seen)
            if not ok_cl:
                return False, None
            cells.append(ccl)
        # R8: Capture referenced module-level globals (e.g. external config dicts/flags) so mutating them invalidates stale grades!
        ref_globals: dict[str, Any] = {}
        fn_globals = getattr(obj, "__globals__", None)
        if isinstance(fn_globals, dict):
            for gname in sorted(_collect_referenced_code_names(obj.__code__)):
                if gname == "__builtins__" or gname not in fn_globals:
                    continue
                ref_globals[gname] = fn_globals[gname]
        ok_gl, cgl = _canonicalize_executor_state(ref_globals, seen=next_seen)
        if not ok_gl:
            return False, None
        return True, [
            "function",
            str(obj.__module__),
            str(obj.__qualname__),
            ccode,
            cdef,
            ckw,
            cells,
            cgl,
        ]

    if isinstance(obj, type):
        mod_n = str(getattr(obj, "__module__", ""))
        if mod_n == "builtins" or mod_n.startswith(
            ("re", "typing", "collections", "harbor.")
        ):
            return True, [
                "type_ref",
                mod_n,
                str(getattr(obj, "__qualname__", obj.__name__)),
            ]
        ok_mro, cmro = _canonicalize_user_class_mro(obj, seen=next_seen)
        if not ok_mro:
            return False, None
        return True, ["user_type", mod_n, str(obj.__qualname__), cmro]

    # Custom callable or data instance: capture full class MRO (all helper methods/descriptors/attrs) + `__dict__` + `__slots__` (`R8`)!
    cls = type(obj)
    if cls.__module__ == "builtins":
        return False, None

    state_attrs: dict[str, Any] = {}
    has_state_container = False
    if hasattr(obj, "__dict__"):
        has_state_container = True
        for ak, av in vars(obj).items():
            state_attrs[str(ak)] = av
    for base_cls in cls.__mro__:
        if "__slots__" in base_cls.__dict__:
            has_state_container = True
        for attr_k, attr_v in base_cls.__dict__.items():
            if attr_k in ("__dict__", "__weakref__"):
                continue
            if isinstance(attr_v, types.MemberDescriptorType):
                has_state_container = True
                try:
                    state_attrs[str(attr_k)] = attr_v.__get__(obj, cls)
                except AttributeError:
                    state_attrs[str(attr_k)] = ("__uninitialized_slot__",)
                except Exception:  # noqa: BLE001
                    return False, None
    if not has_state_container:
        return False, None

    ok_st, cst = _canonicalize_executor_state(state_attrs, seen=next_seen)
    if not ok_st:
        return False, None
    ok_cls_mro, cls_mro_sig = _canonicalize_user_class_mro(cls, seen=next_seen)
    if not ok_cls_mro:
        return False, None
    return True, [
        "instance",
        str(cls.__module__),
        str(cls.__qualname__),
        cst,
        cls_mro_sig,
    ]


def _compose_effective_grader_fingerprint(
    prepared_grader_fp: str,
    effective_verifier_digest: str,
    executor_fp: str | None,
) -> str:
    """Compose authoritative control-plane `effective_grader_fingerprint` including `executor_fp`, or `""` when un-fingerprintable (`R7`, `R8`)."""
    if executor_fp is None:
        return ""
    return canonical_sha256(
        {
            "grader_fingerprint": prepared_grader_fp,
            "effective_verifier_digest": effective_verifier_digest,
            "executor_fingerprint": executor_fp,
        }
    )


def _compute_executor_fingerprint(fn: VerifierTestExecutor | None) -> str | None:
    """Compute a deterministic configuration+code SHA-256 fingerprint, or `None` if un-fingerprintable (`B10b`)."""
    if fn is None:
        return "default_structured_runner.v2"
    explicit_attr = getattr(fn, "executor_fingerprint", None) or getattr(
        fn, "EXECUTOR_FINGERPRINT", None
    )
    if callable(explicit_attr):
        val = explicit_attr()
        if isinstance(val, str) and val.strip():
            return canonical_sha256({"explicit_executor_fp": val.strip()})
        return None
    if isinstance(explicit_attr, str) and explicit_attr.strip():
        return canonical_sha256({"explicit_executor_fp": explicit_attr.strip()})

    ok, canonical_tree = _canonicalize_executor_state(fn, seen=())
    if not ok:
        return None
    return canonical_sha256({"canonical_executor_v3": canonical_tree})


def _audit_materialized_git_receipt_on_host(
    ws_root: Path, expected_git_receipt: dict[str, Any]
) -> None:
    """Host-only runtime audit of materialized `.git` closure against `private_git_view_receipt` (`B7`)."""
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
            "Materialized workspace .git closure failed HEAD/tree verification",
            code="invalid_restored_git_view",
        )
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
        head_chk.stdout.strip() != expected_git_receipt.get("head_commit_oid")
        or tree_chk.stdout.strip() != expected_git_receipt.get("tree_oid")
        or actual_refs != (expected_git_receipt.get("refs_snapshot") or {})
        or len(actual_oids) != expected_git_receipt.get("physical_object_count")
        or actual_obj_digest != expected_git_receipt.get("object_set_digest")
    ):
        raise BundleIntegrityError(
            "Materialized .git closure failed host-side private_git_view_receipt audit!",
            code="git_view_receipt_audit_failed",
        )


def _wire_host_git_receipt_audit_hook(
    trial: Trial, expected_git_receipt: dict[str, Any] | None
) -> None:
    if expected_git_receipt is None:
        return

    async def _on_agent_start(_event: TrialHookEvent) -> None:
        env = trial.agent_environment
        if isinstance(env, LocalHostEnvironment) and env.root_dir is not None:
            ws_root = env.resolve_container_path("/workspace")
            _audit_materialized_git_receipt_on_host(ws_root, expected_git_receipt)
        elif isinstance(env, SWEArkDockerEnvironment):
            with tempfile.TemporaryDirectory() as td:
                ws_root = Path(td) / "workspace"
                await env.copy_git_view(ws_root)
                _audit_materialized_git_receipt_on_host(ws_root, expected_git_receipt)

    cb: HookCallback = _on_agent_start
    trial.add_hook(TrialEvent.AGENT_START, cb)


def _submission_from_verified(v_sub: SubmissionRef) -> AgentSubmission:
    return AgentSubmission(
        submitted_files=v_sub.repo_trees.get("primary", {}),
        submitted_modes=v_sub.repo_modes.get("primary", {}),
        submitted_companion_files={
            k: v for k, v in v_sub.repo_trees.items() if k != "primary"
        },
        submitted_companion_modes={
            k: v for k, v in v_sub.repo_modes.items() if k != "primary"
        },
        submission_mode="physical",
        decision=v_sub.decision,
        rationale=v_sub.rationale,
        self_verified_noop=v_sub.self_verified_noop,
        self_verification_evidence=v_sub.self_verification_evidence,
        has_unresolved_merge_conflicts=bool(v_sub.unmerged_git_repos),
    )


def _is_submission_authorized_for_handoff(
    *,
    v_sub: SubmissionRef,
    start_ref: StartRef,
) -> bool:
    """Verify Hop-1 submission passes repository & role write permissions and carries no unmerged conflicts (`B11`)."""
    if v_sub.unmerged_git_repos:
        return False
    allowed_aliases = set(start_ref.writable_repo_roots)
    if (
        not set(v_sub.repo_trees).issubset(allowed_aliases)
        or "primary" not in v_sub.repo_trees
    ):
        return False
    allowed_roles = set(start_ref.allowed_roles or ("product",))
    for alias in sorted(v_sub.repo_trees):
        s_files = start_ref.repo_trees.get(alias, {})
        s_modes = {
            k: (start_ref.repo_modes.get(alias) or {}).get(k, "100644") for k in s_files
        }
        c_files = v_sub.repo_trees[alias]
        c_modes = {
            k: (v_sub.repo_modes.get(alias) or {}).get(k, s_modes.get(k, "100644"))
            for k in c_files
        }
        for rel in set(s_files) | set(c_files):
            try:
                norm = validate_safe_bundle_relpath(rel, forbid_git=True)
            except BundleIntegrityError:
                return False
            if s_files.get(rel) == c_files.get(rel) and s_modes.get(rel) == c_modes.get(
                rel
            ):
                continue
            if is_test_file(norm):
                if "tests" not in allowed_roles:
                    return False
            else:
                if "product" not in allowed_roles:
                    return False
    return True


def _encode_submission_record(
    sub: AgentSubmission,
    *,
    context_fingerprint: str,
    trusted_for_handoff: bool = True,
    source_attempt_id: str = "",
    source_trial_name: str = "",
    task_rel_dir: str = "",
) -> dict[str, Any]:
    files = sub.submitted_files or {}
    payload = {
        "submitted_files_b64": {
            validate_safe_bundle_relpath(k, forbid_git=True): base64.b64encode(
                v
            ).decode("ascii")
            for k, v in sorted(files.items())
        },
        "submitted_modes": {
            validate_safe_bundle_relpath(k, forbid_git=True): m
            for k, m in sorted(sub.submitted_modes.items())
        },
        "submitted_companion_files_b64": {
            ca: {
                validate_safe_bundle_relpath(k, forbid_git=True): base64.b64encode(
                    v
                ).decode("ascii")
                for k, v in sorted(cf.items())
            }
            for ca, cf in sorted(sub.submitted_companion_files.items())
        },
        "submitted_companion_modes": {
            ca: {
                validate_safe_bundle_relpath(k, forbid_git=True): m
                for k, m in sorted(cm.items())
            }
            for ca, cm in sorted(sub.submitted_companion_modes.items())
        },
        "submission_mode": sub.submission_mode,
        "decision": sub.decision,
        "rationale": sub.rationale,
        "self_verified_noop": sub.self_verified_noop,
        "self_verification_evidence": sub.self_verification_evidence,
        "has_unresolved_merge_conflicts": sub.has_unresolved_merge_conflicts,
    }
    payload_sha = canonical_sha256(payload)
    return {
        "context_fingerprint": context_fingerprint,
        "trusted_for_handoff": trusted_for_handoff,
        "source_attempt_id": source_attempt_id,
        "source_trial_name": source_trial_name,
        "task_rel_dir": task_rel_dir,
        "payload_sha256": payload_sha,
        "payload": payload,
    }


def _decode_submission_record(
    envelope: dict[str, Any], *, expected_context_fingerprint: str
) -> AgentSubmission:
    if envelope.get("context_fingerprint") != expected_context_fingerprint:
        raise BundleIntegrityError(
            "Persisted sealed_submission belongs to a different ReleaseBundle root, spec, or starting workspace!",
            code="mismatched_recovery_context",
        )
    doc = envelope.get("payload")
    if not isinstance(doc, dict):
        raise BundleIntegrityError(
            "Malformed sealed_submission payload", code="corrupt_recovery_submission"
        )
    actual_sha = canonical_sha256(doc)
    if actual_sha != envelope.get("payload_sha256"):
        raise BundleIntegrityError(
            "Persisted sealed_submission SHA-256 mismatch",
            code="corrupt_recovery_submission",
        )
    files = {
        validate_safe_bundle_relpath(k, forbid_git=True): base64.b64decode(
            v.encode("ascii"), validate=True
        )
        for k, v in sorted((doc.get("submitted_files_b64") or {}).items())
    }
    modes = {
        validate_safe_bundle_relpath(k, forbid_git=True): str(m)
        for k, m in sorted((doc.get("submitted_modes") or {}).items())
    }
    comp_files = {
        ca: {
            validate_safe_bundle_relpath(k, forbid_git=True): base64.b64decode(
                v.encode("ascii"), validate=True
            )
            for k, v in sorted((cf or {}).items())
        }
        for ca, cf in sorted((doc.get("submitted_companion_files_b64") or {}).items())
    }
    comp_modes = {
        ca: {
            validate_safe_bundle_relpath(k, forbid_git=True): str(m)
            for k, m in sorted((cm or {}).items())
        }
        for ca, cm in sorted((doc.get("submitted_companion_modes") or {}).items())
    }
    return AgentSubmission(
        submitted_files=files,
        submitted_modes=modes,
        submitted_companion_files=comp_files,
        submitted_companion_modes=comp_modes,
        submission_mode=doc.get("submission_mode") or "auto",
        decision=doc.get("decision"),
        rationale=doc.get("rationale"),
        self_verified_noop=bool(doc.get("self_verified_noop", False)),
        self_verification_evidence=str(doc.get("self_verification_evidence") or ""),
        has_unresolved_merge_conflicts=bool(
            doc.get("has_unresolved_merge_conflicts", False)
        ),
    )


def _run_coro_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async Harbor `Trial` coroutine cleanly whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(asyncio.run, coro)
        return fut.result()


def make_test_executor_group_runner(
    bundle: LoadedReleaseBundle,
    test_executor: VerifierTestExecutor,
) -> GroupExecutorFn:
    """Adapt a `VerifierTestExecutor` to `SWEHarborVerifier`'s isolated `GroupExecutorFn` (`B14`)."""

    def _run_group(
        attempt: AttemptContext,
        plan: ExecutionPlan,
        group: ExecutionGroupSpec,
        _env: BaseEnvironment,
    ) -> GroupObservation:
        binding = bundle.bindings_by_id[attempt.task_ref.binding_id]
        runtime_plan = bundle.read_verified_json(binding["plan_ref"]["path"])
        primary_tree = dict(group.assembled_repo_trees["primary"])
        enriched_plan = {
            **runtime_plan,
            "_group_id": group.group_id,
            "_assembled_repos": group.assembled_repo_trees,
            "_readonly_companions": group.readonly_companion_trees,
        }
        non_test_primary = {
            k: v for k, v in primary_tree.items() if not is_test_file(k)
        }
        non_test_p_modes = {
            k: (group.assembled_repo_modes.get("primary") or {}).get(k, "100644")
            for k in non_test_primary
        }
        loaded_sources = {
            "fixture:primary": tree_and_mode_digest(non_test_primary, non_test_p_modes),
            **{
                f"fixture:companion:{ca}": tree_and_mode_digest(
                    {ck: cv for ck, cv in ct.items() if not is_test_file(ck)},
                    group.readonly_companion_modes.get(ca),
                )
                for ca, ct in sorted(group.readonly_companion_trees.items())
            },
        }
        events, sides_ran, infra_err = test_executor(primary_tree, enriched_plan)
        return GroupObservation(
            attempt_id=attempt.attempt_id,
            submission_sha256=plan.submission_sha256,
            plan_sha256=plan.plan_sha256,
            group_id=group.group_id,
            run_generation=attempt.run_generation,
            exec_status="infra_error" if infra_err is not None else "ok",
            attribution_proven=infra_err is None,
            report_complete=infra_err is None,
            infra_error=infra_err,
            loaded_sources=loaded_sources if infra_err is None else {},
            sides_executed=tuple(sorted(sides_ran)),
            instance_results=events,
            raw_report_sha256=canonical_sha256(
                {
                    "events": events,
                    "sides": sorted(sides_ran),
                    "err": infra_err,
                    "loaded": loaded_sources,
                }
            ),
            evidence_refs=("fixture_callback",),
        )

    return _run_group


class SWEArkGraphOrchestrator:
    """Executes SWE-Ark development graphs via real Harbor `Trial.create` + `trial.run()` lifecycles."""

    def __init__(
        self,
        bundle: LoadedReleaseBundle,
        *,
        test_executor: VerifierTestExecutor | None = None,
        state_dir: Path | None = None,
        workspace_sealing: Literal["physical", "strict_auto"] = "strict_auto",
        environment_config: TrialEnvironmentConfig | None = None,
        agent_network_mode: AgentNetworkMode = "no-network",
        agent_allowed_hosts: Sequence[str] = (),
        agent_preflight_urls: Sequence[str] = (),
        agent_bundle_path: Path | str | None = None,
        egress_sidecar_image: str = DEFAULT_EGRESS_SIDECAR_IMAGE,
    ) -> None:
        self._bundle = bundle
        self._test_executor = test_executor
        self._workspace_sealing = workspace_sealing
        self._env_config = environment_config or TrialEnvironmentConfig(
            import_path="harbor.swe_ark.local_env:LocalHostEnvironment",
            delete=True,
        )
        if self._env_config.import_path is None and self._env_config.type == "docker":
            self._env_config = self._env_config.model_copy(
                update={"type": None, "import_path": DOCKER_IMPORT_PATH}
            )
        self._docker = self._env_config.import_path == DOCKER_IMPORT_PATH
        if self._docker and not bundle.root_verified:
            raise BundleIntegrityError(
                "Docker requires a trusted release SHA-256", code="missing_release_pin"
            )
        if self._docker and test_executor is not None:
            raise BundleIntegrityError(
                "Docker evaluation requires structured verifier evidence",
                code="docker_fixture_executor",
            )
        _reserved_env_kwargs = {
            "agent_bundle_path",
            "expected_agent_bundle_sha256",
            "preflight_urls",
            "egress_sidecar_image",
            "skip_network_preflight",
        }
        smuggled = sorted(
            _reserved_env_kwargs & set((self._env_config.kwargs or {}).keys())
        )
        if smuggled:
            raise TrustedConfigError(
                f"Reserved environment kwargs {smuggled!r} must be passed via SWEArkGraphOrchestrator parameters",
                code="reserved_environment_kwargs",
            )
        self._agent_network_policy = validate_agent_network_policy(
            agent_network_mode,
            agent_allowed_hosts,
            agent_preflight_urls,
            is_verifier=False,
            require_preflight_urls=True,
            egress_sidecar_image=egress_sidecar_image,
        )
        if not self._docker and self._agent_network_policy.network_mode != "no-network":
            raise TrustedConfigError(
                "Allowlist agent networking is only supported with Docker evaluation",
                code="fixture_network_forbidden",
            )
        if not self._docker and agent_bundle_path is not None:
            raise TrustedConfigError(
                "Offline agent bundle injection is only supported with Docker evaluation",
                code="fixture_agent_bundle_forbidden",
            )
        self._agent_bundle_info = (
            resolve_agent_bundle(agent_bundle_path)
            if agent_bundle_path is not None
            else None
        )
        self._base_env_config = self._env_config
        if self._docker:
            env_kwargs = dict(self._env_config.kwargs or {})
            if self._agent_network_policy.uses_egress_sidecar:
                env_kwargs["egress_sidecar_image"] = (
                    self._agent_network_policy.egress_sidecar_image
                )
                if self._agent_network_policy.preflight_urls:
                    env_kwargs["preflight_urls"] = list(
                        self._agent_network_policy.preflight_urls
                    )
            if self._agent_bundle_info is not None:
                env_kwargs["agent_bundle_path"] = self._agent_bundle_info.source_path
                env_kwargs["expected_agent_bundle_sha256"] = (
                    self._agent_bundle_info.bundle_sha256
                )
            if env_kwargs != dict(self._env_config.kwargs or {}):
                self._env_config = self._env_config.model_copy(
                    update={"kwargs": env_kwargs}
                )
        self._state_dir = state_dir.resolve() if state_dir is not None else None
        if self._state_dir is not None:
            if self._state_dir == self._bundle.root or self._state_dir.is_relative_to(
                self._bundle.root
            ):
                raise BundleIntegrityError(
                    "Harbor state_dir must reside outside immutable ReleaseBundle!",
                    code="state_inside_bundle",
                )
            self._state_dir.mkdir(parents=True, exist_ok=True)

    def _build_execution_schedule(
        self,
        graph_ids: list[str],
        *,
        f2_shuffle_seed: int = 42,
    ) -> list[dict[str, Any]]:
        non_f2_bindings: list[dict[str, Any]] = []
        f2_queues: list[list[dict[str, Any]]] = []

        for gid in sorted(graph_ids):
            b_seq = list(self._bundle.bindings_by_graph[gid])
            if not b_seq:
                continue
            if str(self._bundle.graphs[gid]["scenario"]) == "F2":
                f2_queues.append(b_seq)
            else:
                non_f2_bindings.extend(b_seq)

        rng = random.Random(f2_shuffle_seed)
        f2_interleaved: list[dict[str, Any]] = []
        pointers = [0] * len(f2_queues)
        active_indices = [i for i, q in enumerate(f2_queues) if q]
        while active_indices:
            chosen_q = rng.choice(active_indices)
            idx = pointers[chosen_q]
            f2_interleaved.append(f2_queues[chosen_q][idx])
            pointers[chosen_q] += 1
            if pointers[chosen_q] >= len(f2_queues[chosen_q]):
                active_indices.remove(chosen_q)

        return non_f2_bindings + f2_interleaved

    def _trial_ledger_dir(self, tkey: TrialKey) -> Path | None:
        if self._state_dir is None:
            return None
        safe_key = encode_collision_free_id(tkey.as_str(), label="trial_key")
        d = self._state_dir / "trials" / safe_key
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _prepare_task_and_start_refs(
        self,
        *,
        binding: dict[str, Any],
        start_ws: dict[str, bytes],
        start_modes: dict[str, str],
        start_git_admin: dict[str, bytes],
        expected_git_receipt: dict[str, Any] | None = None,
        active_handoff_plan: dict[str, Any] | None = None,
        handoff_receipt_sha256: str = "",
        extra_writable_trees: dict[str, dict[str, bytes]] | None = None,
        extra_writable_modes: dict[str, dict[str, str]] | None = None,
        excluded_untracked_dirs: dict[str, tuple[str, ...]] | None = None,
        agent_timeout_sec: float = 600.0,
        agent_user: str = "agent",
    ) -> tuple[TaskRef, StartRef]:
        _ = expected_git_receipt  # Private receipt stays host-only; NEVER placed in StartRef (`B7`)!
        bid = str(binding["binding_id"])
        alias = str(binding["trial_alias"])
        pub_ws_man = self._bundle.read_verified_json(
            f"public/{alias}/workspace_manifest.json"
        )
        sub_schema = self._bundle.read_verified_json(
            f"public/{alias}/submission_schema.json"
        )
        companion_trees, companion_modes = self._bundle.load_companion_trees_with_modes(
            binding
        )

        writable_map = parse_writable_repo_roots(
            pub_ws_man.get("writable_roots"),
            workdir=str(pub_ws_man.get("workdir") or "/workspace"),
        )

        trusted_w_comps, trusted_w_comp_modes = (
            self._bundle.load_writable_companion_trees_with_modes(binding)
        )
        repo_trees: dict[str, dict[str, bytes]] = {"primary": start_ws}
        repo_modes: dict[str, dict[str, str]] = {"primary": start_modes}
        for w_alias in sorted(set(writable_map) - {"primary"}):
            if extra_writable_trees is not None and w_alias in extra_writable_trees:
                repo_trees[w_alias] = extra_writable_trees[w_alias]
                repo_modes[w_alias] = (extra_writable_modes or {}).get(w_alias) or {
                    k: "100644" for k in extra_writable_trees[w_alias]
                }
            elif w_alias in trusted_w_comps:
                repo_trees[w_alias] = trusted_w_comps[w_alias]
                repo_modes[w_alias] = trusted_w_comp_modes.get(w_alias) or {
                    k: "100644" for k in trusted_w_comps[w_alias]
                }
            else:
                raise TrustedConfigError(
                    f"Dual-write binding {bid!r} declares writable repo {w_alias!r} without a verified starting workspace W",
                    code="missing_dual_write_start_tree",
                )

        pub_git_rec = pub_ws_man.get("git_view_receipt")
        public_git_receipts: dict[str, dict[str, Any]] = {}
        if isinstance(pub_git_rec, dict):
            public_git_receipts["primary"] = {
                k: v
                for k, v in pub_git_rec.items()
                if k in _PUBLIC_GIT_RECEIPT_WHITELIST
            }

        task_ref = TaskRef(
            bundle_root_sha256=self._bundle.release_sha256,
            release_id=str(self._bundle.manifest["release_id"]),
            binding_id=bid,
            task_id=str(binding["task_id"]),
            task_version=str(binding["task_version"]),
            protocol_id="trinity/v1",
            required_capabilities=tuple(
                str(x)
                for x in (self._bundle.manifest.get("required_capabilities") or ())
            ),
        )
        start_ref = StartRef(
            repo_trees=repo_trees,
            repo_modes=repo_modes,
            repo_git_admin={"primary": start_git_admin} if start_git_admin else {},
            git_receipts=public_git_receipts,
            readonly_companions=companion_trees,
            readonly_companion_modes=companion_modes,
            writable_repo_roots=writable_map or {"primary": "/workspace"},
            allowed_roles=tuple(
                str(r) for r in (sub_schema.get("allowed_change_roles") or ["product"])
            ),
            excluded_untracked_dirs=excluded_untracked_dirs or {},
            active_handoff_plan=active_handoff_plan,
            handoff_receipt_sha256=handoff_receipt_sha256,
            agent_timeout_sec=float(agent_timeout_sec),
            agent_user=agent_user,
            agent_network_mode=self._agent_network_policy.network_mode,
            agent_allowed_hosts=self._agent_network_policy.allowed_hosts,
            agent_bundle_sha256=(
                self._agent_bundle_info.bundle_sha256
                if self._agent_bundle_info is not None
                else ""
            ),
        )
        return task_ref, start_ref

    async def run_single_binding_trial_async(
        self,
        *,
        binding_id: str,
        agent_config: TrialAgentConfig,
        store: TrustedControlStore,
        work_root: Path,
        trial_key: TrialKey | None = None,
        attempt_id: str | None = None,
        include_calibration_oracle: bool = False,
        calibration_oracle_files: dict[str, bytes] | None = None,
        calibration_oracle_modes: dict[str, str] | None = None,
        calibration_oracle_decision: dict[str, Any] | None = None,
        excluded_untracked_dirs: dict[str, tuple[str, ...]] | None = None,
        extra_writable_trees: dict[str, dict[str, bytes]] | None = None,
        extra_writable_modes: dict[str, dict[str, str]] | None = None,
        trial_hook_registrars: tuple[Any, ...] = (),
        verifier_config_override: TrialVerifierConfig | None = None,
    ) -> SingleHarborTrialOutcome:
        """Run one binding through unmodified upstream Harbor `Trial.create` + `trial.run()`."""
        if self._docker and store.group_executor is not None:
            raise TrustedConfigError(
                "Docker requires the structured verifier",
                code="docker_fixture_executor",
            )
        binding = self._bundle.bindings_by_id[binding_id]
        gid = str(binding["graph_id"])
        if self._docker:
            validate_binding_execution(self._bundle, binding, production=True)
        gdoc = self._bundle.graphs[gid]
        scenario = str(gdoc["scenario"])
        alias = str(binding["trial_alias"])
        _, _, expected_mode, _, _ = derive_graph_identity(gdoc, str(binding["node_id"]))

        start_ws, start_modes_raw, git_admin = self._bundle.load_initial_workspace_full(
            binding
        )
        start_modes = {k: start_modes_raw.get(k, "100644") for k in start_ws}
        task_spec = self._bundle.read_verified_json(binding["spec_ref"]["path"])
        b_ov = (task_spec.get("binding_overrides") or {}).get(binding_id) or {}
        exp_git_rec = b_ov.get("private_git_view_receipt") if git_admin else None

        tkey = trial_key or TrialKey(
            release_id=str(self._bundle.manifest["release_id"]),
            run_id="single",
            stream_id=f"graph_{gid}",
            mode="anchor",
            binding_id=binding_id,
            attempt=1,
        )
        eff_attempt_id = attempt_id or f"att_{uuid4().hex[:16]}"
        safe_att_dir = encode_collision_free_id(eff_attempt_id, label="attempt_id")
        eff_timeout = float(agent_config.override_timeout_sec or 600.0)

        task_ref, prelim_start_ref = self._prepare_task_and_start_refs(
            binding=binding,
            start_ws=start_ws,
            start_modes=start_modes,
            start_git_admin=git_admin,
            excluded_untracked_dirs=excluded_untracked_dirs,
            extra_writable_trees=extra_writable_trees,
            extra_writable_modes=extra_writable_modes,
            agent_timeout_sec=eff_timeout,
        )
        prelim_backend = store.registry.resolve(
            task_ref.protocol_id, required_capabilities=task_ref.required_capabilities
        )
        prelim_prepared = prelim_backend.prepare(task_ref, prelim_start_ref)

        task_dir = work_root / "tasks" / safe_att_dir / alias
        trials_dir = work_root / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        export_harbor_task_for_attempt(
            task_dir=task_dir,
            trial_alias=alias,
            prepared=prelim_prepared,
            start_ref=prelim_start_ref,
            expected_git_mode=expected_mode,
            agent_timeout_sec=eff_timeout,
            include_calibration_oracle=include_calibration_oracle,
            calibration_oracle_files=calibration_oracle_files,
            calibration_oracle_modes=calibration_oracle_modes,
            calibration_oracle_decision=calibration_oracle_decision,
            authorize_fixture=False,
            require_production_images=self._docker,
        )

        eff_info = compute_effective_task_dir_digest(
            task_dir,
            agent_timeout_override_sec=agent_config.override_timeout_sec,
        )
        validate_task_dir_verifier_policy(
            eff_info,
            expected_verifier_image_ref=prelim_prepared.verifier_image_ref,
        )
        start_ref = prelim_start_ref.model_copy(
            update={
                "effective_task_digest": str(eff_info["effective_task_digest"]),
                "effective_verifier_digest": str(eff_info["effective_verifier_digest"]),
                "agent_timeout_sec": float(eff_info["agent_timeout_sec"]),
                "agent_user": str(eff_info["agent_user"]),
            }
        )
        final_single_prep = prelim_backend.prepare(task_ref, start_ref)
        single_exec_fp = _compute_executor_fingerprint(self._test_executor)
        single_eff_gfp = _compose_effective_grader_fingerprint(
            final_single_prep.grader_fingerprint,
            start_ref.effective_verifier_digest,
            single_exec_fp,
        )

        trial_uuid = uuid4()
        trial_name = f"{alias}__{safe_att_dir}"
        runtime = store.register_attempt(
            attempt_id=eff_attempt_id,
            trial_key=tkey.as_str(),
            trial_uuid=trial_uuid,
            trial_name=trial_name,
            task_name=f"swe-ark/{alias.lower()}",
            task_ref=task_ref,
            start_ref=start_ref,
            effective_grader_fingerprint=single_eff_gfp,
        )

        v_cfg = verifier_config_override or TrialVerifierConfig(
            import_path="harbor.swe_harbor.verifier:SWEHarborVerifier",
            kwargs={
                "store_id": store.store_id,
                "attempt_id": eff_attempt_id,
                "run_generation": runtime.record.run_generation,
                "trial_uuid": str(trial_uuid),
            },
        )
        t_cfg = TrialConfig(
            task=TrialTaskConfig(path=task_dir),
            trial_name=trial_name,
            trials_dir=trials_dir,
            agent=agent_config,
            environment=self._env_config,
            verifier=v_cfg,
        )
        t_chk_single = ""
        with scoped_local_fixture_authorization(task_dir):
            try:
                trial = await Trial.create(t_cfg, trial_id=trial_uuid)
                wire_trial_trust_hooks(trial, store=store, runtime=runtime)
                _wire_host_git_receipt_audit_hook(trial, exp_git_rec)
                for reg_fn in trial_hook_registrars:
                    reg_fn(trial, runtime)
                trial_result = await trial.run()
                t_chk_single = str(trial_result.task_checksum or "")
            finally:
                store.finalize_attempt_lease(
                    eff_attempt_id,
                    task_checksum=t_chk_single or None,
                )

        verdict, _ = store.load_versioned_verdict(eff_attempt_id)
        if verdict is not None:
            grade = verdict_to_grade_result(
                verdict=verdict,
                trial_key=tkey,
                binding=binding,
                scenario=scenario,
            )
        else:
            exc_reason = (
                f"verifier_unstarted:{trial_result.exception_info.exception_type}"
                if trial_result.exception_info is not None
                else "verifier_unstarted"
            )
            grade = GradeResult(
                trial_key=tkey.as_str(),
                graph_id=gid,
                scenario=scenario,
                binding_id=binding_id,
                node_key=str(binding["node_key"]),
                mode=tkey.mode,
                resolved=None,
                reason=exc_reason,
            )

        return SingleHarborTrialOutcome(
            attempt_id=eff_attempt_id,
            trial_dir=trials_dir / trial_name,
            task_dir=task_dir,
            trial_result=trial_result,
            verdict=verdict,
            grade=grade,
        )

    async def regrade_binding_trial_async(
        self,
        *,
        source_attempt_id: str,
        source_trial_dir: Path,
        task_dir: Path,
        store: TrustedControlStore,
        work_root: Path,
        target_backend: TrinitySWEArkBackend | None = None,
        run_generation: int = 2,
        executor_fingerprint_override: str | None = None,
        use_executor_fp_override: bool = False,
    ) -> SingleHarborTrialOutcome:
        """Validate `source_trial_dir` + `task_dir` with `regrade_guard` and run real upstream Harbor `RegradeTrial` (`B9`, `B10`, `R14`)."""
        if self._docker and store.group_executor is not None:
            raise TrustedConfigError(
                "Docker requires the structured verifier",
                code="docker_fixture_executor",
            )
        backend: SWEProtocolBackend = target_backend or TrinitySWEArkBackend(
            self._bundle
        )
        (
            report,
            src_rec,
            src_task_ref,
            target_start_ref,
            target_prepared,
            _,
        ) = run_swe_ark_regrade_preflight(
            bundle=self._bundle,
            store=store,
            source_attempt_id=source_attempt_id,
            source_trial_dir=source_trial_dir,
            target_task_dir=task_dir,
            target_backend=backend,
        )
        binding = self._bundle.bindings_by_id[src_task_ref.binding_id]
        if self._docker:
            validate_binding_execution(self._bundle, binding, production=True)
        gid = str(binding["graph_id"])
        scenario = str(self._bundle.graphs[gid]["scenario"])

        regrade_attempt_id = f"{source_attempt_id}__regrade_g{run_generation}"
        safe_regrade_dir = encode_collision_free_id(
            regrade_attempt_id, label="regrade_attempt_id"
        )
        regrade_uuid = uuid4()
        regrade_trial_name = (
            f"{src_rec.trial_name}__regrade_g{run_generation}_{safe_regrade_dir[-10:]}"
        )
        regrade_trials_dir = work_root / f"regrade_trials_g{run_generation}"
        regrade_trials_dir.mkdir(parents=True, exist_ok=True)

        regrade_exec_fp = (
            executor_fingerprint_override
            if use_executor_fp_override
            else _compute_executor_fingerprint(self._test_executor)
        )
        regrade_eff_gfp = _compose_effective_grader_fingerprint(
            target_prepared.grader_fingerprint,
            target_start_ref.effective_verifier_digest,
            regrade_exec_fp,
        )

        # B9: Bind `backend_override=backend` per-attempt without mutating `store.registry`!
        regrade_rt = store.register_attempt(
            attempt_id=regrade_attempt_id,
            trial_key=src_rec.trial_key,
            trial_uuid=regrade_uuid,
            trial_name=regrade_trial_name,
            task_name=src_rec.task_name,
            task_ref=src_task_ref,
            start_ref=target_start_ref,
            run_generation=run_generation,
            is_regrade=True,
            source_attempt_id=source_attempt_id,
            backend_override=backend,
            effective_grader_fingerprint=regrade_eff_gfp,
        )
        regrade_rt.frozen_manifest = report.frozen_manifest
        regrade_rt.freeze_status = "ok"

        regrade_env_config = self._base_env_config
        t_cfg = TrialConfig(
            task=TrialTaskConfig(path=task_dir),
            trial_name=regrade_trial_name,
            trials_dir=regrade_trials_dir,
            source_trial=SourceTrialConfig(
                action="regrade",
                type="local",
                trial_id=UUID(report.source_trial_uuid),
                path=source_trial_dir,
            ),
            environment=regrade_env_config,
            verifier=TrialVerifierConfig(
                import_path="harbor.swe_harbor.verifier:SWEHarborVerifier",
                kwargs={
                    "store_id": store.store_id,
                    "attempt_id": regrade_attempt_id,
                    "run_generation": run_generation,
                    "trial_uuid": str(regrade_uuid),
                },
            ),
        )
        t_chk_regrade = ""
        with scoped_local_fixture_authorization(task_dir):
            try:
                regrade_trial = await Trial.create(t_cfg, trial_id=regrade_uuid)
                wire_trial_trust_hooks(regrade_trial, store=store, runtime=regrade_rt)
                trial_result = await regrade_trial.run()
                t_chk_regrade = str(trial_result.task_checksum or "")
                assert_source_trial_unmodified(report)
            finally:
                store.finalize_attempt_lease(
                    regrade_attempt_id,
                    task_checksum=t_chk_regrade or None,
                )

        verdict, _ = store.load_versioned_verdict(regrade_attempt_id)
        tkey = TrialKey.from_str(src_rec.trial_key)
        if verdict is not None:
            grade = verdict_to_grade_result(
                verdict=verdict, trial_key=tkey, binding=binding, scenario=scenario
            )
        else:
            grade = GradeResult(
                trial_key=tkey.as_str(),
                graph_id=gid,
                scenario=scenario,
                binding_id=src_task_ref.binding_id,
                node_key=str(binding["node_key"]),
                mode=tkey.mode,
                resolved=None,
                reason="regrade_verifier_unstarted",
            )

        return SingleHarborTrialOutcome(
            attempt_id=regrade_attempt_id,
            trial_dir=regrade_trials_dir / regrade_trial_name,
            task_dir=task_dir,
            trial_result=trial_result,
            verdict=verdict,
            grade=grade,
        )

    def evaluate(
        self,
        *,
        run_id: str,
        agent: AgentPort | TrialAgentConfig,
        mode: E2EvalMode = "anchor",
        graph_ids: list[str] | None = None,
        f2_shuffle_seed: int = 42,
        attempt: int = 1,
        extra_writable_trees_by_binding: dict[str, dict[str, dict[str, bytes]]]
        | None = None,
        extra_writable_modes_by_binding: dict[str, dict[str, dict[str, str]]]
        | None = None,
    ) -> OrchestrationRunResult:
        """Synchronous entrypoint executing the full DevScape graph stream over real Harbor `Trial.run()`s."""
        return _run_coro_sync(
            self.evaluate_async(
                run_id=run_id,
                agent=agent,
                mode=mode,
                graph_ids=graph_ids,
                f2_shuffle_seed=f2_shuffle_seed,
                attempt=attempt,
                extra_writable_trees_by_binding=extra_writable_trees_by_binding,
                extra_writable_modes_by_binding=extra_writable_modes_by_binding,
            )
        )

    async def evaluate_async(
        self,
        *,
        run_id: str,
        agent: AgentPort | TrialAgentConfig,
        mode: E2EvalMode = "anchor",
        graph_ids: list[str] | None = None,
        f2_shuffle_seed: int = 42,
        attempt: int = 1,
        extra_writable_trees_by_binding: dict[str, dict[str, dict[str, bytes]]]
        | None = None,
        extra_writable_modes_by_binding: dict[str, dict[str, dict[str, str]]]
        | None = None,
    ) -> OrchestrationRunResult:
        """Execute selected graphs along topological order & F2 blind queue via real Harbor `SingleStepTrial`s & `RegradeTrial`s."""
        selected_gids = (
            sorted(graph_ids) if graph_ids is not None else sorted(self._bundle.graphs)
        )
        if (
            not selected_gids
            or len(selected_gids) != len(set(selected_gids))
            or set(selected_gids) - set(self._bundle.graphs)
        ):
            raise BundleIntegrityError(
                "Select distinct graph IDs from this release",
                code="invalid_graph_selection",
            )
        if not run_id.strip():
            raise BundleIntegrityError("A run ID is required", code="missing_run_id")
        if attempt < 1:
            raise BundleIntegrityError(
                "Attempt must be positive", code="invalid_attempt"
            )
        graph_timeout = (
            float(agent.override_timeout_sec or 600.0)
            if isinstance(agent, TrialAgentConfig)
            else 600.0
        )
        validate_release_execution(self._bundle, selected_gids, production=self._docker)
        schedule = self._build_execution_schedule(
            selected_gids, f2_shuffle_seed=f2_shuffle_seed
        )
        release_id = str(self._bundle.manifest["release_id"])
        bundle_root_sha = self._bundle.release_sha256

        backend = TrinitySWEArkBackend(self._bundle)
        registry = TrustedProtocolRegistry()
        registry.register(backend)
        group_runner = (
            make_test_executor_group_runner(self._bundle, self._test_executor)
            if self._test_executor is not None
            else None
        )
        executor_fp = _compute_executor_fingerprint(self._test_executor)

        run_slot = encode_collision_free_id(
            f"v2:{run_id}:{mode}:att{attempt}", label="run_slot"
        )
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"swe_ark_hb_{run_slot[:24]}_")
        cleanup = ExitStack()
        try:
            ephemeral_root = Path(temp_ctx.name).resolve()
            # B10: Persist `trials_work_root` inside `self._state_dir` when configured so source `result.json`,
            # `artifacts/manifest.json`, and `task_dir` remain intact on disk for cross-process `RegradeTrial`!
            if self._state_dir is not None:
                control_root = self._state_dir / "control_plane" / run_slot
                trials_work_root = self._state_dir / "harbor_work" / run_slot
                trials_work_root.mkdir(parents=True, exist_ok=True)
            else:
                control_root = ephemeral_root / "control_plane"
                trials_work_root = ephemeral_root / "harbor_work"
                trials_work_root.mkdir(parents=True, exist_ok=True)

            store = TrustedControlStore(
                control_root=control_root,
                registry=registry,
                forbidden_overlap_roots=(self._bundle.root, trials_work_root),
                group_executor=group_runner,
            )

            cleanup.callback(store.close)
            grades: list[GradeResult] = []
            expected_attempt_ids: list[str] = []
            trial_results_by_attempt: dict[str, TrialResult | None] = {}
            expected_eff_fp_by_attempt: dict[str, str | None] = {}
            completed_by_graph: dict[str, set[str]] = {
                gid: set() for gid in selected_gids
            }
            binding_by_graph_node: dict[tuple[str, str], str] = {
                (str(b["graph_id"]), str(b["node_id"])): str(b["binding_id"])
                for gid in selected_gids
                for b in self._bundle.bindings_by_graph[gid]
            }
            prev_sealed_tree_by_graph: dict[
                str, tuple[str, dict[str, bytes], dict[str, str]]
            ] = {}
            handoff_blocked_graphs: set[str] = set()
            paired_f2_targets: set[str] = set()

            for step_idx, binding in enumerate(schedule):
                gid = str(binding["graph_id"])
                gdoc = self._bundle.graphs[gid]
                bid = str(binding["binding_id"])
                node_id = str(binding["node_id"])
                scenario = str(gdoc["scenario"])
                node_key = str(binding["node_key"])
                alias = str(binding["trial_alias"])
                _, projected_dev, expected_mode, _, _ = derive_graph_identity(
                    gdoc, node_id
                )

                tkey = TrialKey(
                    release_id=release_id,
                    run_id=run_id,
                    stream_id=f"graph_{gid}",
                    mode=mode,
                    binding_id=bid,
                    attempt=attempt,
                )
                base_attempt_id = f"att_{run_slot[:24]}_{step_idx}_{hashlib.sha256(tkey.as_str().encode()).hexdigest()[:12]}"
                tdir = self._trial_ledger_dir(tkey)

                if gid in handoff_blocked_graphs:
                    blk_id = base_attempt_id
                    if store.get_persisted_record(blk_id) is None:
                        store.record_blocked_attempt(
                            attempt_id=blk_id,
                            trial_key=tkey.as_str(),
                            task_name=f"swe-ark/{alias.lower()}",
                            protocol_id="trinity/v1",
                            blocked_reason="blocked_by_handoff",
                        )
                    expected_attempt_ids.append(blk_id)
                    grades.append(
                        GradeResult(
                            trial_key=tkey.as_str(),
                            graph_id=gid,
                            scenario=scenario,
                            binding_id=bid,
                            node_key=node_key,
                            mode=mode,
                            resolved=None,
                            reason="blocked_by_handoff",
                        )
                    )
                    continue

                anchor_ws, ws_modes_raw, git_admin = (
                    self._bundle.load_initial_workspace_full(binding)
                )
                anchor_modes = {k: ws_modes_raw.get(k, "100644") for k in anchor_ws}
                active_ho_plan: dict[str, Any] | None = None
                ho_receipt_sha = ""
                is_e2_handoff_step = (
                    scenario == "E2"
                    and mode == "continuous"
                    and gid in prev_sealed_tree_by_graph
                )
                if is_e2_handoff_step:
                    prev_bid, prev_tree, prev_modes = prev_sealed_tree_by_graph[gid]
                    ho_plan_rel = f"verifier/handoffs/{prev_bid}/{bid}/plan.json"
                    try:
                        ho_plan = self._bundle.read_verified_json(ho_plan_rel)
                    except BundleIntegrityError:
                        ho_plan = {
                            "supported": False,
                            "unsupported_reason": "missing_handoff_plan",
                        }
                    active_ho_plan = ho_plan
                    ext_diff: str | None = None
                    ext_patch_rel = ho_plan.get("external_delta_patch_path")
                    if isinstance(ext_patch_rel, str) and ext_patch_rel:
                        ext_diff = self._bundle.read_verified_bytes(
                            ext_patch_rel
                        ).decode("utf-8")
                    base_tree_p: dict[str, bytes] | None = None
                    base_modes_p: dict[str, str] | None = None
                    base_tree_rel = ho_plan.get("base_tree_path")
                    if isinstance(base_tree_rel, str) and base_tree_rel:
                        base_tree_p, base_modes_p = decode_tree_asset(
                            self._bundle.read_verified_json(base_tree_rel)
                        )
                    merge_res = apply_e2_continuous_handoff(
                        prev_submitted_product_tree=prev_tree,
                        prev_submitted_modes=prev_modes,
                        handoff_plan=ho_plan,
                        external_delta_diff=ext_diff,
                        base_tree_override=base_tree_p,
                        base_modes_override=base_modes_p,
                        next_anchor_workspace=anchor_ws,
                        next_anchor_modes=anchor_modes,
                    )
                    if not merge_res.ok:
                        handoff_blocked_graphs.add(gid)
                        if store.get_persisted_record(base_attempt_id) is None:
                            store.record_blocked_attempt(
                                attempt_id=base_attempt_id,
                                trial_key=tkey.as_str(),
                                task_name=f"swe-ark/{alias.lower()}",
                                protocol_id="trinity/v1",
                                blocked_reason="continuous_handoff_conflict",
                            )
                        expected_attempt_ids.append(base_attempt_id)
                        grades.append(
                            GradeResult(
                                trial_key=tkey.as_str(),
                                graph_id=gid,
                                scenario=scenario,
                                binding_id=bid,
                                node_key=node_key,
                                mode=mode,
                                resolved=None,
                                reason="continuous_handoff_conflict",
                            )
                        )
                        continue
                    start_ws = merge_res.merged_tree
                    start_modes = {
                        k: merge_res.merged_modes.get(k, anchor_modes.get(k, "100644"))
                        for k in start_ws
                    }
                    # B11 & M2: Rebuild clean detached-HEAD neutral `.git` root preserving modes & symlinks,
                    # and bind full anchor+merged+git digests into `active_ho_plan` & `ho_receipt_sha`!
                    start_git_admin = build_neutral_git_admin(
                        start_ws,
                        start_modes,
                        commit_time_iso=str(binding["task_time"]),
                    )
                    anchor_digest_val = tree_and_mode_digest(anchor_ws, anchor_modes)
                    merged_digest_val = tree_and_mode_digest(start_ws, start_modes)
                    git_digest_val = tree_and_mode_digest(start_git_admin, {})
                    prev_sub_digest_val = tree_and_mode_digest(prev_tree, prev_modes)
                    ho_plan_sha_val = canonical_sha256(ho_plan)
                    active_ho_plan = {
                        **(active_ho_plan or {}),
                        "prev_binding_id": prev_bid,
                        "binding_id": bid,
                        "handoff_plan_sha256": ho_plan_sha_val,
                        "prev_submitted_digest": prev_sub_digest_val,
                        "anchor_start_digest": anchor_digest_val,
                        "merged_start_digest": merged_digest_val,
                        "git_admin_digest": git_digest_val,
                    }
                    ho_receipt_sha = canonical_sha256(
                        {
                            "prev_bid": prev_bid,
                            "bid": bid,
                            "handoff_plan_sha256": ho_plan_sha_val,
                            "prev_submitted_digest": prev_sub_digest_val,
                            "anchor_digest": anchor_digest_val,
                            "merged_digest": merged_digest_val,
                            "git_digest": git_digest_val,
                        }
                    )
                else:
                    start_ws = anchor_ws
                    start_modes = anchor_modes
                    start_git_admin = git_admin

                # Include F2 target metrics only for completed mainline predecessors.
                if (
                    scenario == "F2"
                    and expected_mode == "D"
                    and len(projected_dev) == 1
                ):
                    mainline_nid = next(iter(projected_dev))
                    f2_mainline_bid = binding_by_graph_node.get((gid, mainline_nid))
                    if (
                        f2_mainline_bid is not None
                        and f2_mainline_bid in completed_by_graph[gid]
                    ):
                        paired_f2_targets.add(bid)

                task_spec = self._bundle.read_verified_json(binding["spec_ref"]["path"])
                b_ov = (task_spec.get("binding_overrides") or {}).get(bid) or {}

                extra_w_trees = (extra_writable_trees_by_binding or {}).get(bid)
                extra_w_modes = (extra_writable_modes_by_binding or {}).get(bid)
                prelim_task_ref, prelim_start_ref = self._prepare_task_and_start_refs(
                    binding=binding,
                    start_ws=start_ws,
                    start_modes=start_modes,
                    start_git_admin=start_git_admin,
                    active_handoff_plan=active_ho_plan,
                    handoff_receipt_sha256=ho_receipt_sha,
                    extra_writable_trees=extra_w_trees,
                    extra_writable_modes=extra_w_modes,
                    agent_timeout_sec=graph_timeout,
                )
                prelim_prepared = backend.prepare(prelim_task_ref, prelim_start_ref)

                verify_final_instruction(prelim_prepared.public_instruction)
                git_admin_digest = tree_and_mode_digest(start_git_admin, {})
                env_dump_for_ctx = self._base_env_config.model_dump(mode="json")
                context_fp = canonical_sha256(
                    {
                        "trial_key": tkey.as_str(),
                        "bundle_release_sha256": bundle_root_sha,
                        "answer_fingerprint_base": prelim_prepared.answer_fingerprint,
                        "git_admin_digest": git_admin_digest,
                        "sealing_mode": self._workspace_sealing,
                        "environment_sha256": canonical_sha256(env_dump_for_ctx),
                        "agent_config_sha256": canonical_sha256(
                            agent.model_dump(mode="json")
                        )
                        if isinstance(agent, TrialAgentConfig)
                        else None,
                        "f2_shuffle_seed": f2_shuffle_seed,
                    }
                )
                phase_path = (tdir / "phase.json") if tdir is not None else None
                sealed_sub_path = (
                    (tdir / "sealed_submission.json") if tdir is not None else None
                )
                grade_path = (tdir / "grade.json") if tdir is not None else None

                if phase_path is not None and phase_path.is_file():
                    p_doc = json.loads(phase_path.read_text(encoding="utf-8"))
                    if p_doc.get("context_fingerprint") != context_fp:
                        raise BundleIntegrityError(
                            f"Stale or mismatched TrialKey recovery state in {tdir}: trial inputs or configuration changed",
                            code="mismatched_recovery_context",
                        )

                ran_live_harbor_trial = False
                live_grade: GradeResult | None = None
                trusted_for_handoff = False
                active_ledger_attempt_id = base_attempt_id
                safe_att_dir = encode_collision_free_id(
                    base_attempt_id, label="attempt_id"
                )
                attempt_task_dir = trials_work_root / "tasks" / safe_att_dir / alias
                attempt_trials_dir = trials_work_root / "trials"
                attempt_trials_dir.mkdir(parents=True, exist_ok=True)
                trial_name = f"{alias}__{safe_att_dir}"
                source_trial_dir = attempt_trials_dir / trial_name

                # The native Trial commits before the graph writes its sidecar.
                # A registered answer must never trigger a second agent invocation.
                existing = store.get_persisted_record(base_attempt_id)
                if existing is None and (
                    (phase_path is not None and phase_path.exists())
                    or source_trial_dir.exists()
                ):
                    raise BundleIntegrityError(
                        "Trial state exists without a trusted registration",
                        code="incomplete_registered_attempt",
                    )
                if (
                    sealed_sub_path is not None
                    and not sealed_sub_path.exists()
                    and existing is not None
                ):
                    if (
                        phase_path is None
                        or not phase_path.is_file()
                        or existing.trial_key != tkey.as_str()
                        or existing.trial_name != trial_name
                        or existing.is_regrade
                        or existing.bundle_root_sha256 != bundle_root_sha
                        or not (source_trial_dir / "result.json").is_file()
                    ):
                        raise BundleIntegrityError(
                            "Registered trial has no recoverable seal. Preserve this attempt and use a new attempt number to answer again.",
                            code="incomplete_registered_attempt",
                        )
                    recovery, _, _, recovered_start, _, _ = (
                        run_swe_ark_regrade_preflight(
                            bundle=self._bundle,
                            store=store,
                            source_attempt_id=base_attempt_id,
                            source_trial_dir=source_trial_dir,
                            target_task_dir=attempt_task_dir,
                            target_backend=backend,
                            expected_task_name=f"swe-ark/{alias.lower()}",
                        )
                    )
                    verified = recovery.verified_submission
                    atomic_write_json(
                        sealed_sub_path,
                        _encode_submission_record(
                            _submission_from_verified(verified),
                            context_fingerprint=context_fp,
                            trusted_for_handoff=_is_submission_authorized_for_handoff(
                                v_sub=verified, start_ref=recovered_start
                            ),
                            source_attempt_id=base_attempt_id,
                            source_trial_name=trial_name,
                            task_rel_dir=attempt_task_dir.relative_to(
                                trials_work_root
                            ).as_posix(),
                        ),
                    )

                if sealed_sub_path is not None and sealed_sub_path.is_file():
                    sub_env = json.loads(sealed_sub_path.read_text(encoding="utf-8"))
                    sealed_submission = _decode_submission_record(
                        sub_env,
                        expected_context_fingerprint=context_fp,
                    )
                    sealed_sub_sha = str(sub_env["payload_sha256"])
                    trusted_for_handoff = bool(sub_env.get("trusted_for_handoff", True))
                    rec_src_att_id = str(
                        sub_env.get("source_attempt_id") or base_attempt_id
                    )
                    rec_trial_name = str(sub_env.get("source_trial_name") or trial_name)
                    rec_task_rel = str(sub_env.get("task_rel_dir") or "")
                    if (
                        rec_src_att_id != base_attempt_id
                        or rec_trial_name != trial_name
                        or (
                            rec_task_rel
                            and rec_task_rel
                            != attempt_task_dir.relative_to(trials_work_root).as_posix()
                        )
                    ):
                        raise BundleIntegrityError(
                            "Submission sidecar points to another trial",
                            code="corrupt_recovery_submission",
                        )
                else:
                    if grade_path is not None and grade_path.is_file():
                        raise BundleIntegrityError(
                            f"Corrupt recovery ledger in {tdir}: grade exists without sealed_submission",
                            code="corrupt_recovery_submission",
                        )

                    instr_text = self._bundle.read_verified_bytes(
                        f"public/{alias}/instruction.md"
                    ).decode("utf-8")
                    sub_schema = self._bundle.read_verified_json(
                        f"public/{alias}/submission_schema.json"
                    )
                    materials = self._bundle.load_screened_materials(binding)
                    pub_input_rels = sorted(
                        k.removeprefix(f"public/{alias}/inputs/")
                        for k in self._bundle._checksums
                        if k.startswith(f"public/{alias}/inputs/")
                    )
                    instr_text = public_statement(
                        instr_text,
                        self._bundle.read_verified_json(
                            f"public/{alias}/workspace_manifest.json"
                        ),
                        tuple(pub_input_rels),
                    )
                    expected_git_rec = (
                        b_ov.get("private_git_view_receipt")
                        if (start_git_admin and not is_e2_handoff_step)
                        else None
                    )

                    export_harbor_task_for_attempt(
                        task_dir=attempt_task_dir,
                        trial_alias=alias,
                        prepared=prelim_prepared,
                        start_ref=prelim_start_ref,
                        expected_git_mode=expected_mode,
                        agent_timeout_sec=graph_timeout,
                        authorize_fixture=False,
                        require_production_images=self._docker,
                    )
                    eff_info = compute_effective_task_dir_digest(attempt_task_dir)
                    validate_task_dir_verifier_policy(
                        eff_info,
                        expected_verifier_image_ref=prelim_prepared.verifier_image_ref,
                    )
                    start_ref = prelim_start_ref.model_copy(
                        update={
                            "effective_task_digest": str(
                                eff_info["effective_task_digest"]
                            ),
                            "effective_verifier_digest": str(
                                eff_info["effective_verifier_digest"]
                            ),
                            "agent_timeout_sec": float(eff_info["agent_timeout_sec"]),
                            "agent_user": str(eff_info["agent_user"]),
                        }
                    )
                    live_prepared = backend.prepare(prelim_task_ref, start_ref)
                    live_eff_gfp = _compose_effective_grader_fingerprint(
                        live_prepared.grader_fingerprint,
                        start_ref.effective_verifier_digest,
                        executor_fp,
                    )

                    trial_uuid = uuid4()
                    runtime = store.register_attempt(
                        attempt_id=active_ledger_attempt_id,
                        trial_key=tkey.as_str(),
                        trial_uuid=trial_uuid,
                        trial_name=trial_name,
                        task_name=f"swe-ark/{alias.lower()}",
                        task_ref=prelim_task_ref,
                        start_ref=start_ref,
                        effective_grader_fingerprint=live_eff_gfp,
                    )

                    if tdir is not None and phase_path is not None:
                        atomic_write_json(
                            phase_path,
                            {
                                "phase": "started",
                                "trial_key": tkey.as_str(),
                                "attempt_id": active_ledger_attempt_id,
                                "context_fingerprint": context_fp,
                            },
                        )

                    port_handle = f"port_{uuid4().hex}"
                    if isinstance(agent, TrialAgentConfig):
                        graph_agent = agent
                    else:
                        graph_agent = TrialAgentConfig(
                            import_path="harbor.swe_ark.local_env:AgentPortHarborAgent",
                            kwargs={"port_handle_id": port_handle},
                        )
                        register_agent_port_handle(
                            port_handle,
                            agent=agent,
                            trial_input_template=AgentTrialInput(
                                workspace_dir="/workspace",
                                instruction_markdown=instr_text,
                                materials_texts=materials,
                                submission_schema=sub_schema,
                                public_input_files=tuple(pub_input_rels),
                            ),
                            sealing_mode=self._workspace_sealing,
                        )
                    task_checksum: str | None = None
                    with scoped_local_fixture_authorization(attempt_task_dir):
                        try:
                            t_cfg = TrialConfig(
                                task=TrialTaskConfig(path=attempt_task_dir),
                                trial_name=trial_name,
                                trials_dir=attempt_trials_dir,
                                agent=graph_agent,
                                environment=self._env_config,
                                verifier=TrialVerifierConfig(
                                    import_path="harbor.swe_harbor.verifier:SWEHarborVerifier",
                                    kwargs={
                                        "store_id": store.store_id,
                                        "attempt_id": active_ledger_attempt_id,
                                        "run_generation": runtime.record.run_generation,
                                        "trial_uuid": str(trial_uuid),
                                    },
                                ),
                            )
                            trial = await Trial.create(t_cfg, trial_id=trial_uuid)
                            wire_trial_trust_hooks(trial, store=store, runtime=runtime)
                            _wire_host_git_receipt_audit_hook(trial, expected_git_rec)
                            trial_result = await trial.run()
                            task_checksum = trial_result.task_checksum
                            trial_results_by_attempt[active_ledger_attempt_id] = (
                                trial_result
                            )
                        finally:
                            unregister_agent_port_handle(port_handle)
                            store.finalize_attempt_lease(
                                active_ledger_attempt_id,
                                task_checksum=task_checksum or None,
                            )

                    if (
                        trial_result.exception_info is not None
                        and trial_result.exception_info.exception_type
                        == "BundleIntegrityError"
                    ):
                        msg = (
                            trial_result.exception_info.exception_message
                            or "BundleIntegrityError"
                        )
                        code = (
                            "contradictory_workspace_submission"
                            if "Contradiction" in msg
                            else "bundle_integrity_error"
                        )
                        raise BundleIntegrityError(msg, code=code)

                    ran_live_harbor_trial = True
                    # B11: Only mark `trusted_for_handoff = True` when freeze == "ok", Hop-1 verified, AND write permissions pass!
                    if (
                        runtime.freeze_status == "ok"
                        and runtime.hop1_verified_submission is not None
                    ):
                        v_sub = runtime.hop1_verified_submission
                        trusted_for_handoff = _is_submission_authorized_for_handoff(
                            v_sub=v_sub,
                            start_ref=start_ref,
                        )
                        sealed_submission = _submission_from_verified(v_sub)
                    else:
                        trusted_for_handoff = False
                        sealed_submission = AgentSubmission(
                            submitted_files=None,
                            submitted_modes={},
                        )

                    task_rel_str = attempt_task_dir.relative_to(
                        trials_work_root
                    ).as_posix()
                    sub_env_new = _encode_submission_record(
                        sealed_submission,
                        context_fingerprint=context_fp,
                        trusted_for_handoff=trusted_for_handoff,
                        source_attempt_id=active_ledger_attempt_id,
                        source_trial_name=trial_name,
                        task_rel_dir=task_rel_str,
                    )
                    sealed_sub_sha = str(sub_env_new["payload_sha256"])
                    if (
                        tdir is not None
                        and sealed_sub_path is not None
                        and phase_path is not None
                    ):
                        atomic_write_json(sealed_sub_path, sub_env_new)
                        atomic_write_json(
                            phase_path,
                            {
                                "phase": "submit_sealed",
                                "trial_key": tkey.as_str(),
                                "attempt_id": active_ledger_attempt_id,
                                "context_fingerprint": context_fp,
                            },
                        )

                    verdict_p = (
                        store.attempt_dir(active_ledger_attempt_id) / "verdict.json"
                    )
                    if verdict_p.is_file():
                        verdict = SWEVerdict.model_validate_json(verdict_p.read_bytes())
                        live_grade = verdict_to_grade_result(
                            verdict=verdict,
                            trial_key=tkey,
                            binding=binding,
                            scenario=scenario,
                        )
                    else:
                        live_grade = GradeResult(
                            trial_key=tkey.as_str(),
                            graph_id=gid,
                            scenario=scenario,
                            binding_id=bid,
                            node_key=node_key,
                            mode=mode,
                            resolved=None,
                            reason="verifier_unstarted",
                        )

                # Phase: independently_verified (`B10`, `R7`, `R14`: validate answering conditions & source trial BEFORE cache lookup!)
                if not ran_live_harbor_trial:
                    if not source_trial_dir.is_dir() or not attempt_task_dir.is_dir():
                        raise BundleIntegrityError(
                            f"Missing immutable source trial or task dir in {source_trial_dir} for recovery/regrade!",
                            code="missing_source_trial_for_regrade",
                        )
                    (
                        verified_report,
                        source_record,
                        _,
                        now_start_ref,
                        now_prepared,
                        _,
                    ) = run_swe_ark_regrade_preflight(
                        bundle=self._bundle,
                        store=store,
                        source_attempt_id=active_ledger_attempt_id,
                        source_trial_dir=source_trial_dir,
                        target_task_dir=attempt_task_dir,
                        target_backend=backend,
                    )
                    verified = verified_report.verified_submission
                    if (
                        source_record.trial_key != tkey.as_str()
                        or _submission_from_verified(verified) != sealed_submission
                        or trusted_for_handoff
                        != _is_submission_authorized_for_handoff(
                            v_sub=verified, start_ref=now_start_ref
                        )
                    ):
                        raise BundleIntegrityError(
                            "Submission disagrees with the native trial seal",
                            code="corrupt_recovery_submission",
                        )
                    eff_gfp_str = _compose_effective_grader_fingerprint(
                        now_prepared.grader_fingerprint,
                        now_start_ref.effective_verifier_digest,
                        executor_fp,
                    )
                elif attempt_task_dir.is_dir():
                    eff_now = compute_effective_task_dir_digest(attempt_task_dir)
                    now_start_ref = prelim_start_ref.model_copy(
                        update={
                            "effective_task_digest": str(
                                eff_now["effective_task_digest"]
                            ),
                            "effective_verifier_digest": str(
                                eff_now["effective_verifier_digest"]
                            ),
                            "agent_timeout_sec": float(eff_now["agent_timeout_sec"]),
                            "agent_user": str(eff_now["agent_user"]),
                        }
                    )
                    now_prepared = backend.prepare(prelim_task_ref, now_start_ref)
                    eff_gfp_str = _compose_effective_grader_fingerprint(
                        now_prepared.grader_fingerprint,
                        now_start_ref.effective_verifier_digest,
                        executor_fp,
                    )
                else:
                    now_prepared = prelim_prepared
                    eff_gfp_str = _compose_effective_grader_fingerprint(
                        prelim_prepared.grader_fingerprint,
                        "",
                        executor_fp,
                    )
                effective_grader_fp = eff_gfp_str or None

                # If the graph lost its grade cache during a crash, the native,
                # versioned verdict can still be used after the same preflight.
                if (
                    not ran_live_harbor_trial
                    and effective_grader_fp is not None
                    and grade_path is not None
                    and not grade_path.exists()
                    and existing is not None
                    and existing.effective_grader_fingerprint == effective_grader_fp
                ):
                    native_verdict, _ = store.load_versioned_verdict(
                        base_attempt_id, reg=existing
                    )
                    if (
                        native_verdict is not None
                        and native_verdict.effective_grader_fingerprint
                        == effective_grader_fp
                    ):
                        live_grade = verdict_to_grade_result(
                            verdict=native_verdict,
                            trial_key=tkey,
                            binding=binding,
                            scenario=scenario,
                        )
                        trial_results_by_attempt[base_attempt_id] = (
                            TrialResult.model_validate_json(
                                (source_trial_dir / "result.json").read_bytes()
                            )
                        )

                persisted_grade: GradeResult | None = None
                if (
                    grade_path is not None
                    and grade_path.is_file()
                    and not ran_live_harbor_trial
                ):
                    g_env = json.loads(grade_path.read_text(encoding="utf-8"))
                    if g_env.get("context_fingerprint") != context_fp:
                        raise BundleIntegrityError(
                            "Persisted grade context_fingerprint mismatch",
                            code="mismatched_recovery_context",
                        )
                    if g_env.get("submission_sha256") != sealed_sub_sha:
                        raise BundleIntegrityError(
                            "Persisted grade submission_sha256 mismatch",
                            code="corrupt_recovery_grade",
                        )
                    g_payload = g_env.get("payload")
                    if canonical_sha256(g_payload) != g_env.get("payload_sha256"):
                        raise BundleIntegrityError(
                            "Persisted grade SHA-256 mismatch",
                            code="corrupt_recovery_grade",
                        )
                    if (
                        effective_grader_fp is not None
                        and g_env.get("effective_grader_fingerprint")
                        == effective_grader_fp
                    ):
                        persisted_att_id = str(
                            g_env.get("graded_attempt_id") or active_ledger_attempt_id
                        )
                        persisted_trial_dir_s = g_env.get("graded_trial_dir")
                        persisted_res_p = (
                            Path(str(persisted_trial_dir_s)) / "result.json"
                            if persisted_trial_dir_s
                            else (source_trial_dir / "result.json")
                        )
                        # R7: Treat `grade.json` strictly as an untrusted cache — verify `(trial_key, source generation,
                        # effective_grader_fingerprint)` in trusted control-plane registration & versioned verdict, and
                        # rebuild `GradeResult` directly from `cand_verdict`!
                        cand_rec = store.get_persisted_record(persisted_att_id)
                        if (
                            cand_rec is not None
                            and cand_rec.trial_key == tkey.as_str()
                            and cand_rec.answer_fingerprint
                            == now_prepared.answer_fingerprint
                            and cand_rec.effective_grader_fingerprint
                            == effective_grader_fp
                            and (
                                cand_rec.attempt_id == active_ledger_attempt_id
                                or (
                                    cand_rec.is_regrade
                                    and cand_rec.source_attempt_id
                                    == active_ledger_attempt_id
                                )
                            )
                            and persisted_res_p.is_file()
                        ):
                            cand_verdict, _ = store.load_versioned_verdict(
                                persisted_att_id, reg=cand_rec
                            )
                            rec_trial_res = TrialResult.model_validate_json(
                                persisted_res_p.read_bytes()
                            )
                            if (
                                cand_verdict is not None
                                and cand_verdict.effective_grader_fingerprint
                                == effective_grader_fp
                                and (
                                    not cand_rec.trial_uuid
                                    or str(rec_trial_res.id) == cand_rec.trial_uuid
                                )
                            ):
                                rebuilt_grade = verdict_to_grade_result(
                                    verdict=cand_verdict,
                                    trial_key=tkey,
                                    binding=binding,
                                    scenario=scenario,
                                )
                                cached_grade = GradeResult.model_validate(g_payload)
                                if rebuilt_grade.model_dump(
                                    mode="json"
                                ) == cached_grade.model_dump(mode="json"):
                                    persisted_grade = rebuilt_grade
                                    expected_attempt_ids.append(persisted_att_id)
                                    trial_results_by_attempt[persisted_att_id] = (
                                        rec_trial_res
                                    )
                                    expected_eff_fp_by_attempt[persisted_att_id] = (
                                        effective_grader_fp
                                    )

                if persisted_grade is not None:
                    grade = persisted_grade
                else:
                    graded_trial_dir = source_trial_dir
                    if live_grade is not None:
                        grade = live_grade
                        expected_attempt_ids.append(active_ledger_attempt_id)
                        expected_eff_fp_by_attempt[active_ledger_attempt_id] = (
                            effective_grader_fp
                        )
                    else:
                        if (
                            not source_trial_dir.is_dir()
                            or not attempt_task_dir.is_dir()
                        ):
                            raise BundleIntegrityError(
                                f"Missing immutable source trial artifacts in {source_trial_dir} for regrade replay!",
                                code="missing_source_trial_for_regrade",
                            )
                        next_gen = 2
                        while (
                            store.get_persisted_record(
                                f"{active_ledger_attempt_id}__regrade_g{next_gen}"
                            )
                            is not None
                        ):
                            next_gen += 1
                        regrade_out = await self.regrade_binding_trial_async(
                            source_attempt_id=active_ledger_attempt_id,
                            source_trial_dir=source_trial_dir,
                            task_dir=attempt_task_dir,
                            store=store,
                            work_root=trials_work_root,
                            target_backend=backend,
                            run_generation=next_gen,
                            executor_fingerprint_override=executor_fp,
                            use_executor_fp_override=True,
                        )
                        grade = regrade_out.grade
                        graded_trial_dir = regrade_out.trial_dir
                        active_ledger_attempt_id = regrade_out.attempt_id
                        expected_attempt_ids.append(regrade_out.attempt_id)
                        trial_results_by_attempt[regrade_out.attempt_id] = (
                            regrade_out.trial_result
                        )
                        expected_eff_fp_by_attempt[regrade_out.attempt_id] = (
                            effective_grader_fp
                        )

                    if (
                        tdir is not None
                        and grade_path is not None
                        and phase_path is not None
                    ):
                        g_dump = grade.model_dump(mode="json")
                        g_sha = canonical_sha256(g_dump)
                        g_envelope = {
                            "context_fingerprint": context_fp,
                            "effective_grader_fingerprint": effective_grader_fp,
                            "graded_attempt_id": active_ledger_attempt_id,
                            "graded_trial_dir": str(graded_trial_dir),
                            "submission_sha256": sealed_sub_sha,
                            "payload_sha256": g_sha,
                            "payload": g_dump,
                        }
                        atomic_write_json(grade_path, g_envelope)
                        hist_dir = tdir / "grades_history"
                        hist_dir.mkdir(parents=True, exist_ok=True)
                        hist_tag = (
                            effective_grader_fp[:16]
                            if effective_grader_fp is not None
                            else f"nofp_{active_ledger_attempt_id[-12:]}"
                        )
                        atomic_write_json(
                            hist_dir / f"grade_{hist_tag}.json",
                            g_envelope,
                        )
                        atomic_write_json(
                            phase_path,
                            {
                                "phase": "independently_verified",
                                "trial_key": tkey.as_str(),
                                "attempt_id": active_ledger_attempt_id,
                                "context_fingerprint": context_fp,
                            },
                        )
                grades.append(grade)

                if trusted_for_handoff:
                    completed_by_graph[gid].add(bid)
                if scenario == "E2" and mode == "continuous":
                    if trusted_for_handoff:
                        files = sealed_submission.submitted_files
                        if files is None:
                            files = start_ws
                        modes = {
                            k: sealed_submission.submitted_modes.get(
                                k, start_modes.get(k, "100644")
                            )
                            for k in files
                        }
                        prev_sealed_tree_by_graph[gid] = (bid, dict(files), modes)
                    else:
                        handoff_blocked_graphs.add(gid)

                if phase_path is not None:
                    atomic_write_json(
                        phase_path,
                        {
                            "phase": "advanced",
                            "trial_key": tkey.as_str(),
                            "attempt_id": active_ledger_attempt_id,
                            "context_fingerprint": context_fp,
                        },
                    )

            accounting = reconcile_attempt_ledger(
                store=store,
                expected_attempt_ids=tuple(expected_attempt_ids),
                trial_results_by_attempt=trial_results_by_attempt,
                expected_effective_grader_fp_by_attempt=expected_eff_fp_by_attempt,
            )
            # R7: Consume per-position ledger reconciliation BEFORE summarizing so any contradiction,
            # non-exempt execution exception, or missing/corrupt raw report downgrades `resolved` to `None`!
            for pos_idx, aid in enumerate(expected_attempt_ids):
                if pos_idx >= len(grades):
                    break
                st = accounting.per_attempt_status.get(aid, "")
                cur_g = grades[pos_idx]
                if st == "resolved":
                    if cur_g.resolved != 1:
                        grades[pos_idx] = cur_g.model_copy(
                            update={
                                "resolved": None,
                                "reason": "grade_accounting_contradiction",
                            }
                        )
                elif st.startswith("unresolved:"):
                    if cur_g.resolved != 0:
                        grades[pos_idx] = cur_g.model_copy(
                            update={
                                "resolved": None,
                                "reason": "grade_accounting_contradiction",
                            }
                        )
                else:
                    if cur_g.resolved is not None:
                        grades[pos_idx] = cur_g.model_copy(
                            update={
                                "resolved": None,
                                "reason": st or "accounting_indeterminate",
                            }
                        )
        finally:
            cleanup.close()
            # R6: Restore directory bits ONLY — NEVER chmod regular files so external hardlinks keep exact permissions!
            for folder, _, _ in os.walk(temp_ctx.name, topdown=False):
                dp = Path(folder)
                if not dp.is_symlink():
                    try:
                        os.chmod(dp, 0o700)
                    except OSError:
                        pass
            temp_ctx.cleanup()

        expected_counts = {
            gid: len(self._bundle.bindings_by_graph[gid]) for gid in selected_gids
        }
        summary = summarize_benchmark_run(
            release_id=release_id,
            run_id=run_id,
            mode=mode,
            grades=grades,
            graph_expected_counts=expected_counts,
            paired_f2_targets=paired_f2_targets,
        )
        return OrchestrationRunResult(
            summary=summary,
            grades=tuple(grades),
            accounting=accounting,
        )


HarborOrchestrator = SWEArkGraphOrchestrator


def _seal_workspace_submission(
    *,
    ws_root: Path,
    initial_ws: dict[str, bytes],
    initial_modes: dict[str, str],
    raw_submission: AgentSubmission,
    orchestrator_sealing: Literal["physical", "strict_auto"],
) -> AgentSubmission:
    """Capture stopped physical worktree `(files, modes, has_unmerged_index)` and reject contradictions."""
    snap = capture_host_directory_snapshot(
        ws_root, excluded_dirs=(), start_tree=initial_ws
    )
    disk_files, disk_modes, disk_unmerged = (
        snap.files,
        snap.modes,
        snap.has_unmerged_git_index,
    )
    disk_mutated = (disk_files != initial_ws) or (disk_modes != initial_modes)

    use_physical = (
        orchestrator_sealing == "physical"
        or raw_submission.submission_mode == "physical"
        or raw_submission.submitted_files is None
    )
    if use_physical:
        if raw_submission.submitted_files is not None:
            reported = {
                validate_safe_bundle_relpath(k, forbid_git=True): v
                for k, v in raw_submission.submitted_files.items()
            }
            if reported != disk_files:
                raise BundleIntegrityError(
                    "Contradiction between stopped physical worktree and self-reported submitted_files in physical mode",
                    code="contradictory_workspace_submission",
                )
        return raw_submission.model_copy(
            update={
                "submitted_files": disk_files,
                "submitted_modes": disk_modes,
                "submission_mode": "physical",
                "has_unresolved_merge_conflicts": raw_submission.has_unresolved_merge_conflicts
                or disk_unmerged,
            }
        )

    if raw_submission.submitted_files is None:
        raise BundleIntegrityError(
            "Missing submitted_files", code="missing_submitted_files"
        )
    sub_files = {
        validate_safe_bundle_relpath(k, forbid_git=True): v
        for k, v in raw_submission.submitted_files.items()
    }
    sub_modes = {
        k: raw_submission.submitted_modes.get(k) or initial_modes.get(k, "100644")
        for k in sub_files
    }
    if disk_mutated and sub_files != disk_files:
        raise BundleIntegrityError(
            "Contradiction between physical worktree modifications and self-reported submitted_files",
            code="contradictory_workspace_submission",
        )
    return raw_submission.model_copy(
        update={
            "submitted_files": sub_files,
            "submitted_modes": sub_modes,
            "has_unresolved_merge_conflicts": raw_submission.has_unresolved_merge_conflicts
            or disk_unmerged,
        }
    )


__all__ = [
    "HarborOrchestrator",
    "OrchestrationRunResult",
    "SWEArkGraphOrchestrator",
    "SingleHarborTrialOutcome",
    "_materialize_workspace_and_git_view",
    "_seal_workspace_submission",
    "classify_calibration_pair",
    "make_test_executor_group_runner",
    "materialize_workspace_and_git_view",
]
