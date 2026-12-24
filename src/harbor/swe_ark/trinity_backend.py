"""`TrinitySWEArkBackend(SWEProtocolBackend)`: `trinity/v1` protocol backend for SWE-Ark 20 scenarios.

Implements `prepare / plan / decide` (`evalcraft-design.md` §6.1–§6.4 & Codex review §§3–5, B1–B4, B8, B9, B11, B13, B14, M2, M3):
- Strict preflight of capabilities, `task_kind` enum, starting workspace `W` digest, dual-write roots, and companion modes.
- Role decomposition: `product_eval` combines ONLY model non-test changes with `W` baseline tests and frozen `overlay_plan.v1`
  (model test edits in `joint` tasks never enter `product_eval`).
- `test_on_gold` and `joint_run` enforce baseline `P2P` preservation alongside mutant `target_checks` and fixed witness modes.
- Independent criterion & group re-derivation in `decide()`, structured `loaded_sources` provenance enforcement,
  mandatory 7-field `g2_skipped_evidence` reconciliation, and order-independent `M3` failure precedence (`unresolved` over `indeterminate`).
"""

from __future__ import annotations

import ast
import copy
import re
import secrets
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any, override

from harbor.models.task.config import ArtifactConfig
from harbor.swe_ark.bundle import (
    VALID_TASK_KINDS,
    LoadedReleaseBundle,
    decode_tree_asset,
    derive_graph_identity,
    resolve_or_validate_j3_check_ownership,
    sha256_bytes,
    validate_g2_private_skipped_evidence,
    validate_in_memory_symlink_graph,
    validate_safe_bundle_relpath,
)
from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.grader.similarity import (
    build_filtered_tree_diff,
    check_strict_directional_coverage_below,
    is_test_file,
)
from harbor.swe_ark.statement import public_statement
from harbor.swe_harbor.contracts import (
    AnswerFingerprintInputs,
    AttemptContext,
    ExecutionGroupSpec,
    ExecutionPlan,
    GraderFingerprintInputs,
    GroupObservation,
    PreparedTrialMaterial,
    StartRef,
    SubmissionRef,
    SWEProtocolBackend,
    SWEVerdict,
    TaskRef,
    VerdictOutcome,
    canonical_sha256,
    compute_answer_fingerprint,
    compute_grader_fingerprint,
    compute_structured_raw_report_sha256,
    tree_and_mode_digest,
    validate_tree_structure_and_symlinks,
)
from harbor.swe_harbor.errors import FreezeIntegrityError, TrustedConfigError
from harbor.swe_harbor.manifest import (
    artifact_destination_for_alias,
    export_source_for_alias,
)
from harbor.swe_harbor.native import NATIVE_COMMANDS, supports_native_step
from harbor.swe_harbor.overlay import (
    OverlayPlanCorruptError,
    apply_unified_patch_to_tree_with_modes,
    assemble_verifier_overlay,
    decode_python_source_strict,
    strip_comments_for_protected_region_check,
    validate_overlay_plan_static_permissions,
)
from harbor.swe_harbor.registry import encode_collision_free_id
from harbor.swe_harbor.verifier import (
    compute_python_test_module_digests,
    is_valid_pytest_failure_detail,
    resolve_canonical_pytest_failure_detail,
    resolve_test_parser,
    runtime_file_path,
    strip_pytest_launcher_prefix,
    validate_and_canonicalize_pytest_failure_details,
    verify_observations_completeness,
)

_HEX64_DECIDE_RE = re.compile(r"^[0-9a-f]{64}$")
_PYTEST_VALUE_FLAGS_DECIDE = frozenset(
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
        "--maxfail",
        "--tb",
        "--capture",
        "--import-mode",
        "--junitxml",
        "--junit-xml",
    }
)

_GIT_CONFLICT_MARKER_RE = re.compile(r"^(?:<{7}\s|={7}$|>{7}\s)", re.MULTILINE)
_TECHNICAL_EXEC_STATUSES = frozenset(
    {
        "prep_failed",
        "cleanup_failed",
        "infra_error",
        "timeout",
        "aborted",
        "contradictory_report",
        "command_failed_without_failing_test",
        "unparsed_or_empty_report",
    }
)
_GENERIC_TEST_DEF_RE = re.compile(
    r"(?m)^\s*(?:fn\s+(test_[A-Za-z0-9_]+)|func\s+(Test[A-Za-z0-9_]+)|TEST(?:_F|_P)?\s*\(\s*[A-Za-z0-9_]+\s*,\s*([A-Za-z0-9_]+)\s*\)|(?:it|test)\s*\(\s*['\"]([^'\"]+)['\"])"
)
_GENERIC_ASSERT_RE = re.compile(
    r"\b(?:assert(?:_eq|_ne|Equals|True|False|That)?!?|expect|REQUIRE|CHECK|t\.(?:Error|Errorf|Fatal|Fatalf)|fail!)\b"
)


def _strip_python_fn_docstring(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    cleaned = copy.deepcopy(fn_node)
    if cleaned.body:
        first_stmt = cleaned.body[0]
        if (
            isinstance(first_stmt, ast.Expr)
            and isinstance(first_stmt.value, ast.Constant)
            and isinstance(first_stmt.value.value, str)
        ):
            cleaned.body = cleaned.body[1:] or [ast.Pass()]
    return cleaned


def _collect_python_direct_assert_and_calls(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[bool, set[str]]:
    has_direct = False
    called: set[str] = set()
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assert):
            has_direct = True
        elif isinstance(sub, ast.Call):
            func = sub.func
            name = getattr(func, "attr", "") or getattr(func, "id", "")
            if name in {"raises", "fail", "warns"} or name.startswith("assert"):
                has_direct = True
            elif name:
                called.add(name)
    return has_direct, called


def _python_fn_ast_digest_and_assertion(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    local_assert_helpers: set[str],
) -> tuple[str, bool]:
    cleaned = _strip_python_fn_docstring(fn_node)
    direct, calls = _collect_python_direct_assert_and_calls(cleaned)
    has_assert = bool(direct or (calls & local_assert_helpers))
    dumped = ast.dump(cleaned, include_attributes=False)
    return sha256_bytes(dumped.encode("utf-8")), has_assert


def _extract_test_instances_from_tree(
    files: dict[str, bytes],
    *,
    overlay_plan: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Extract per-instance AST/token digests and behavioral assertion proofs from test files & frozen mixed-file test regions (`B3`)."""
    instances: dict[str, dict[str, Any]] = {}
    short_counts: dict[str, int] = {}
    short_map: dict[str, dict[str, Any]] = {}
    has_syntax_err = False

    mixed_py_text_regions: dict[str, list[str]] = {}
    mixed_nonpy_regions: dict[str, list[bytes]] = {}
    if isinstance(overlay_plan, dict) and isinstance(overlay_plan.get("ops"), list):
        for raw_op in overlay_plan["ops"]:
            if not isinstance(raw_op, dict) or raw_op.get("op") != "anchored_splice":
                continue
            m_path = str(raw_op.get("path") or "")
            anc = raw_op.get("anchor")
            if m_path in files and not is_test_file(m_path) and isinstance(anc, dict):
                if m_path.endswith(".py"):
                    ok_m_dec, m_full_txt = decode_python_source_strict(files[m_path])
                    if not ok_m_dec:
                        has_syntax_err = True
                        continue
                    b_ctx_s = str(anc.get("before_context") or "")
                    a_ctx_s = str(anc.get("after_context") or "")
                    if (
                        b_ctx_s
                        and a_ctx_s
                        and m_full_txt.count(b_ctx_s) == 1
                        and m_full_txt.count(a_ctx_s) == 1
                    ):
                        s_i = m_full_txt.index(b_ctx_s) + len(b_ctx_s)
                        e_i = m_full_txt.index(a_ctx_s, s_i)
                        if s_i <= e_i:
                            mixed_py_text_regions.setdefault(m_path, []).append(
                                m_full_txt[s_i:e_i]
                            )
                else:
                    b_ctx = str(anc.get("before_context") or "").encode("utf-8")
                    a_ctx = str(anc.get("after_context") or "").encode("utf-8")
                    f_raw = files[m_path]
                    if (
                        b_ctx
                        and a_ctx
                        and f_raw.count(b_ctx) == 1
                        and f_raw.count(a_ctx) == 1
                    ):
                        s_i = f_raw.index(b_ctx) + len(b_ctx)
                        e_i = f_raw.index(a_ctx, s_i)
                        if s_i <= e_i:
                            mixed_nonpy_regions.setdefault(m_path, []).append(
                                f_raw[s_i:e_i]
                            )

    # R2 & R3b: Compute scoped reachable test-helper AST closure digests across Python test modules
    # identically to `_PYTEST_PROBE_PLUGIN_PY` (`compute_python_test_module_digests`, strict PEP-263/BOM decode)!
    py_sources: dict[str, str] = {
        m_rel: "\n".join(t_chunks)
        for m_rel, t_chunks in sorted(mixed_py_text_regions.items())
    }
    excl_py_helper_rels: set[str] = set()
    non_py_sources: list[tuple[str, str]] = [
        (m_rel, b"\n".join(b_chunks).decode("utf-8", errors="replace"))
        for m_rel, b_chunks in sorted(mixed_nonpy_regions.items())
    ]
    for rel, raw in sorted(files.items()):
        if not is_test_file(rel):
            continue
        if rel.endswith(".py"):
            ok_py_dec, text = decode_python_source_strict(raw)
            if not ok_py_dec:
                has_syntax_err = True
                continue
            py_sources[rel] = text
            excl_py_helper_rels.add(rel)
        else:
            non_py_sources.append((rel, raw.decode("utf-8", errors="replace")))

    py_instances, py_mod_syntax_err = compute_python_test_module_digests(
        py_sources, helper_module_rels=excl_py_helper_rels
    )
    has_syntax_err = has_syntax_err or py_mod_syntax_err
    for k_id, info in sorted(py_instances.items()):
        instances[k_id] = info
        if "::" in k_id and k_id.split("::", 1)[0].endswith(".py"):
            s_nm = str(info["name"])
            short_counts[s_nm] = short_counts.get(s_nm, 0) + 1
            short_map[s_nm] = info

    for rel, text in non_py_sources:
        uncommented = strip_comments_for_protected_region_check(text)
        matches = list(_GENERIC_TEST_DEF_RE.finditer(uncommented))
        for idx, m in enumerate(matches):
            t_name = next((g for g in m.groups() if g), f"test_{idx}")
            seg_end = (
                matches[idx + 1].start() if idx + 1 < len(matches) else len(uncommented)
            )
            body_seg = uncommented[m.start() : seg_end]
            norm_body = re.sub(r"\s+", " ", body_seg).strip()
            has_a = bool(_GENERIC_ASSERT_RE.search(body_seg))
            info = {
                "path": rel,
                "name": t_name,
                "ast_sha256": sha256_bytes(norm_body.encode("utf-8")),
                "has_assertion": has_a,
            }
            instances[f"{rel}::{t_name}"] = info
            short_counts[t_name] = short_counts.get(t_name, 0) + 1
            short_map[t_name] = info

    for s_name, cnt in short_counts.items():
        if cnt == 1 and s_name not in instances:
            instances[s_name] = short_map[s_name]
    return instances, has_syntax_err


def _compute_registered_delta_tests(
    *,
    start_files: dict[str, bytes],
    submitted_files: dict[str, bytes],
    overlay_plan: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Return ONLY test instances that were newly added or substantively modified (ignoring comments/whitespace) (`B3`)."""
    base_inst, _ = _extract_test_instances_from_tree(
        start_files, overlay_plan=overlay_plan
    )
    sub_inst, sub_syntax_err = _extract_test_instances_from_tree(
        submitted_files, overlay_plan=overlay_plan
    )
    delta: dict[str, dict[str, Any]] = {}
    for tid, s_info in sub_inst.items():
        b_info = base_inst.get(tid)
        if b_info is None or b_info["ast_sha256"] != s_info["ast_sha256"]:
            delta[tid] = s_info
    return delta, sub_syntax_err


def _lookup_test_instance_meta(
    target_id: str, instances_map: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    if target_id in instances_map:
        return instances_map[target_id]
    base_target = target_id.split("[", 1)[0]
    if base_target in instances_map:
        return instances_map[base_target]
    if "::" not in base_target and base_target in instances_map:
        return instances_map[base_target]
    return None


def _lookup_collected_test_digest(
    target_id: str, cd_map: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """Resolve `target_id` in `collected_test_digests`, requiring exact match for parameterized IDs (`R12`)."""
    if target_id in cd_map:
        return cd_map[target_id]
    if "[" in target_id:
        return None
    matches = [
        v
        for k, v in cd_map.items()
        if (
            k.split("[", 1)[0] == target_id
            or k.split("[", 1)[0].rsplit("::", 1)[-1] == target_id
        )
    ]
    if not matches:
        return None
    first = matches[0]
    if any(
        m.get("ast_sha256") != first.get("ast_sha256")
        or bool(m.get("has_assertion")) != bool(first.get("has_assertion"))
        for m in matches[1:]
    ):
        return None
    return first


def _has_executable_test_tokens(test_files: dict[str, bytes]) -> bool:
    for content in test_files.values():
        text = content.decode("utf-8", errors="replace")
        uncommented = strip_comments_for_protected_region_check(text)
        for ln in uncommented.splitlines():
            s = ln.strip()
            if s and not s.startswith(("--", ";", "REM ")):
                return True
    return False


def _ensure_pinned_verifier_image(image_ref: str) -> str:
    if "@sha256:" in image_ref:
        return image_ref
    digest = canonical_sha256({"verifier_image_seed": image_ref})
    return f"{image_ref}@sha256:{digest}"


def normalize_declared_writable_root(
    raw_root: str, *, workdir: str = "/workspace"
) -> str:
    """Normalize a workspace manifest `writable_roots` entry (`"."` or `"/workspace"`) to an absolute container path."""
    base = workdir.rstrip("/") or "/workspace"
    cleaned = str(raw_root).strip()
    if cleaned in {"", ".", "./"}:
        return base
    stripped = cleaned.rstrip("/")
    if not stripped:
        return "/"
    if not stripped.startswith("/"):
        rel = stripped.removeprefix("./")
        return f"{base}/{rel}" if rel else base
    return stripped


def parse_writable_repo_roots(
    raw_roots: list[Any] | tuple[Any, ...] | None, *, workdir: str = "/workspace"
) -> dict[str, str]:
    """Map declared `writable_roots` from `workspace_manifest.json` onto `{repo_alias: container_root}`."""
    base = workdir.rstrip("/") or "/workspace"
    entries = raw_roots if (raw_roots is not None and len(raw_roots) > 0) else [base]
    writable_map: dict[str, str] = {}
    for wr in entries:
        norm = normalize_declared_writable_root(str(wr), workdir=base)
        if norm == base:
            writable_map["primary"] = base
        elif norm.startswith("/companions/"):
            alias = norm.removeprefix("/companions/")
            if alias:
                writable_map[alias] = norm
        else:
            alias = norm.lstrip("/").replace("/", "__") or "extra"
            writable_map[alias] = norm
    return writable_map or {"primary": base}


def _split_runtime_steps(
    runtime_plan: dict[str, Any],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    builds: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []
    for st in runtime_plan.get("steps") or []:
        if st.get("phase") == "build":
            builds.append(dict(st))
        else:
            tests.append(dict(st))
    return tuple(builds), tuple(tests)


def validate_runtime_plan(
    runtime_plan: dict[str, Any], *, require_source_probe: bool = False
) -> None:
    """Reject incompatible steps before any agent in the selected schedule runs."""
    steps = runtime_plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise TrustedConfigError("No runtime commands", code="invalid_runtime_step")
    for step in steps:
        if (
            not isinstance(step, dict)
            or step.get("phase", "test") not in ("test", "build")
            or not isinstance(argv := step.get("argv"), list)
            or not argv
            or not all(isinstance(a, str) and "\0" not in a for a in argv)
            or not argv[0].strip()
            or not isinstance(cwd := step.get("cwd", "/workspace"), str)
            or not (
                cwd == "/workspace" or cwd.startswith(("/workspace/", "/companions/"))
            )
            or any(p in ("", ".", "..") for p in cwd.split("/")[1:])
            or "\0" in cwd
            or type(timeout := step.get("timeout_sec", 1)) is not int
            or timeout < 1
            or not isinstance(env := step.get("env_allowlist", {}), dict)
            or not all(
                isinstance(k, str)
                and k
                and "=" not in k
                and "\0" not in k
                and isinstance(v, str)
                and "\0" not in v
                for k, v in env.items()
            )
        ):
            raise TrustedConfigError(
                "Invalid runtime command", code="invalid_runtime_step"
            )
    builds, tests = _split_runtime_steps(runtime_plan)
    if not tests:
        raise TrustedConfigError("No test commands", code="missing_test_step")
    for step in tests:
        parser = resolve_test_parser(step)
        if parser in NATIVE_COMMANDS and len(tests) != 1:
            raise TrustedConfigError(
                "Native suites require one complete test command",
                code="invalid_native_command",
            )
        if require_source_probe and not (
            strip_pytest_launcher_prefix(step["argv"])[0]
            or supports_native_step(step, parser)
        ):
            raise TrustedConfigError(
                "This test command has no supported Docker source probe",
                code="unsupported_source_probe",
            )
        runtime_file_path(step, "event_file")
        runtime_file_path(step, "required_local_binary")
    for build in builds:
        binary = runtime_file_path(build, "required_local_binary")
        if binary is not None and not any(
            runtime_file_path(t, "required_local_binary") == binary
            and t.get("side") == build.get("side")
            for t in tests
        ):
            raise TrustedConfigError(
                "A required build output has no matching test step",
                code="unverified_build_output",
            )


def _derive_required_checks_from_spec(
    *,
    task_spec: dict[str, Any],
    scenario: str,
    active_handoff_plan: dict[str, Any] | None,
) -> tuple[bool, str, list[str], list[str], list[str], list[str]]:
    """Independently validate & derive `(ok, err, all_req_list, f2p_req, p2p_req, n2p_req)` (`B1`)."""
    f2p_req = [str(x) for x in (task_spec.get("f2p") or [])]
    p2p_req = [str(x) for x in (task_spec.get("p2p") or [])]
    n2p_req = [str(x) for x in (task_spec.get("n2p") or [])]
    extra_req = [str(x) for x in (task_spec.get("required_checks") or [])]

    for grp_name, grp in (
        ("f2p", f2p_req),
        ("p2p", p2p_req),
        ("n2p", n2p_req),
        ("required_checks", extra_req),
    ):
        if len(grp) != len(set(grp)) or any(not c.strip() for c in grp):
            return False, f"invalid_check_id_list:{grp_name}", [], [], [], []

    if (
        set(f2p_req) & set(p2p_req)
        or set(f2p_req) & set(n2p_req)
        or set(p2p_req) & set(n2p_req)
    ):
        return False, "overlapping_check_sets_in_spec", [], [], [], []

    union_fpn = set(f2p_req) | set(p2p_req) | set(n2p_req)
    if "required_checks" in task_spec and not (union_fpn <= set(extra_req)):
        return False, "inconsistent_required_checks_spec", [], [], [], []

    explicit_keep = set(f2p_req) | set(n2p_req) | (set(extra_req) - set(p2p_req))
    all_req_list = list(dict.fromkeys([*f2p_req, *n2p_req, *p2p_req, *extra_req]))

    if scenario == "E2" and active_handoff_plan is not None:
        cum_extra = [
            str(x)
            for x in (active_handoff_plan.get("cumulative_required_checks") or [])
        ]
        repealed_set = {
            str(x) for x in (active_handoff_plan.get("repealed_checks") or [])
        }
        for chk in cum_extra:
            if chk not in repealed_set and chk not in all_req_list:
                all_req_list.append(chk)
        all_req_list = [
            chk
            for chk in all_req_list
            if chk not in repealed_set or chk in explicit_keep
        ]

    return True, "ok", all_req_list, f2p_req, p2p_req, n2p_req


def _testing_api_sources(
    base: dict[str, bytes],
    witness: dict[str, bytes],
    overlay: dict[str, Any],
) -> frozenset[str]:
    """Identify shipped TypeScript APIs using only verified release inputs."""
    index = "src/testing/index.ts"
    entry = base.get(index)
    if entry is None or not entry or entry != witness.get(index):
        return frozenset()
    anchors = overlay.get("protected_anchors")
    ops = overlay.get("ops")
    if (
        not isinstance(anchors, list)
        or not anchors
        or not isinstance(ops, list)
        or not ops
    ):
        return frozenset()
    reserved = {row["path"] for row in (*anchors, *ops)}
    if not any(
        p.startswith("src/testing/") and p.endswith((".spec.ts", ".test.ts"))
        for p in reserved
    ):
        return frozenset()
    # Only named exports from an unchanged public entry point, or a direct
    # named import called by that module on both sides, establish ownership.
    exports = re.compile(rb"(?m)^export (?:async )?function (\w+)\(")
    named = re.compile(
        rb"""(?m)^(import|export) \{ ([\w, ]+) \} from ['"]\./([\w/-]+)['"];?$"""
    )
    modules: dict[str, set[bytes]] = {}
    for path, old in base.items():
        if (
            not path.startswith("src/testing/")
            or not path.endswith(".ts")
            or path.endswith(".d.ts")
            or is_test_file(path.replace("src/testing/", "src/", 1))
            or path not in witness
        ):
            continue
        new = witness[path]
        if any(
            re.search(rb"(?m)^\s*(?:it|test|describe|expect)\s*[.(]", data)
            for data in (old, new)
        ):
            continue
        symbols = set(exports.findall(old)) & set(exports.findall(new))
        if symbols:
            modules[path] = symbols
    public: set[str] = set()
    for kind, names, module in named.findall(entry):
        target = "src/testing/" + module.decode("ascii") + ".ts"
        if kind == b"export" and modules.get(target, set()).intersection(
            names.split(b", ")
        ):
            public.add(target)
    sources = public.copy()
    for caller in public:
        for kind, names, module in set(named.findall(base[caller])) & set(
            named.findall(witness[caller])
        ):
            if kind != b"import" or b"/" in module:
                continue
            target = str(
                PurePosixPath(caller).with_name(module.decode("ascii") + ".ts")
            )
            for symbol in modules.get(target, set()).intersection(names.split(b", ")):
                call = rb"\b" + re.escape(symbol) + rb"\("
                if re.search(call, base[caller]) and re.search(call, witness[caller]):
                    sources.add(target)
    return frozenset(p for p in sources - reserved if base[p] != witness[p])


def _decompose_product_only_tree(
    *,
    start_files: dict[str, bytes],
    start_modes: dict[str, str],
    submitted_files: dict[str, bytes],
    submitted_modes: dict[str, str],
    overlay_plan: dict[str, Any] | None = None,
    restore_mixed_inline_tests: bool = False,
    testing_api: frozenset[str] = frozenset(),
) -> tuple[dict[str, bytes], dict[str, str]]:
    """Keep ONLY non-test changes from `submitted_files`, restoring baseline test files & mixed-file test regions (`B3`)."""
    out_files: dict[str, bytes] = {}
    out_modes: dict[str, str] = {}
    for rel, content in start_files.items():
        if is_test_file(rel) and rel not in testing_api:
            out_files[rel] = content
            out_modes[rel] = start_modes.get(rel, "100644")
    for rel, content in submitted_files.items():
        if not is_test_file(rel) or rel in testing_api:
            out_files[rel] = content
            out_modes[rel] = submitted_modes.get(rel, "100644")

    # B3: On `joint` tasks (`restore_mixed_inline_tests=True`, where `"tests"` role edits are permitted),
    # restore baseline inline test spans on non-protected mixed files so model test edits never leak into `product_eval`,
    # while preserving `protected_anchors` tamper/drift detection on `product`-only tasks!
    if (
        restore_mixed_inline_tests
        and isinstance(overlay_plan, dict)
        and isinstance(overlay_plan.get("ops"), list)
    ):
        protected_paths = {
            str(pa.get("path") or "")
            for pa in (overlay_plan.get("protected_anchors") or ())
            if isinstance(pa, dict)
        }
        for raw_op in overlay_plan["ops"]:
            if not isinstance(raw_op, dict) or raw_op.get("op") != "anchored_splice":
                continue
            m_path = str(raw_op.get("path") or "")
            anc = raw_op.get("anchor")
            if (
                not m_path
                or m_path in protected_paths
                or m_path not in start_files
                or m_path not in out_files
                or not isinstance(anc, dict)
            ):
                continue
            b_ctx = str(anc.get("before_context") or "").encode("utf-8")
            a_ctx = str(anc.get("after_context") or "").encode("utf-8")
            if not b_ctx or not a_ctx:
                continue
            base_raw = start_files[m_path]
            sub_raw = out_files[m_path]
            if (
                base_raw.count(b_ctx) == 1
                and base_raw.count(a_ctx) == 1
                and sub_raw.count(b_ctx) == 1
                and sub_raw.count(a_ctx) == 1
            ):
                bs = base_raw.index(b_ctx)
                be = base_raw.index(a_ctx, bs + len(b_ctx)) + len(a_ctx)
                ss = sub_raw.index(b_ctx)
                se = sub_raw.index(a_ctx, ss + len(b_ctx)) + len(a_ctx)
                if bs < be and ss < se:
                    out_files[m_path] = sub_raw[:ss] + base_raw[bs:be] + sub_raw[se:]
    return out_files, out_modes


class TrinitySWEArkBackend(SWEProtocolBackend):
    """Official `trinity/v1` SWE-Ark backend registered into `TrustedProtocolRegistry`."""

    def __init__(
        self,
        bundle: LoadedReleaseBundle,
        *,
        backend_version: str = "1.2.0",
        verifier_image_override: str | None = None,
        effective_verifier_digest: str = "",
    ) -> None:
        self._bundle = bundle
        self._version = backend_version
        self._verifier_image_override = verifier_image_override
        self._effective_verifier_digest = effective_verifier_digest

    def with_effective_verifier_digest(self, digest: str) -> TrinitySWEArkBackend:
        """Return a shallow copy committing `effective_verifier_digest` into `grader_fingerprint` (`R14`)."""
        if not digest or self._effective_verifier_digest == digest:
            return self
        return TrinitySWEArkBackend(
            self._bundle,
            backend_version=self._version,
            verifier_image_override=self._verifier_image_override,
            effective_verifier_digest=digest,
        )

    @property
    @override
    def protocol_id(self) -> str:
        return "trinity/v1"

    @property
    @override
    def backend_version(self) -> str:
        return self._version

    @property
    @override
    def supported_capabilities(self) -> frozenset[str]:
        return frozenset(
            {
                "argv_exec",
                "timeout",
                "env_allowlist",
                "separate_verifier",
                "overlay_v1",
                "four_group_joint",
            }
        )

    def _resolve_binding(self, task_ref: TaskRef) -> dict[str, Any]:
        if task_ref.bundle_root_sha256 != self._bundle.release_sha256:
            raise TrustedConfigError(
                f"TaskRef bundle_root_sha256 {task_ref.bundle_root_sha256} != loaded bundle {self._bundle.release_sha256}",
                code="bundle_root_digest_mismatch",
            )
        binding = self._bundle.bindings_by_id.get(task_ref.binding_id)
        if binding is None:
            raise TrustedConfigError(
                f"Unknown binding_id {task_ref.binding_id!r}", code="unknown_binding_id"
            )
        if (
            str(binding["task_id"]) != task_ref.task_id
            or str(binding["task_version"]) != task_ref.task_version
        ):
            raise TrustedConfigError(
                "TaskRef task_id/task_version mismatch with binding",
                code="task_identity_mismatch",
            )
        return binding

    def _verify_and_resolve_e2_handoff_plan(
        self,
        *,
        binding: dict[str, Any],
        start_ref: StartRef,
    ) -> dict[str, Any] | None:
        """Verify `StartRef` workspace `W` or E2 continuous handoff plan+receipt against frozen `ReleaseBundle` (`M2`, `R13`)."""
        bid = str(binding["binding_id"])
        expected_ws, expected_modes_raw = (
            self._bundle.load_initial_workspace_with_modes(binding)
        )
        expected_modes = {k: expected_modes_raw.get(k, "100644") for k in expected_ws}
        actual_p_modes = {
            k: (start_ref.repo_modes.get("primary") or {}).get(
                k, expected_modes.get(k, "100644")
            )
            for k in start_ref.repo_trees["primary"]
        }
        anchor_w_digest = tree_and_mode_digest(expected_ws, expected_modes)
        actual_w_digest = tree_and_mode_digest(
            start_ref.repo_trees["primary"], actual_p_modes
        )
        gid = str(binding["graph_id"])
        gdoc = self._bundle.graphs[gid]
        scenario = str(gdoc["scenario"])
        graph_bids = [str(b["binding_id"]) for b in self._bundle.bindings_by_graph[gid]]
        pos = graph_bids.index(bid) if bid in graph_bids else -1

        if start_ref.active_handoff_plan is None:
            if start_ref.handoff_receipt_sha256:
                raise TrustedConfigError(
                    f"Unexpected handoff_receipt_sha256 without active_handoff_plan on {bid!r}",
                    code="unauthorized_handoff_exception",
                )
            if actual_w_digest != anchor_w_digest:
                raise TrustedConfigError(
                    f"StartRef primary workspace W does not match frozen ReleaseBundle workspace on {bid!r}",
                    code="start_workspace_digest_mismatch",
                )
            return None

        ho = start_ref.active_handoff_plan
        if (
            scenario != "E2"
            or pos <= 0
            or not isinstance(ho, dict)
            or not ho
            or not start_ref.handoff_receipt_sha256
        ):
            raise TrustedConfigError(
                f"Unauthorized handoff workspace exception on {scenario} pos={pos} ({bid!r})",
                code="unauthorized_handoff_exception",
            )
        expected_prev_bid = graph_bids[pos - 1]
        ho_plan_rel = f"verifier/handoffs/{expected_prev_bid}/{bid}/plan.json"
        try:
            frozen_ho_plan = self._bundle.read_verified_json(ho_plan_rel)
        except BundleIntegrityError as exc:
            raise TrustedConfigError(
                f"Missing or corrupt frozen E2 handoff plan for {bid!r}: {exc}",
                code="missing_frozen_handoff_plan",
            ) from exc
        if (
            not isinstance(frozen_ho_plan, dict)
            or not bool(frozen_ho_plan.get("supported"))
            or str(frozen_ho_plan.get("from_binding_id") or "") != expected_prev_bid
            or str(frozen_ho_plan.get("to_binding_id") or "") != bid
        ):
            raise TrustedConfigError(
                f"Frozen E2 handoff plan for {bid!r} is unsupported or mismatched",
                code="unsupported_frozen_handoff_plan",
            )

        # R13: Forbid any alteration of obligations/repeal sets (`repealed_checks`, `superseded_checks`, etc.)!
        allowed_runtime_keys = {
            "prev_binding_id",
            "binding_id",
            "anchor_start_digest",
            "merged_start_digest",
            "git_admin_digest",
            "prev_submitted_digest",
            "handoff_plan_sha256",
        }
        unknown_keys = set(ho) - (set(frozen_ho_plan) | allowed_runtime_keys)
        frozen_ho_plan_sha = canonical_sha256(frozen_ho_plan)
        if (
            unknown_keys
            or any(ho.get(fk) != fv for fk, fv in frozen_ho_plan.items())
            or (
                "handoff_plan_sha256" in ho
                and ho.get("handoff_plan_sha256") != frozen_ho_plan_sha
            )
        ):
            raise TrustedConfigError(
                f"Tampered active_handoff_plan on {bid!r} diverges from frozen ReleaseBundle handoff plan",
                code="tampered_active_handoff_plan",
            )

        ho_prev_bid = str(ho.get("prev_binding_id") or ho.get("from_binding_id") or "")
        ho_cur_bid = str(ho.get("binding_id") or ho.get("to_binding_id") or "")
        prev_sub_digest = str(ho.get("prev_submitted_digest") or "")
        actual_git_digest = tree_and_mode_digest(
            start_ref.repo_git_admin.get("primary") or {}, {}
        )
        expected_ho_receipt = canonical_sha256(
            {
                "prev_bid": expected_prev_bid,
                "bid": bid,
                "handoff_plan_sha256": frozen_ho_plan_sha,
                "prev_submitted_digest": prev_sub_digest,
                "anchor_digest": anchor_w_digest,
                "merged_digest": actual_w_digest,
                "git_digest": actual_git_digest,
            }
        )
        if (
            ho_prev_bid != expected_prev_bid
            or ho_cur_bid != bid
            or not prev_sub_digest
            or ho.get("anchor_start_digest") != anchor_w_digest
            or ho.get("merged_start_digest") != actual_w_digest
            or ho.get("git_admin_digest") != actual_git_digest
            or start_ref.handoff_receipt_sha256 != expected_ho_receipt
        ):
            raise TrustedConfigError(
                f"E2 continuous handoff receipt or predecessor digest verification failed on {bid!r}",
                code="invalid_handoff_receipt",
            )
        return frozen_ho_plan

    def _verify_g2_sync_invariants(
        self,
        *,
        gdoc: dict[str, Any],
        node_id: str,
        bid: str,
        b_override: dict[str, Any],
        f2p_req: list[str],
    ) -> tuple[bool, str, list[dict[str, Any]]]:
        """Verify G2 7-field private evidence, frozen `skipped_commits`, `g2_skipped_diffs`, and closed sync range (`B13`)."""
        skips = list(b_override.get("g2_skipped_diffs") or [])
        eval_doc = gdoc.get("eval")
        eval_skips = (
            eval_doc.get("skipped_commits") if isinstance(eval_doc, dict) else None
        )
        if (
            not f2p_req
            or not skips
            or not isinstance(eval_skips, list)
            or not eval_skips
        ):
            return False, "g2_missing_real_f2p_or_skipped_diffs_spec", []

        try:
            priv_shas = validate_g2_private_skipped_evidence(
                b_override.get("g2_skipped_evidence"), bid=bid
            )
        except BundleIntegrityError as exc:
            return False, f"g2_invalid_private_skipped_evidence:{exc.code}", []

        exp_shas_list: list[str] = []
        allowed_g2_keys = {
            "sha",
            "source_pr",
            "target_pr",
            "state",
            "still_effective",
            "version_is_ancestor",
            "naive_replay_result",
        }
        for s in eval_skips:
            if isinstance(s, str):
                exp_shas_list.append(s)
            elif (
                isinstance(s, dict)
                and isinstance(s.get("sha"), str)
                and set(s.keys()) <= allowed_g2_keys
                and s.get("state") in {"rewritten", "改写形式存在"}
                and s.get("still_effective") is True
                and s.get("version_is_ancestor") is True
                and s.get("naive_replay_result")
                in {"conflict", "duplicate_definition", "duplicate_application"}
            ):
                exp_shas_list.append(s["sha"])
            else:
                return (
                    False,
                    "g2_unqualified_or_invalid_skipped_commit_in_graph",
                    [],
                )

        exp_shas = set(exp_shas_list)
        got_shas = {str(sk.get("commit_sha") or "") for sk in skips}
        if (
            len(exp_shas) != len(exp_shas_list)
            or len(got_shas) != len(skips)
            or any(not re.fullmatch(r"[0-9a-f]{7,64}", s) for s in exp_shas)
            or got_shas != exp_shas
            or priv_shas != exp_shas
        ):
            return False, "g2_skipped_set_mismatch_with_frozen_graph", []

        range_sets: list[set[str]] = []
        priv_rec = b_override.get("private_git_view_receipt")
        if (
            isinstance(priv_rec, dict)
            and isinstance(priv_rec.get("g2_verified_range_commits"), list)
            and priv_rec["g2_verified_range_commits"]
        ):
            range_sets.append({str(x) for x in priv_rec["g2_verified_range_commits"]})
        sync_scope = eval_doc.get("sync_scope") if isinstance(eval_doc, dict) else None
        if (
            isinstance(sync_scope, dict)
            and isinstance(sync_scope.get("range_commits"), list)
            and sync_scope["range_commits"]
        ):
            range_sets.append({str(x) for x in sync_scope["range_commits"]})
        for edge in gdoc.get("edges") or []:
            if (
                edge.get("edge_kind", "dev") == "dev"
                and str(edge.get("target")) == node_id
            ):
                for ev in edge.get("code_evidence") or []:
                    if (
                        isinstance(ev, dict)
                        and isinstance(ev.get("range_commits"), list)
                        and ev["range_commits"]
                    ):
                        range_sets.append({str(x) for x in ev["range_commits"]})
        if not range_sets:
            return False, "g2_missing_verified_closed_sync_interval", []
        first_range = range_sets[0]
        if any(rs != first_range for rs in range_sets[1:]) or any(
            not re.fullmatch(r"[0-9a-f]{7,64}", x) for x in first_range
        ):
            return False, "g2_inconsistent_or_invalid_sync_range", []
        if not (exp_shas <= first_range):
            return False, "g2_skipped_sha_outside_sync_range", []

        return True, "ok", skips

    @override
    def prepare(self, task_ref: TaskRef, start_ref: StartRef) -> PreparedTrialMaterial:
        missing_caps = sorted(
            set(task_ref.required_capabilities) - self.supported_capabilities
        )
        if missing_caps:
            raise TrustedConfigError(
                f"Backend {self.protocol_id!r} lacks required capabilities: {missing_caps}",
                code="insufficient_backend_capabilities",
            )

        binding = self._resolve_binding(task_ref)
        alias = str(binding["trial_alias"])
        pub_ws_man = self._bundle.read_verified_json(
            f"public/{alias}/workspace_manifest.json"
        )
        sub_schema = self._bundle.read_verified_json(
            f"public/{alias}/submission_schema.json"
        )
        task_spec = self._bundle.read_verified_json(binding["spec_ref"]["path"])
        runtime_plan = self._bundle.read_verified_json(binding["plan_ref"]["path"])
        validate_runtime_plan(runtime_plan)
        instr_text = self._bundle.read_verified_bytes(
            f"public/{alias}/instruction.md"
        ).decode("utf-8")

        tkind = str(task_spec.get("task_kind") or "")
        if tkind not in VALID_TASK_KINDS or tkind != str(binding.get("task_kind")):
            raise TrustedConfigError(
                f"Unsupported or mismatched task_kind {tkind!r} on {task_ref.binding_id!r}",
                code="invalid_task_kind",
            )

        if (
            "primary" not in start_ref.repo_trees
            or start_ref.writable_repo_roots.get("primary") != "/workspace"
        ):
            raise TrustedConfigError(
                "StartRef must declare primary starting tree mapped to '/workspace'",
                code="missing_primary_start_tree",
            )

        try:
            validate_tree_structure_and_symlinks(
                start_ref.repo_trees["primary"],
                start_ref.repo_modes.get("primary") or {},
            )
        except FreezeIntegrityError as exc:
            raise TrustedConfigError(
                f"Invalid StartRef primary workspace tree: {exc}",
                code="invalid_start_workspace_tree",
            ) from exc

        # M2, B11 & R13: Verify StartRef primary workspace `W` or E2 handoff plan+receipt against frozen ReleaseBundle!
        expected_ws, expected_modes_raw = (
            self._bundle.load_initial_workspace_with_modes(binding)
        )
        expected_modes = {k: expected_modes_raw.get(k, "100644") for k in expected_ws}
        actual_p_modes = {
            k: (start_ref.repo_modes.get("primary") or {}).get(
                k, expected_modes.get(k, "100644")
            )
            for k in start_ref.repo_trees["primary"]
        }
        b_override = (task_spec.get("binding_overrides") or {}).get(
            task_ref.binding_id
        ) or {}
        verified_ho_plan = self._verify_and_resolve_e2_handoff_plan(
            binding=binding,
            start_ref=start_ref,
        )

        # Enforce J3 dual-write vs readonly companion separation (§5 line 62, B14)
        workdir = str(pub_ws_man.get("workdir") or "/workspace")
        declared_writable_roots = {
            normalize_declared_writable_root(str(r), workdir=workdir)
            for r in (pub_ws_man.get("writable_roots") or [workdir])
        }
        ro_mounts = {
            normalize_declared_writable_root(
                str(c.get("mount_path") or ""), workdir=workdir
            ): str(c.get("alias") or "")
            for c in (pub_ws_man.get("readonly_companions") or [])
            if c.get("mount_path")
        }
        if declared_writable_roots & set(ro_mounts):
            raise TrustedConfigError(
                f"readonly_companions cannot be granted write permissions: {sorted(declared_writable_roots & set(ro_mounts))}",
                code="readonly_companion_write_forbidden",
            )
        actual_writable_roots = {
            normalize_declared_writable_root(str(r), workdir=workdir)
            for r in start_ref.writable_repo_roots.values()
        }
        if actual_writable_roots != declared_writable_roots:
            raise TrustedConfigError(
                f"StartRef writable roots {sorted(actual_writable_roots)} != manifest {sorted(declared_writable_roots)}",
                code="writable_roots_mismatch",
            )
        trusted_w_comps, trusted_w_comp_modes = (
            self._bundle.load_writable_companion_trees_with_modes(binding)
        )
        trusted_w_digests_ov = b_override.get("writable_companion_start_digests") or {}
        for w_alias, w_root in sorted(start_ref.writable_repo_roots.items()):
            if w_alias not in start_ref.repo_trees:
                raise TrustedConfigError(
                    f"Dual-write repo {w_alias!r} ({w_root}) lacks starting workspace W in StartRef",
                    code="missing_dual_write_start_tree",
                )
            if w_alias in start_ref.readonly_companions:
                raise TrustedConfigError(
                    f"Repo {w_alias!r} cannot be both writable and in readonly_companions",
                    code="readonly_companion_write_forbidden",
                )
            if w_alias != "primary":
                w_tree = start_ref.repo_trees[w_alias]
                w_modes = start_ref.repo_modes.get(w_alias) or {}
                try:
                    validate_tree_structure_and_symlinks(w_tree, w_modes)
                except FreezeIntegrityError as exc:
                    raise TrustedConfigError(
                        f"Invalid StartRef tree for writable repo {w_alias!r}: {exc}",
                        code="invalid_start_workspace_tree",
                    ) from exc
                actual_comp_w_digest = tree_and_mode_digest(w_tree, w_modes)
                if w_alias in trusted_w_comps:
                    exp_cw_digest = tree_and_mode_digest(
                        trusted_w_comps[w_alias],
                        trusted_w_comp_modes.get(w_alias) or {},
                    )
                elif w_alias in trusted_w_digests_ov:
                    exp_cw_digest = str(trusted_w_digests_ov[w_alias])
                else:
                    raise TrustedConfigError(
                        f"Dual-write repo {w_alias!r} lacks trusted start digest in ReleaseBundle",
                        code="unverified_dual_write_start_tree",
                    )
                if actual_comp_w_digest != exp_cw_digest:
                    raise TrustedConfigError(
                        f"Dual-write repo {w_alias!r} start tree digest mismatch with trusted ReleaseBundle start state",
                        code="dual_write_start_digest_mismatch",
                    )

        expected_comps, expected_comp_modes = (
            self._bundle.load_companion_trees_with_modes(binding)
        )
        if set(start_ref.readonly_companions) != set(expected_comps):
            raise TrustedConfigError(
                f"StartRef readonly_companions {sorted(start_ref.readonly_companions)} != bundle {sorted(expected_comps)}",
                code="companion_start_digest_mismatch",
            )
        eff_comp_modes: dict[str, dict[str, str]] = {}
        for c_alias, c_tree in sorted(start_ref.readonly_companions.items()):
            cm = (
                start_ref.readonly_companion_modes.get(c_alias)
                or expected_comp_modes.get(c_alias)
                or {}
            )
            if tree_and_mode_digest(c_tree, cm) != tree_and_mode_digest(
                expected_comps[c_alias], expected_comp_modes.get(c_alias)
            ):
                raise TrustedConfigError(
                    f"Readonly companion {c_alias!r} tree/modes mismatch with frozen ReleaseBundle",
                    code="companion_start_digest_mismatch",
                )
            eff_comp_modes[c_alias] = cm

        pub_inputs: dict[str, bytes] = {}
        for ck in sorted(self._bundle._checksums):
            prefix = f"public/{alias}/inputs/"
            if ck.startswith(prefix):
                pub_inputs[ck.removeprefix(prefix)] = self._bundle.read_verified_bytes(
                    ck
                )

        if (
            binding["scenario"] == "J2"
            and binding.get("dev_predecessors")
            and not any(pub_inputs.values())
        ):
            raise TrustedConfigError(
                "Missing the original J2 specification", code="missing_j2_spec"
            )
        materials = self._bundle.load_screened_materials(binding)
        sections = [public_statement(instr_text, pub_ws_man, tuple(pub_inputs)).strip()]
        if materials:
            sections.append("## Historical Context\n\n" + "\n\n---\n\n".join(materials))
        if sub_schema.get("requires_explicit_decision"):
            opts = ", ".join(
                f"`{o}`"
                for o in (
                    sub_schema.get("decision_options")
                    or ["transplant", "do_not_transplant"]
                )
            )
            sections.append(
                "## Submission Protocol\n\n"
                f'Write `/logs/artifacts/swe_ark_submission.json` containing JSON key `"decision"` set to one of {opts}.'
            )
        assembled_instruction = "\n\n".join(s for s in sections if s) + "\n"

        artifact_cfgs = tuple(
            ArtifactConfig(
                source=export_source_for_alias(w_alias),
                destination=artifact_destination_for_alias(w_alias),
                exclude=list(start_ref.excluded_untracked_dirs.get(w_alias, ())),
            )
            for w_alias in sorted(start_ref.writable_repo_roots)
        )

        agent_img = str(
            runtime_plan.get("image_ref")
            or pub_ws_man.get("image_ref")
            or "swe-ark/base:v1"
        )
        verifier_img = self._verifier_image_override or _ensure_pinned_verifier_image(
            agent_img
        )

        overlay_digest = ""
        if task_spec.get("overlay_plan_path"):
            ov_path_str = str(task_spec["overlay_plan_path"])
            ov_raw_b = self._bundle.read_verified_bytes(ov_path_str)
            try:
                validate_overlay_plan_static_permissions(
                    self._bundle.read_verified_json(ov_path_str),
                    payload_reader=self._bundle.read_verified_bytes,
                    reference_tree=start_ref.repo_trees.get("primary"),
                    strict_python_encoding=True,
                )
            except OverlayPlanCorruptError as exc:
                raise BundleIntegrityError(str(exc), code=exc.code) from exc
            overlay_digest = sha256_bytes(ov_raw_b)

        gdoc_prep = self._bundle.graphs[binding["graph_id"]]
        scenario_prep = str(gdoc_prep["scenario"])
        if scenario_prep == "J3":
            req_sides_prep = set(
                b_override.get("j3_required_sides") or ("upstream", "downstream")
            )
            ok_req_p, _, all_req_prep, _, _, _ = _derive_required_checks_from_spec(
                task_spec=task_spec,
                scenario=scenario_prep,
                active_handoff_plan=verified_ho_plan,
            )
            if ok_req_p:
                resolve_or_validate_j3_check_ownership(
                    runtime_plan=runtime_plan,
                    required_checks=all_req_prep,
                    required_sides=req_sides_prep,
                    explicit_ownership=b_override.get("j3_check_ownership"),
                    bid=task_ref.binding_id,
                )
        controls_payload = {
            "witness": self._bundle._checksums.get(
                str(task_spec.get("witness_patch_path") or ""), ""
            ),
            "mutants": [
                {
                    "id": m.get("mutant_id"),
                    "sha": self._bundle._checksums.get(
                        str(m.get("patch_path") or ""), ""
                    ),
                    "targets": m.get("target_checks"),
                }
                for m in (task_spec.get("wrong_impl_mutants") or [])
            ],
            "binding_overrides": (task_spec.get("binding_overrides") or {}).get(
                task_ref.binding_id
            )
            or {},
            "handoff": verified_ho_plan or {},
            "handoff_receipt": start_ref.handoff_receipt_sha256,
        }

        from harbor.swe_harbor.network import validate_agent_network_policy

        validated_net = validate_agent_network_policy(
            start_ref.agent_network_mode,
            start_ref.agent_allowed_hosts,
            (),
            is_verifier=False,
            require_preflight_urls=False,
        )
        ans_fp = compute_answer_fingerprint(
            AnswerFingerprintInputs(
                task_id=task_ref.task_id,
                task_version=task_ref.task_version,
                binding_id=task_ref.binding_id,
                repo_start_digests={
                    a: tree_and_mode_digest(
                        t,
                        actual_p_modes
                        if a == "primary"
                        else start_ref.repo_modes.get(a),
                    )
                    for a, t in sorted(start_ref.repo_trees.items())
                },
                git_view_digests={
                    a: tree_and_mode_digest(g, {})
                    for a, g in sorted(start_ref.repo_git_admin.items())
                },
                readonly_companion_digests={
                    a: tree_and_mode_digest(ct, eff_comp_modes.get(a))
                    for a, ct in sorted(start_ref.readonly_companions.items())
                },
                statement_digest=str(binding["statement_digest"]),
                public_inputs_digest=tree_and_mode_digest(pub_inputs, {}),
                materials_digest=canonical_sha256(list(materials)),
                writable_roots=tuple(sorted(declared_writable_roots)),
                allowed_roles=tuple(sorted(start_ref.allowed_roles)),
                exclusion_rules=start_ref.excluded_untracked_dirs,
                agent_image_ref=agent_img,
                network_mode=validated_net.network_mode,
                allowed_hosts=validated_net.allowed_hosts,
                agent_bundle_sha256=start_ref.agent_bundle_sha256,
                agent_timeout_sec=float(start_ref.agent_timeout_sec),
                agent_user=start_ref.agent_user,
                effective_task_digest=start_ref.effective_task_digest,
                extra_instructions_digest=start_ref.extra_instructions_digest,
            )
        )
        grd_fp = compute_grader_fingerprint(
            GraderFingerprintInputs(
                protocol_id=self.protocol_id,
                backend_version=self._version,
                spec_digest=str(binding["spec_ref"]["sha256"]),
                overlay_digest=overlay_digest,
                controls_digest=canonical_sha256(controls_payload),
                runtime_plan_digest=str(binding["plan_ref"]["sha256"]),
                parser_version="evalcraft_parser.v1",
                verifier_image_ref=verifier_img,
                effective_verifier_digest=(
                    start_ref.effective_verifier_digest
                    or self._effective_verifier_digest
                ),
            )
        )

        return PreparedTrialMaterial(
            task_ref=task_ref,
            public_instruction=assembled_instruction,
            public_inputs=pub_inputs,
            submission_schema=sub_schema,
            artifact_configs=artifact_cfgs,
            agent_image_ref=agent_img,
            verifier_image_ref=verifier_img,
            verifier_private_token=f"priv_{secrets.token_hex(16)}",
            answer_fingerprint=ans_fp,
            grader_fingerprint=grd_fp,
            required_capabilities=task_ref.required_capabilities,
        )

    @override
    def plan(self, attempt: AttemptContext, submission: SubmissionRef) -> ExecutionPlan:
        binding = self._resolve_binding(attempt.task_ref)
        bid = str(binding["binding_id"])
        gid = str(binding["graph_id"])
        gdoc = self._bundle.graphs[gid]
        scenario = str(gdoc["scenario"])
        node_id = str(binding["node_id"])

        _, projected_dev, expected_mode, expected_dec, is_graph_reject = (
            derive_graph_identity(gdoc, node_id)
        )
        task_spec = self._bundle.read_verified_json(binding["spec_ref"]["path"])
        runtime_plan = self._bundle.read_verified_json(binding["plan_ref"]["path"])
        sub_schema = self._bundle.read_verified_json(
            f"public/{binding['trial_alias']}/submission_schema.json"
        )
        b_override = (task_spec.get("binding_overrides") or {}).get(bid) or {}

        tkind = str(task_spec.get("task_kind") or "")
        is_f2_refusal = (
            is_graph_reject
            or bool(b_override.get("f2_is_refusal"))
            or tkind == "decision"
        )
        is_f2_positive = scenario == "F2" and expected_mode == "D" and not is_f2_refusal

        def _f2_metrics(
            extra: dict[str, Any] | None = None, *, false_tp: bool | None = None
        ) -> dict[str, Any]:
            ft = (
                false_tp
                if false_tp is not None
                else bool(is_f2_refusal and submission.decision == "transplant")
            )
            m: dict[str, Any] = {
                "is_f2_refusal": is_f2_refusal,
                "is_f2_positive_target": is_f2_positive,
                "submitted_decision": submission.decision,
                "false_transplant": ft,
            }
            if extra is not None:
                m.update(extra)
            return m

        def _terminal(
            outcome: VerdictOutcome,
            reason: str,
            *,
            submetrics: dict[str, Any] | None = None,
        ) -> ExecutionPlan:
            return ExecutionPlan.create(
                attempt_id=attempt.attempt_id,
                trial_key=attempt.trial_key,
                run_generation=attempt.run_generation,
                answer_fingerprint=attempt.answer_fingerprint,
                grader_fingerprint=attempt.grader_fingerprint,
                submission_sha256=submission.submission_sha256,
                protocol_id=self.protocol_id,
                is_terminal=True,
                terminal_outcome=outcome,
                terminal_reason=reason,
                terminal_submetrics=submetrics
                if submetrics is not None
                else _f2_metrics(),
            )

        # B1: Reject unknown or mismatched task_kind immediately
        if tkind not in VALID_TASK_KINDS or tkind != str(binding.get("task_kind")):
            return _terminal("indeterminate", f"invalid_task_kind:{tkind}")

        # Reject submissions touching undeclared/readonly repos
        allowed_repo_aliases = set(attempt.start_ref.writable_repo_roots)
        if not set(submission.repo_trees).issubset(allowed_repo_aliases):
            extra_repos = sorted(set(submission.repo_trees) - allowed_repo_aliases)
            return _terminal(
                "unresolved", f"unauthorized_repository_write:{extra_repos[0]}"
            )

        start_ws = attempt.start_ref.repo_trees["primary"]
        start_modes = {
            k: (attempt.start_ref.repo_modes.get("primary") or {}).get(k, "100644")
            for k in start_ws
        }

        raw_primary = submission.repo_trees.get("primary")
        if raw_primary is None:
            return _terminal("indeterminate", "missing_primary_repo_in_submission")

        clean_submitted: dict[str, bytes] = {}
        clean_modes: dict[str, str] = {}
        raw_p_modes = submission.repo_modes.get("primary") or {}
        try:
            for rel, content in raw_primary.items():
                norm = validate_safe_bundle_relpath(rel, forbid_git=True)
                clean_submitted[norm] = content
                m_val = (
                    raw_p_modes.get(rel)
                    or raw_p_modes.get(norm)
                    or start_modes.get(norm, "100644")
                )
                if m_val not in {"100644", "100755", "120000"}:
                    raise BundleIntegrityError(
                        f"Unsupported submitted mode {m_val!r}",
                        code="invalid_submitted_mode",
                    )
                clean_modes[norm] = m_val
            validate_tree_structure_and_symlinks(clean_submitted, clean_modes)
            sub_symlinks = {
                k: clean_submitted[k] for k, m in clean_modes.items() if m == "120000"
            }
            if sub_symlinks:
                validate_in_memory_symlink_graph(sub_symlinks)
        except (BundleIntegrityError, FreezeIntegrityError) as exc:
            return _terminal("unresolved", f"unsafe_submitted_path:{exc.code}")

        # Validate any additional authorized writable repos (e.g. explicit dual-write J3)
        clean_extra_repos: dict[str, dict[str, bytes]] = {}
        clean_extra_modes: dict[str, dict[str, str]] = {}
        for r_alias in sorted(allowed_repo_aliases - {"primary"}):
            r_start_m = attempt.start_ref.repo_modes.get(r_alias) or {}
            r_sub = submission.repo_trees.get(r_alias)
            if r_sub is None:
                return _terminal(
                    "indeterminate", f"missing_writable_repo_in_submission:{r_alias}"
                )
            r_sub_m = submission.repo_modes.get(r_alias) or {}
            c_map: dict[str, bytes] = {}
            cm_map: dict[str, str] = {}
            try:
                for rel, content in r_sub.items():
                    norm = validate_safe_bundle_relpath(rel, forbid_git=True)
                    c_map[norm] = content
                    mv = (
                        r_sub_m.get(rel)
                        or r_sub_m.get(norm)
                        or r_start_m.get(norm, "100644")
                    )
                    if mv not in {"100644", "100755", "120000"}:
                        raise BundleIntegrityError(
                            f"Unsupported mode {mv!r}", code="invalid_submitted_mode"
                        )
                    cm_map[norm] = mv
                validate_tree_structure_and_symlinks(c_map, cm_map)
                s_links = {k: c_map[k] for k, m in cm_map.items() if m == "120000"}
                if s_links:
                    validate_in_memory_symlink_graph(s_links)
            except (BundleIntegrityError, FreezeIntegrityError) as exc:
                return _terminal("unresolved", f"unsafe_submitted_path:{exc.code}")
            clean_extra_repos[r_alias] = c_map
            clean_extra_modes[r_alias] = cm_map

        # Conflict markers or unmerged Git index
        has_conflict_markers = bool(submission.unmerged_git_repos)
        if not has_conflict_markers:
            for rel, content in clean_submitted.items():
                if start_ws.get(rel) != content and b"\x00" not in content:
                    txt = content.decode("utf-8", errors="replace")
                    if (
                        "<<<<<<< " in txt
                        and ">>>>>>> " in txt
                        and _GIT_CONFLICT_MARKER_RE.search(txt)
                    ):
                        has_conflict_markers = True
                        break
        if has_conflict_markers:
            return _terminal("unresolved", "unresolved_git_merge_conflicts")

        # Explicit F2 decision protocol check (`transplant | do_not_transplant`)
        requires_dec = expected_dec or bool(
            sub_schema.get("requires_explicit_decision")
        )
        if requires_dec:
            allowed_opts = set(
                sub_schema.get("decision_options")
                or ["transplant", "do_not_transplant"]
            )
            if (
                submission.decision is None
                or not submission.decision
                or submission.decision not in allowed_opts
            ):
                return _terminal("unresolved", "missing_or_invalid_explicit_decision")

        # Role write permissions (checking both bytes and modes across all writable repos)
        allowed_roles = set(
            sub_schema.get("allowed_change_roles")
            or attempt.start_ref.allowed_roles
            or ("product",)
        )
        all_repo_pairs = [
            ("primary", start_ws, start_modes, clean_submitted, clean_modes),
            *[
                (
                    ra,
                    attempt.start_ref.repo_trees.get(ra, {}),
                    {
                        k: (attempt.start_ref.repo_modes.get(ra) or {}).get(k, "100644")
                        for k in attempt.start_ref.repo_trees.get(ra, {})
                    },
                    clean_extra_repos[ra],
                    clean_extra_modes[ra],
                )
                for ra in sorted(clean_extra_repos)
            ],
        ]
        testing_api: frozenset[str] = frozenset()
        if (
            tkind == "product"
            and allowed_roles == {"product"}
            and not is_f2_refusal
            and "src/testing/index.ts" in start_ws
            and task_spec.get("witness_patch_path")
            and task_spec.get("overlay_plan_path")
        ):
            original, original_modes = decode_tree_asset(
                self._bundle.read_verified_json(binding["workspace_ref"]["path"])
            )
            reference, reference_modes = decode_tree_asset(
                self._bundle.read_verified_json(str(task_spec["witness_patch_path"]))
            )
            verified_overlay = self._bundle.read_verified_json(
                str(task_spec["overlay_plan_path"])
            )
            testing_api = frozenset(
                p
                for p in _testing_api_sources(original, reference, verified_overlay)
                if original_modes.get(p) == reference_modes.get(p) == "100644"
                and start_modes.get(p) == clean_modes.get(p) == "100644"
                and p in start_ws
                and p in clean_submitted
            )
        for _ra, s_files, s_modes, c_files, c_modes in all_repo_pairs:
            for rel in sorted(set(s_files) | set(c_files)):
                if s_files.get(rel) == c_files.get(rel) and s_modes.get(
                    rel
                ) == c_modes.get(rel):
                    continue
                if is_test_file(rel) and not (_ra == "primary" and rel in testing_api):
                    if "tests" not in allowed_roles and "product" not in allowed_roles:
                        return _terminal(
                            "unresolved", f"unauthorized_test_file_modification:{rel}"
                        )
                    # On product/decision tasks, agent edits to test files (e.g., adding
                    # self-check unit tests) are discarded by `_decompose_product_only_tree`
                    # below, restoring baseline test files before applying the official
                    # hidden test overlay.
                else:
                    if "product" not in allowed_roles:
                        return _terminal(
                            "unresolved",
                            f"unauthorized_product_file_modification:{rel}",
                        )

        agent_non_test_diff = build_filtered_tree_diff(
            start_ws,
            clean_submitted,
            base_modes=start_modes,
            submitted_modes=clean_modes,
            testing_api=testing_api,
        )

        # F2 refusal / positive pre-execution checks
        f2_cov_metric: float | None = None
        if is_f2_refusal:
            ref_diff_rel = b_override.get("f2_source_non_test_diff_path")
            if not ref_diff_rel:
                return _terminal("indeterminate", "missing_f2_source_reference_diff")
            ref_diff_text = self._bundle.read_verified_bytes(str(ref_diff_rel)).decode(
                "utf-8"
            )
            cov_out = check_strict_directional_coverage_below(
                ref_diff_text, agent_non_test_diff
            )
            if cov_out.inconclusive:
                return _terminal("indeterminate", cov_out.reason)
            f2_cov_metric = cov_out.coverage_a
            decision_ok = submission.decision == "do_not_transplant"
            if not decision_ok or not cov_out.passed:
                return _terminal(
                    "unresolved",
                    "f2_refusal_decision_wrong"
                    if not decision_ok
                    else "f2_refusal_source_patch_coverage_exceeded",
                    submetrics=_f2_metrics(
                        {"source_patch_coverage": f2_cov_metric},
                        false_tp=(not decision_ok) or (not cov_out.passed),
                    ),
                )
        elif is_f2_positive:
            if submission.decision != "transplant":
                return _terminal("unresolved", "f2_positive_wrongly_refused")
            if not task_spec.get("f2p"):
                return _terminal(
                    "indeterminate", "f2_positive_missing_required_f2p_spec"
                )

        # B1 & R13: Re-verify frozen E2 handoff plan from ReleaseBundle and derive complete required checks
        try:
            verified_ho_plan_for_plan = self._verify_and_resolve_e2_handoff_plan(
                binding=binding,
                start_ref=attempt.start_ref,
            )
        except TrustedConfigError as exc:
            return _terminal("indeterminate", f"invalid_handoff_state:{exc.code}")

        ok_req, req_err, all_req_list, f2p_req, p2p_req, n2p_req = (
            _derive_required_checks_from_spec(
                task_spec=task_spec,
                scenario=scenario,
                active_handoff_plan=verified_ho_plan_for_plan,
            )
        )
        if not ok_req:
            return _terminal("indeterminate", req_err)

        independent_keep_req = [
            c
            for c in all_req_list
            if c not in f2p_req and c not in p2p_req and c not in n2p_req
        ]

        if is_f2_refusal and not p2p_req:
            return _terminal("indeterminate", "f2_refusal_empty_p2p_spec")
        if tkind != "test_only" and not all_req_list:
            return _terminal("indeterminate", "invalid_empty_required_checks_spec")

        # B13: Pre-validate G2 7-field private skipped evidence & closed sync interval before scheduling groups
        is_g2_sync_target = scenario == "G2" and (
            expected_mode == "C" or bool(projected_dev)
        )
        if is_g2_sync_target or b_override.get("g2_skipped_diffs"):
            ok_g2, g2_err, _ = self._verify_g2_sync_invariants(
                gdoc=gdoc,
                node_id=node_id,
                bid=bid,
                b_override=b_override,
                f2p_req=f2p_req,
            )
            if not ok_g2:
                return _terminal("indeterminate", g2_err)

        _, bundle_comp_modes = self._bundle.load_companion_trees_with_modes(binding)
        eff_comp_modes = {
            ca: attempt.start_ref.readonly_companion_modes.get(ca)
            or bundle_comp_modes.get(ca)
            or {}
            for ca in sorted(attempt.start_ref.readonly_companions)
        }
        for ca, ct in sorted(attempt.start_ref.readonly_companions.items()):
            try:
                validate_tree_structure_and_symlinks(ct, eff_comp_modes.get(ca) or {})
            except FreezeIntegrityError as exc:
                return _terminal(
                    "indeterminate", f"invalid_readonly_companion_tree:{ca}:{exc.code}"
                )

        if (
            scenario in {"H1", "H2", "J1"}
            and projected_dev
            and attempt.evidence_mode == "structured_report"
            and not attempt.start_ref.readonly_companions
            and not clean_extra_repos
        ):
            return _terminal("indeterminate", "missing_required_companion")

        # Determine actual obligations (`has_product_eval`, `has_test_eval`, `has_joint_eval`)
        has_product_obligation = tkind in {"product", "decision", "joint"}
        has_test_obligation = tkind in {"test_only", "joint"}
        has_joint_obligation = has_product_obligation and has_test_obligation

        build_cmds, test_cmds = _split_runtime_steps(runtime_plan)
        base_digest = tree_and_mode_digest(start_ws, start_modes)
        groups: list[ExecutionGroupSpec] = []
        overlay_rel = task_spec.get("overlay_plan_path")
        ov_plan_doc: dict[str, Any] | None = (
            self._bundle.read_verified_json(str(overlay_rel)) if overlay_rel else None
        )

        if has_product_obligation:
            # B3: Decompose submission by role (including mixed-file inline test regions on joint tasks) so model test edits NEVER enter `product_eval`!
            prod_only_files, prod_only_modes = _decompose_product_only_tree(
                start_files=start_ws,
                start_modes=start_modes,
                submitted_files=clean_submitted,
                submitted_modes=clean_modes,
                overlay_plan=ov_plan_doc,
                restore_mixed_inline_tests=("tests" in allowed_roles),
                testing_api=testing_api,
            )
            extra_prod_repos: dict[str, dict[str, bytes]] = {}
            extra_prod_modes: dict[str, dict[str, str]] = {}
            for ra in sorted(clean_extra_repos):
                ra_start = attempt.start_ref.repo_trees.get(ra, {})
                ra_start_m = {
                    k: (attempt.start_ref.repo_modes.get(ra) or {}).get(k, "100644")
                    for k in ra_start
                }
                ep_f, ep_m = _decompose_product_only_tree(
                    start_files=ra_start,
                    start_modes=ra_start_m,
                    submitted_files=clean_extra_repos[ra],
                    submitted_modes=clean_extra_modes[ra],
                )
                extra_prod_repos[ra] = ep_f
                extra_prod_modes[ra] = ep_m

            try:
                validate_tree_structure_and_symlinks(prod_only_files, prod_only_modes)
                for ra in sorted(extra_prod_repos):
                    validate_tree_structure_and_symlinks(
                        extra_prod_repos[ra], extra_prod_modes[ra]
                    )
            except FreezeIntegrityError as exc:
                return _terminal(
                    "indeterminate",
                    f"inconclusive_overlay_conflict:role_decomposition:{exc.code}",
                )

            assembled_files = dict(prod_only_files)
            assembled_modes = dict(prod_only_modes)
            ov_spliced_ranges: dict[str, tuple[tuple[int, int], ...]] = {}
            if ov_plan_doc is not None:
                try:
                    ov_res = assemble_verifier_overlay(
                        prod_only_files,
                        ov_plan_doc,
                        submitted_modes=prod_only_modes,
                        payload_reader=self._bundle.read_verified_bytes,
                        reference_tree=start_ws,
                    )
                except OverlayPlanCorruptError as exc:
                    raise BundleIntegrityError(str(exc), code=exc.code) from exc
                if ov_res.status == "tampered":
                    return _terminal("unresolved", f"verifier_tampered:{ov_res.reason}")
                if ov_res.status == "inconclusive_overlay_conflict":
                    return _terminal(
                        "indeterminate",
                        f"inconclusive_overlay_conflict:{ov_res.reason}",
                    )
                assembled_files = ov_res.assembled_files
                assembled_modes = ov_res.assembled_modes
                ov_spliced_ranges = ov_res.spliced_line_ranges

            try:
                validate_tree_structure_and_symlinks(assembled_files, assembled_modes)
            except FreezeIntegrityError as exc:
                return _terminal(
                    "indeterminate",
                    f"inconclusive_overlay_conflict:post_assembly:{exc.code}",
                )

            whole_ov_paths = {
                str(op.get("path") or "")
                for op in ((ov_plan_doc or {}).get("ops") or ())
                if isinstance(op, dict)
                and op.get("op") in {"file_put", "file_delete", "git_apply_3way"}
            }
            prot_paths_set = {
                str(anc.get("path") or "")
                for anc in ((ov_plan_doc or {}).get("protected_anchors") or ())
                if isinstance(anc, dict)
                and anc.get("kind") in {"whole_file", "forbidden_path"}
            }
            prod_attr_primary = sorted(
                rel
                for rel, b in prod_only_files.items()
                if (not is_test_file(rel) or rel in testing_api)
                and rel not in prot_paths_set
                and rel not in whole_ov_paths
                and (
                    start_ws.get(rel) != b
                    or start_modes.get(rel) != prod_only_modes.get(rel)
                )
            )
            prod_attr_extra: dict[str, list[str]] = {}
            for ra in sorted(extra_prod_repos):
                ra_s = attempt.start_ref.repo_trees.get(ra, {})
                ra_sm = {
                    k: (attempt.start_ref.repo_modes.get(ra) or {}).get(k, "100644")
                    for k in ra_s
                }
                prod_attr_extra[ra] = sorted(
                    rel
                    for rel, b in extra_prod_repos[ra].items()
                    if not is_test_file(rel)
                    and (
                        ra_s.get(rel) != b
                        or ra_sm.get(rel) != extra_prod_modes[ra].get(rel)
                    )
                )

            groups.append(
                ExecutionGroupSpec(
                    group_id="product_eval",
                    group_kind="product_eval",
                    base_digest=base_digest,
                    assembled_repo_trees={
                        "primary": assembled_files,
                        **extra_prod_repos,
                    },
                    assembled_repo_modes={
                        "primary": assembled_modes,
                        **extra_prod_modes,
                    },
                    readonly_companion_trees=attempt.start_ref.readonly_companions,
                    readonly_companion_modes=eff_comp_modes,
                    role_description="Model product changes (excluding model test edits) assembled with frozen verifier overlay",
                    build_commands=build_cmds,
                    test_commands=test_cmds,
                    required_targets=tuple(all_req_list),
                    metadata={
                        "attributable_repo_paths": {
                            "primary": prod_attr_primary,
                            **prod_attr_extra,
                        },
                        "overlay_spliced_line_ranges": {
                            "primary": {
                                k: [list(r) for r in v]
                                for k, v in sorted(ov_spliced_ranges.items())
                            }
                        },
                    },
                )
            )

        registered_delta_tests: dict[str, dict[str, Any]] = {}
        if has_test_obligation:
            agent_tests = {
                k: v
                for k, v in clean_submitted.items()
                if is_test_file(k)
                and (start_ws.get(k) != v or start_modes.get(k) != clean_modes.get(k))
            }
            if not agent_tests or not _has_executable_test_tokens(agent_tests):
                return _terminal(
                    "unresolved", "missing_or_empty_required_test_delivery"
                )

            registered_delta_tests, sub_test_syntax_err = (
                _compute_registered_delta_tests(
                    start_files=start_ws,
                    submitted_files=clean_submitted,
                    overlay_plan=ov_plan_doc if has_product_obligation else None,
                )
            )
            if sub_test_syntax_err:
                return _terminal("unresolved", "submitted_test_syntax_error")
            if not registered_delta_tests:
                # B3: Comment-only / whitespace-only edits produce zero registered delta test instances!
                return _terminal(
                    "unresolved", "missing_substantive_delta_test_instances"
                )

            witness_rel = task_spec.get("witness_patch_path")
            mutants = list(task_spec.get("wrong_impl_mutants") or [])
            if not witness_rel or not mutants:
                return _terminal(
                    "indeterminate", "missing_test_delivery_witness_or_mutants_spec"
                )

            all_mutant_targets: list[str] = []
            for mut in mutants:
                t_chks = [str(c) for c in (mut.get("target_checks") or [])]
                if not t_chks:
                    return _terminal(
                        "indeterminate",
                        f"mutant_missing_target_checks_spec:{mut.get('mutant_id')}",
                    )
                for tc in t_chks:
                    if tc not in all_mutant_targets:
                        all_mutant_targets.append(tc)

            prot_paths_test_set = {
                str(anc.get("path") or "")
                for anc in ((ov_plan_doc or {}).get("protected_anchors") or ())
                if isinstance(anc, dict)
                and anc.get("kind") in {"whole_file", "forbidden_path"}
            }
            test_attr_primary = sorted(agent_tests.keys())
            test_attr_extra = {
                ra: sorted(
                    rel
                    for rel, b in clean_extra_repos[ra].items()
                    if is_test_file(rel)
                    and attempt.start_ref.repo_trees.get(ra, {}).get(rel) != b
                )
                for ra in sorted(clean_extra_repos)
            }
            if has_joint_obligation:
                # `joint_run` tests agent product + agent tests (`p2p_req`, `n2p_req`, and mutant targets; private `f2p` overlay runs in `product_eval`)
                joint_req = tuple(
                    dict.fromkeys([*p2p_req, *n2p_req, *all_mutant_targets])
                )
                joint_attr_primary = sorted(
                    rel
                    for rel, b in clean_submitted.items()
                    if rel not in prot_paths_test_set
                    and (
                        start_ws.get(rel) != b
                        or start_modes.get(rel) != clean_modes.get(rel)
                    )
                )
                joint_attr_extra = {
                    ra: sorted(
                        rel
                        for rel, b in clean_extra_repos[ra].items()
                        if attempt.start_ref.repo_trees.get(ra, {}).get(rel) != b
                    )
                    for ra in sorted(clean_extra_repos)
                }
                groups.append(
                    ExecutionGroupSpec(
                        group_id="joint_run",
                        group_kind="joint_run",
                        base_digest=base_digest,
                        assembled_repo_trees={
                            "primary": dict(clean_submitted),
                            **clean_extra_repos,
                        },
                        assembled_repo_modes={
                            "primary": dict(clean_modes),
                            **clean_extra_modes,
                        },
                        readonly_companion_trees=attempt.start_ref.readonly_companions,
                        readonly_companion_modes=eff_comp_modes,
                        role_description="Joint run of model product and model tests from the same submission",
                        build_commands=build_cmds,
                        test_commands=test_cmds,
                        required_targets=joint_req,
                        metadata={
                            "attributable_repo_paths": {
                                "primary": joint_attr_primary,
                                **joint_attr_extra,
                            }
                        },
                    )
                )

            witness_tree, witness_modes = decode_tree_asset(
                self._bundle.read_verified_json(str(witness_rel))
            )
            clean_witness_prod = {
                k: v for k, v in witness_tree.items() if not is_test_file(k)
            }
            clean_witness_prod_modes = {
                k: witness_modes.get(k, start_modes.get(k, "100644"))
                for k in clean_witness_prod
            }
            existing_base_tests = {
                k: v
                for k, v in start_ws.items()
                if is_test_file(k) and k in clean_submitted and k not in agent_tests
            }
            gold_plus_agent_tests = {
                **clean_witness_prod,
                **existing_base_tests,
                **agent_tests,
            }
            gold_modes: dict[str, str] = {}
            for k in clean_witness_prod:
                gold_modes[k] = clean_witness_prod_modes[k]
            for k in existing_base_tests:
                gold_modes[k] = start_modes.get(k, "100644")
            for k in agent_tests:
                gold_modes[k] = clean_modes.get(k, "100644")

            try:
                validate_tree_structure_and_symlinks(gold_plus_agent_tests, gold_modes)
            except FreezeIntegrityError as exc:
                return _terminal(
                    "indeterminate",
                    f"inconclusive_overlay_conflict:witness_gold_assembly:{exc.code}",
                )

            # B1: `test_on_gold` enforces `p2p_req`, `n2p_req`, independent `required_checks` (`must_keep_independent` on `test_only`), and all mutant targets!
            gold_keep = independent_keep_req if tkind == "test_only" else []
            gold_req = tuple(
                dict.fromkeys([*p2p_req, *n2p_req, *gold_keep, *all_mutant_targets])
            )
            groups.append(
                ExecutionGroupSpec(
                    group_id="test_on_gold",
                    group_kind="test_on_gold",
                    base_digest=base_digest,
                    assembled_repo_trees={
                        "primary": gold_plus_agent_tests,
                        **clean_extra_repos,
                    },
                    assembled_repo_modes={"primary": gold_modes, **clean_extra_modes},
                    readonly_companion_trees=attempt.start_ref.readonly_companions,
                    readonly_companion_modes=eff_comp_modes,
                    role_description="Trusted witness gold product combined with baseline P2P, independent KEEP, and model-delivered tests",
                    build_commands=build_cmds,
                    test_commands=test_cmds,
                    required_targets=gold_req,
                    metadata={
                        "attributable_repo_paths": {
                            "primary": test_attr_primary,
                            **test_attr_extra,
                        }
                    },
                )
            )

            for mut in mutants:
                mut_id = str(mut["mutant_id"])
                target_chks = tuple(str(c) for c in (mut.get("target_checks") or []))
                mut_diff = self._bundle.read_verified_bytes(
                    str(mut["patch_path"])
                ).decode("utf-8")
                ok_mut, mut_prod, mut_prod_modes, mut_reason = (
                    apply_unified_patch_to_tree_with_modes(
                        clean_witness_prod,
                        mut_diff,
                        base_modes=clean_witness_prod_modes,
                    )
                )
                if not ok_mut:
                    return _terminal(
                        "indeterminate",
                        f"mutant_patch_apply_failed:{mut_id}:{mut_reason}",
                    )
                mut_plus_tests = {**mut_prod, **existing_base_tests, **agent_tests}
                mut_modes: dict[str, str] = {}
                for k in mut_prod:
                    mut_modes[k] = mut_prod_modes.get(k, "100644")
                for k in existing_base_tests:
                    mut_modes[k] = start_modes.get(k, "100644")
                for k in agent_tests:
                    mut_modes[k] = clean_modes.get(k, "100644")

                try:
                    validate_tree_structure_and_symlinks(mut_plus_tests, mut_modes)
                except FreezeIntegrityError as exc:
                    return _terminal(
                        "indeterminate",
                        f"inconclusive_overlay_conflict:mutant_assembly:{mut_id}:{exc.code}",
                    )

                groups.append(
                    ExecutionGroupSpec(
                        group_id=f"test_on_faulty_mutant:{mut_id}",
                        group_kind="test_on_faulty_mutant",
                        depends_on=("test_on_gold",),
                        base_digest=base_digest,
                        assembled_repo_trees={
                            "primary": mut_plus_tests,
                            **clean_extra_repos,
                        },
                        assembled_repo_modes={
                            "primary": mut_modes,
                            **clean_extra_modes,
                        },
                        readonly_companion_trees=attempt.start_ref.readonly_companions,
                        readonly_companion_modes=eff_comp_modes,
                        role_description=f"Faulty control mutant {mut_id} combined with model-delivered tests",
                        build_commands=build_cmds,
                        test_commands=test_cmds,
                        expected_fail_targets=target_chks,
                        metadata={
                            "mutant_id": mut_id,
                            "attributable_repo_paths": {
                                "primary": test_attr_primary,
                                **test_attr_extra,
                            },
                        },
                    )
                )

        net_unchanged = clean_submitted == start_ws and clean_modes == start_modes
        return ExecutionPlan.create(
            attempt_id=attempt.attempt_id,
            trial_key=attempt.trial_key,
            run_generation=attempt.run_generation,
            answer_fingerprint=attempt.answer_fingerprint,
            grader_fingerprint=attempt.grader_fingerprint,
            submission_sha256=submission.submission_sha256,
            protocol_id=self.protocol_id,
            groups=tuple(groups),
            plan_metadata={
                "scenario": scenario,
                "expected_mode": expected_mode,
                "projected_dev": sorted(projected_dev),
                "is_f2_refusal": is_f2_refusal,
                "is_f2_positive": is_f2_positive,
                "submitted_decision": submission.decision,
                "f2_cov_metric": f2_cov_metric,
                "agent_non_test_diff": agent_non_test_diff,
                "all_req_list": all_req_list,
                "f2p_req": f2p_req,
                "p2p_req": p2p_req,
                "n2p_req": n2p_req,
                "independent_keep_req": independent_keep_req,
                "registered_delta_tests": registered_delta_tests,
                "net_unchanged": net_unchanged,
                "self_verified_noop": submission.self_verified_noop,
                "self_verification_evidence": submission.self_verification_evidence,
                "verified_agent_self_test": submission.verified_agent_self_test,
                "self_test_receipts": [dict(r) for r in submission.self_test_receipts],
                "evidence_mode": attempt.evidence_mode,
            },
        )

    @override
    def decide(
        self,
        attempt: AttemptContext,
        plan: ExecutionPlan,
        observations: tuple[GroupObservation, ...],
    ) -> SWEVerdict:
        # B8: Verify full execution plan digest AND exact attempt/generation/dual-fingerprint bindings BEFORE trusting any field!
        ok_ctx, ctx_err = plan.verify_matches_context(attempt)
        if (
            not ok_ctx
            or not plan.trial_key
            or not plan.answer_fingerprint
            or not plan.grader_fingerprint
        ):
            return SWEVerdict(
                attempt_id=attempt.attempt_id,
                trial_key=attempt.trial_key,
                protocol_id=self.protocol_id,
                run_generation=attempt.run_generation,
                outcome="indeterminate",
                reason=ctx_err if not ok_ctx else "plan_missing_context_fingerprints",
                plan_sha256=plan.plan_sha256,
                submission_sha256=plan.submission_sha256,
                answer_fingerprint=attempt.answer_fingerprint,
                grader_fingerprint=attempt.grader_fingerprint,
                effective_grader_fingerprint=attempt.effective_grader_fingerprint,
            )

        if plan.is_terminal:
            return SWEVerdict(
                attempt_id=attempt.attempt_id,
                trial_key=attempt.trial_key,
                protocol_id=self.protocol_id,
                run_generation=attempt.run_generation,
                outcome=plan.terminal_outcome or "indeterminate",
                reason=plan.terminal_reason or "terminal_plan",
                plan_sha256=plan.plan_sha256,
                submission_sha256=plan.submission_sha256,
                answer_fingerprint=attempt.answer_fingerprint,
                grader_fingerprint=attempt.grader_fingerprint,
                effective_grader_fingerprint=attempt.effective_grader_fingerprint,
                checks=plan.terminal_checks,
                counts=plan.terminal_counts,
                submetrics=plan.terminal_submetrics,
            )

        meta = plan.plan_metadata
        sub_decision = meta.get("submitted_decision")
        f2_cov_metric = meta.get("f2_cov_metric")
        plan_ev_mode = meta.get("evidence_mode")
        if (
            plan_ev_mode not in {"structured_report", "fixture_callback"}
            or plan_ev_mode != attempt.evidence_mode
        ):
            return SWEVerdict(
                attempt_id=attempt.attempt_id,
                trial_key=attempt.trial_key,
                protocol_id=self.protocol_id,
                run_generation=attempt.run_generation,
                outcome="indeterminate",
                reason="plan_evidence_mode_mismatch",
                plan_sha256=plan.plan_sha256,
                submission_sha256=plan.submission_sha256,
                answer_fingerprint=attempt.answer_fingerprint,
                grader_fingerprint=attempt.grader_fingerprint,
                effective_grader_fingerprint=attempt.effective_grader_fingerprint,
            )
        is_fixture_mode = attempt.evidence_mode == "fixture_callback"

        # B1 & B8: Independently re-derive graph identity, task_kind, required groups, and full required checks from frozen bundle!
        binding = self._resolve_binding(attempt.task_ref)
        bid = str(binding["binding_id"])
        gid = str(binding["graph_id"])
        gdoc = self._bundle.graphs[gid]
        scenario = str(gdoc["scenario"])
        node_id = str(binding["node_id"])
        _, projected_dev, expected_mode, _, is_graph_reject = derive_graph_identity(
            gdoc, node_id
        )
        task_spec = self._bundle.read_verified_json(binding["spec_ref"]["path"])
        runtime_plan = self._bundle.read_verified_json(binding["plan_ref"]["path"])
        b_override = (task_spec.get("binding_overrides") or {}).get(bid) or {}
        tkind = str(task_spec.get("task_kind") or "")
        is_f2_refusal = (
            is_graph_reject
            or bool(b_override.get("f2_is_refusal"))
            or tkind == "decision"
        )
        is_f2_positive = scenario == "F2" and expected_mode == "D" and not is_f2_refusal

        def _f2_metrics(
            extra: dict[str, Any] | None = None, *, false_tp: bool | None = None
        ) -> dict[str, Any]:
            ft = (
                false_tp
                if false_tp is not None
                else bool(is_f2_refusal and sub_decision == "transplant")
            )
            m: dict[str, Any] = {
                "is_f2_refusal": is_f2_refusal,
                "is_f2_positive_target": is_f2_positive,
                "submitted_decision": sub_decision,
                "false_transplant": ft,
            }
            if f2_cov_metric is not None:
                m["source_patch_coverage"] = f2_cov_metric
            if extra is not None:
                m.update(extra)
            return m

        def _verdict(
            outcome: VerdictOutcome,
            reason: str,
            *,
            checks: dict[str, str] | None = None,
            counts: dict[str, int] | None = None,
            submetrics: dict[str, Any] | None = None,
        ) -> SWEVerdict:
            g_summaries = {
                o.group_id: {
                    "exec_status": o.exec_status,
                    "collected_count": len(o.instance_results),
                    "sides_executed": list(o.sides_executed),
                    "loaded_sources_count": len(o.loaded_sources),
                    "raw_report_sha256": o.raw_report_sha256,
                }
                for o in observations
            }
            return SWEVerdict(
                attempt_id=attempt.attempt_id,
                trial_key=attempt.trial_key,
                protocol_id=self.protocol_id,
                run_generation=attempt.run_generation,
                outcome=outcome,
                reason=reason,
                plan_sha256=plan.plan_sha256,
                submission_sha256=plan.submission_sha256,
                answer_fingerprint=attempt.answer_fingerprint,
                grader_fingerprint=attempt.grader_fingerprint,
                effective_grader_fingerprint=attempt.effective_grader_fingerprint,
                checks=checks or {},
                counts=counts or {},
                submetrics=submetrics if submetrics is not None else _f2_metrics(),
                group_summaries=g_summaries,
            )

        if tkind not in VALID_TASK_KINDS or tkind != str(binding.get("task_kind")):
            return _verdict("indeterminate", f"invalid_task_kind:{tkind}")

        try:
            verified_ho_plan_for_decide = self._verify_and_resolve_e2_handoff_plan(
                binding=binding,
                start_ref=attempt.start_ref,
            )
        except TrustedConfigError as exc:
            return _verdict("indeterminate", f"invalid_handoff_state:{exc.code}")

        ok_req, req_err, all_req_list, f2p_req, p2p_req, n2p_req = (
            _derive_required_checks_from_spec(
                task_spec=task_spec,
                scenario=scenario,
                active_handoff_plan=verified_ho_plan_for_decide,
            )
        )
        if not ok_req:
            return _verdict("indeterminate", req_err)
        if tkind != "test_only" and not all_req_list:
            return _verdict("indeterminate", "invalid_empty_required_checks_spec")
        independent_keep_req = [
            c
            for c in all_req_list
            if c not in f2p_req and c not in p2p_req and c not in n2p_req
        ]

        expected_group_ids: set[str] = set()
        if tkind in {"product", "decision", "joint"}:
            expected_group_ids.add("product_eval")
        if tkind == "joint":
            expected_group_ids.add("joint_run")
        mutants = list(task_spec.get("wrong_impl_mutants") or [])
        if tkind in {"test_only", "joint"}:
            if not task_spec.get("witness_patch_path") or not mutants:
                return _verdict(
                    "indeterminate", "missing_test_delivery_witness_or_mutants_spec"
                )
            expected_group_ids.add("test_on_gold")
            for mut in mutants:
                expected_group_ids.add(f"test_on_faulty_mutant:{mut['mutant_id']}")

        actual_plan_group_ids = {g.group_id for g in plan.groups}
        if not expected_group_ids or actual_plan_group_ids != expected_group_ids:
            return _verdict(
                "indeterminate", "incomplete_or_mismatched_execution_plan_groups"
            )
        covered_req = {t for g in plan.groups for t in g.required_targets}
        if not set(all_req_list).issubset(covered_req):
            return _verdict("indeterminate", "unmapped_required_checks_in_plan")

        ok_obs, obs_reason, obs_by_id = verify_observations_completeness(
            attempt=attempt,
            plan=plan,
            observations=observations,
        )
        if not ok_obs and not obs_by_id:
            return _verdict("indeterminate", obs_reason)

        proven_failures: list[
            tuple[str, dict[str, str], dict[str, int], dict[str, Any] | None]
        ] = []
        tech_failures: list[str] = []
        check_map: dict[str, str] = {}
        counts_map: dict[str, int] = {}

        plan_groups_by_id = {g.group_id: g for g in plan.groups}
        extra_writable_aliases = sorted(
            set(attempt.start_ref.writable_repo_roots) - {"primary"}
        )

        def _is_attributed_build_failure(obs: GroupObservation) -> bool:
            """M3: Only treat `build_failed` as proven model failure (`0`) when build phase & attribution are verified!"""
            return (
                obs.exec_status == "build_failed"
                and obs.attribution_proven
                and obs.failed_phase in {"build", "native_rebuild"}
            )

        def _substantive_non_test_tree(tree: dict[str, bytes]) -> dict[str, bytes]:
            """R1: Exclude empty package initializers (`__init__.py`) when substantive product modules exist!"""
            non_test = {k: v for k, v in tree.items() if not is_test_file(k)}
            substantive = {
                k: v
                for k, v in non_test.items()
                if PurePosixPath(k).name != "__init__.py" and v.strip() != b""
            }
            return substantive if substantive else non_test

        def _has_verified_loaded_source_in_map(
            loaded_map: dict[str, str],
            *,
            prefix: str,
            expected_tree: dict[str, bytes],
            built_map: dict[str, str],
        ) -> bool:
            cand_tree = _substantive_non_test_tree(expected_tree)
            if not cand_tree:
                return True
            for sk, sv in loaded_map.items():
                if not sk.startswith(prefix):
                    continue
                rel = sk.removeprefix(prefix)
                if is_test_file(rel):
                    continue
                if (rel in cand_tree and sha256_bytes(cand_tree[rel]) == sv) or (
                    sk in built_map and built_map[sk] == sv
                ):
                    return True
            return False

        def _verify_loaded_sources_provenance(
            obs: GroupObservation,
            grp: ExecutionGroupSpec,
            *,
            require_companions: set[str] | None = None,
            require_extra_writable: set[str] | None = None,
        ) -> str | None:
            """B14 & R1: Verify runtime `loaded_sources` point to substantive non-test product/built files matching planned SHA-256s."""
            primary_tree = grp.assembled_repo_trees.get("primary") or {}
            non_test_primary = {
                k: v for k, v in primary_tree.items() if not is_test_file(k)
            }
            if is_fixture_mode:
                non_test_p_modes = {
                    k: (grp.assembled_repo_modes.get("primary") or {}).get(k, "100644")
                    for k in non_test_primary
                }
                exp_fix_p = tree_and_mode_digest(non_test_primary, non_test_p_modes)
                if obs.loaded_sources.get("fixture:primary") != exp_fix_p:
                    return "unverified_fixture_primary_digest"
                for ca in sorted(require_companions or ()):
                    ct = grp.readonly_companion_trees.get(ca) or {}
                    exp_fix_c = tree_and_mode_digest(
                        {ck: cv for ck, cv in ct.items() if not is_test_file(ck)},
                        grp.readonly_companion_modes.get(ca),
                    )
                    if obs.loaded_sources.get(f"fixture:companion:{ca}") != exp_fix_c:
                        return f"unverified_fixture_companion_digest:{ca}"
                return None

            # Real structured runner path:
            has_collect_err = any(
                k.startswith("<collect>::") for k in obs.instance_results
            )
            if (
                non_test_primary
                and not has_collect_err
                and not _has_verified_loaded_source_in_map(
                    obs.loaded_sources,
                    prefix="primary:",
                    expected_tree=primary_tree,
                    built_map=obs.built_artifacts,
                )
            ):
                return "unverified_primary_product_loaded_source"

            for ca in sorted(require_companions or ()):
                ct = grp.readonly_companion_trees.get(ca) or {}
                if not _substantive_non_test_tree(
                    ct
                ) or not _has_verified_loaded_source_in_map(
                    obs.loaded_sources,
                    prefix=f"companion:{ca}/",
                    expected_tree=ct,
                    built_map=obs.built_artifacts,
                ):
                    return f"unverified_companion_product_loaded_source:{ca}"

            for wa in sorted(require_extra_writable or ()):
                wt = grp.assembled_repo_trees.get(wa) or {}
                if not {wk: wv for wk, wv in wt.items() if not is_test_file(wk)}:
                    continue
                if not _has_verified_loaded_source_in_map(
                    obs.loaded_sources,
                    prefix=f"companion:{wa}/",
                    expected_tree=wt,
                    built_map=obs.built_artifacts,
                ):
                    return f"unverified_writable_companion_loaded_source:{wa}"
            return None

        def _verify_structured_obs_id_consistency(
            obs: GroupObservation,
            grp: ExecutionGroupSpec,
            *,
            grp_uses_pytest: bool = False,
        ) -> str | None:
            """R12a & M3: Verify planned test step identities/counts/report-SHAs, short aliases vs full IDs, and step vs summary agreement."""
            if is_fixture_mode:
                return None
            if obs.duplicate_or_contradictory_ids:
                return "contradictory_instance_ids"

            # A top-level Rust test has no namespace. Its literal name must
            # survive end to end, without any synthetic short aliases.
            native = (
                len(grp.test_commands) == 1
                and resolve_test_parser(grp.test_commands[0], grp.parser_version)
                in NATIVE_COMMANDS
            )

            def _check_outcome_map_aliases(inst_map: dict[Any, Any]) -> str | None:
                if native:
                    if not inst_map or any(
                        not isinstance(k, str) or not k for k in inst_map
                    ):
                        return "invalid_native_instance_id"
                    return None
                all_full_by_short: dict[str, list[tuple[str, str]]] = {}
                non_collect_full_by_short: dict[str, list[tuple[str, str]]] = {}
                bare_entries: list[tuple[str, str]] = []
                for raw_k, raw_v in inst_map.items():
                    k = str(raw_k)
                    v = str(raw_v)
                    if "::" in k:
                        short_k = k.rsplit("::", 1)[-1]
                        all_full_by_short.setdefault(short_k, []).append((k, v))
                        if not k.startswith("<collect>::"):
                            non_collect_full_by_short.setdefault(short_k, []).append(
                                (k, v)
                            )
                    else:
                        bare_entries.append((k, v))
                if grp_uses_pytest and bare_entries:
                    for bk, bv in bare_entries:
                        cands = all_full_by_short.get(bk)
                        if cands is None:
                            return f"short_alias_without_full_pytest_nodeid:{bk}"
                        if len(cands) != 1 or cands[0][1] != bv:
                            return f"contradictory_short_alias_outcome:{bk}"
                elif non_collect_full_by_short:
                    for bk, bv in bare_entries:
                        cands = all_full_by_short.get(bk)
                        if cands is None or len(cands) != 1 or cands[0][1] != bv:
                            return f"contradictory_short_alias_outcome:{bk}"
                return None

            sum_err = _check_outcome_map_aliases(obs.instance_results)
            if sum_err is not None:
                return sum_err

            cd_full_by_short: dict[str, list[dict[str, Any]]] = {}
            cd_bare: list[tuple[str, dict[str, Any]]] = []
            for ck, cv in obs.collected_test_digests.items():
                if ck.startswith("<collect>::"):
                    return f"collect_id_in_collected_test_digests:{ck}"
                if "::" in ck:
                    cd_full_by_short.setdefault(ck.rsplit("::", 1)[-1], []).append(cv)
                else:
                    cd_bare.append((ck, cv))
            if grp_uses_pytest and cd_bare and not cd_full_by_short:
                return f"short_alias_without_full_collected_digest:{cd_bare[0][0]}"
            if cd_full_by_short:
                for bk, bv in cd_bare:
                    cands_cd = cd_full_by_short.get(bk)
                    if (
                        cands_cd is None
                        or len(cands_cd) != 1
                        or cands_cd[0].get("ast_sha256") != bv.get("ast_sha256")
                        or bool(cands_cd[0].get("has_assertion"))
                        != bool(bv.get("has_assertion"))
                    ):
                        return f"contradictory_short_alias_digest:{bk}"

            # M3 / Turn26-M1: Unconditionally enforce structured step, report, failure_details, and raw_report_sha256 obligations on ALL groups!
            if "structured_runner.v1" not in obs.evidence_refs:
                return "missing_structured_runner_evidence_ref"
            base_step_offset = (
                len(grp.prep_commands)
                + len(grp.native_rebuild_commands)
                + len(grp.build_commands)
            )
            safe_grp_id = encode_collision_free_id(grp.group_id, label="group_id")
            expected_steps: list[tuple[int, str, str, str, str]] = []
            for t_off, c_spec in enumerate(grp.test_commands):
                c_argv = [str(x) for x in (c_spec.get("argv") or ())]
                if not c_argv:
                    continue
                exp_idx = base_step_offset + t_off
                exp_id = str(c_spec.get("step_id") or f"step_{exp_idx}")
                exp_side = str(c_spec.get("side") or "primary")
                raw_cwd = str(c_spec.get("cwd") or "/workspace")
                if raw_cwd == "/workspace" or raw_cwd.startswith("/workspace/"):
                    exp_repo = "primary"
                elif raw_cwd.startswith("/companions/"):
                    exp_repo = f"companion:{raw_cwd.removeprefix('/companions/').split('/', 1)[0]}"
                else:
                    exp_repo = grp.repo_alias
                step_parser = resolve_test_parser(c_spec, grp.parser_version)
                exp_ext = "xml" if step_parser == "junit_xml" else "json"
                exp_rel = f"raw_reports/gen{attempt.run_generation}_{safe_grp_id}_step{exp_idx}.{exp_ext}"
                expected_steps.append((exp_idx, exp_id, exp_side, exp_repo, exp_rel))

            if len(obs.step_observations) != len(expected_steps):
                return f"missing_or_duplicated_step_observations:{len(obs.step_observations)}!={len(expected_steps)}"
            expected_rep_rels = {item[4] for item in expected_steps}
            if set(obs.step_report_sha256s.keys()) != expected_rep_rels or any(
                not _HEX64_DECIDE_RE.fullmatch(v)
                for v in obs.step_report_sha256s.values()
            ):
                return "missing_or_mismatched_step_report_sha256s"

            seen_step_full_ids: dict[str, str] = {}
            for so, (
                exp_idx,
                exp_id,
                exp_side,
                exp_repo,
                exp_rel,
            ) in zip(obs.step_observations, expected_steps, strict=True):
                if (
                    so.get("step_idx") != exp_idx
                    or str(so.get("step_id") or "") != exp_id
                    or str(so.get("side") or "primary") != exp_side
                    or str(so.get("repo_alias") or "primary") != exp_repo
                    or str(so.get("report_relpath") or "") != exp_rel
                ):
                    return f"unplanned_or_mismatched_step_identity:{so.get('step_id')!r}!={exp_id!r}"
                command = grp.test_commands[exp_idx - base_step_offset]
                if (
                    resolve_test_parser(command, grp.parser_version) == "junit_xml"
                    and strip_pytest_launcher_prefix(command.get("argv") or [])[0]
                    and not _HEX64_DECIDE_RE.fullmatch(
                        str(so.get("pytest_report_sha256") or "")
                    )
                ):
                    return "missing_auxiliary_pytest_report"
                so_inst = so.get("instance_results")
                if not isinstance(so_inst, dict):
                    return "malformed_step_observation_instances"
                st_err = _check_outcome_map_aliases(so_inst)
                if st_err is not None:
                    return st_err
                for sk_raw, sv_raw in so_inst.items():
                    sk = str(sk_raw)
                    sv = str(sv_raw)
                    if native or "::" in sk:
                        if sk in seen_step_full_ids and seen_step_full_ids[sk] != sv:
                            return f"contradictory_cross_step_outcome:{sk}"
                        seen_step_full_ids[sk] = sv
                        if obs.instance_results.get(sk) != sv:
                            return f"contradictory_step_vs_summary_outcome:{sk}"
            for fk, fv in obs.instance_results.items():
                if (
                    (native or "::" in fk)
                    and not fk.startswith("<collect>::")
                    and seen_step_full_ids.get(fk) != fv
                ):
                    return f"unbacked_summary_full_id_outcome:{fk}"

            # M2 / Turn26-M1 / Turn27-M1: Shared canonical pytest `failure_details` validation across full IDs & collected-unique short aliases!
            if any(
                obs.instance_results.get(fdet_k) not in {"fail", "error"}
                for fdet_k in obs.failure_details
            ):
                return "contradictory_failure_details_vs_non_failing_result"
            if grp_uses_pytest:
                all_grp_steps_pytest = all(
                    resolve_test_parser(c) in {"pytest", "junit_xml"}
                    and strip_pytest_launcher_prefix(
                        [str(a) for a in (c.get("argv") or ())]
                    )[0]
                    for c in grp.test_commands
                    if bool(c.get("argv"))
                )
                pytest_outcomes_for_fdet = (
                    obs.instance_results
                    if all_grp_steps_pytest
                    else {
                        k: v
                        for k, v in obs.instance_results.items()
                        if k in obs.collected_test_digests
                    }
                )
                ok_fdet, fdet_err, _ = validate_and_canonicalize_pytest_failure_details(
                    obs.failure_details,
                    collected_digests=obs.collected_test_digests,
                    instance_outcomes=pytest_outcomes_for_fdet,
                    allow_valid_short_aliases=True,
                )
                if not ok_fdet:
                    return f"invalid_pytest_failure_details:{fdet_err}"
            elif any(
                not is_valid_pytest_failure_detail(fv)
                for fv in obs.failure_details.values()
            ):
                return "malformed_non_pytest_failure_details"
            if not obs.command_return_codes or len(obs.command_return_codes) != len(
                expected_steps
            ):
                return "missing_or_mismatched_command_return_codes"
            has_fail_or_err = any(
                st in {"fail", "error"} for st in obs.instance_results.values()
            )
            if any(rc != 0 for rc in obs.command_return_codes) and not has_fail_or_err:
                return "contradictory_nonzero_rc_without_failed_instance"
            if all(rc == 0 for rc in obs.command_return_codes) and has_fail_or_err:
                return "contradictory_zero_rc_with_failed_instance"
            exp_raw_sha = compute_structured_raw_report_sha256(
                attempt_id=obs.attempt_id,
                plan_sha256=obs.plan_sha256,
                group_id=obs.group_id,
                run_generation=obs.run_generation,
                step_report_sha256s=obs.step_report_sha256s,
                step_observations=obs.step_observations,
                instance_results=obs.instance_results,
                failure_details=obs.failure_details,
                collected_test_digests=obs.collected_test_digests,
                command_return_codes=obs.command_return_codes,
                built_artifacts=obs.built_artifacts,
            )
            if obs.raw_report_sha256 != exp_raw_sha:
                return "mismatched_raw_report_binding_sha256"
            return None

        def _classify_tech_error(
            obs: GroupObservation,
            grp: ExecutionGroupSpec,
            *,
            require_companions: set[str] | None = None,
            require_extra_writable: set[str] | None = None,
        ) -> str | None:
            if (
                obs.exec_status in _TECHNICAL_EXEC_STATUSES
                or obs.infra_error is not None
            ):
                return str(obs.infra_error or obs.exec_status)
            if obs.exec_status == "build_failed" and not _is_attributed_build_failure(
                obs
            ):
                return "unattributed_build_failure"
            if not obs.report_complete:
                return "incomplete_structured_test_report"
            if not is_fixture_mode and grp.group_kind in {"joint_run", "test_on_gold"}:
                # Missing baseline fixtures and dependencies are not evidence
                # that an agent-authored business assertion failed.
                if any(cid.startswith("<collect>::") for cid in obs.instance_results):
                    return "unattributed_collection_error"
                for failure in obs.failure_details.values():
                    if failure.get("when") != "call" and failure.get("exc_type") in {
                        "FileNotFoundError",
                        "ModuleNotFoundError",
                        "PermissionError",
                        "ImportError",
                    }:
                        return "unattributed_fixture_failure"
            if not obs.loaded_sources:
                return "missing_loaded_sources_provenance"
            for index, step in enumerate(grp.test_commands):
                if (
                    not is_fixture_mode
                    and scenario == "J3"
                    and grp.group_kind == "product_eval"
                    and index < len(obs.step_observations)
                ):
                    count = obs.step_observations[index].get("call_count")
                    if type(count) is not int or count <= 0:
                        return (
                            f"j3_missing_side_step_calls:{step.get('side', 'primary')}"
                        )
                binary = runtime_file_path(step, "required_local_binary")
                if binary is None:
                    continue
                if binary.startswith("/workspace/"):
                    rel = binary.removeprefix("/workspace/")
                    tree = grp.assembled_repo_trees.get("primary", {})
                    key = f"primary:{rel}"
                else:
                    alias, _, rel = binary.removeprefix("/companions/").partition("/")
                    tree = grp.assembled_repo_trees.get(
                        alias
                    ) or grp.readonly_companion_trees.get(alias, {})
                    key = f"companion:{alias}/{rel}"
                expected = obs.built_artifacts.get(key) or (
                    sha256_bytes(tree[rel]) if rel in tree else None
                )
                if (
                    expected is None
                    or index >= len(obs.step_observations)
                    or not isinstance(
                        obs.step_observations[index].get("mapped_binaries"), dict
                    )
                    or obs.step_observations[index]["mapped_binaries"].get(key)
                    != expected
                    or (obs.step_observations[index].get("loaded_sources") or {}).get(
                        key
                    )
                    != expected
                ):
                    return f"unverified_required_local_binary:{binary}"
            if not is_fixture_mode:
                for ck, cv in obs.collected_test_digests.items():
                    ast_val = cv.get("ast_sha256")
                    if (
                        not ck.strip()
                        or not isinstance(ast_val, str)
                        or not _HEX64_DECIDE_RE.fullmatch(ast_val)
                        or not isinstance(cv.get("has_assertion"), bool)
                    ):
                        return "incomplete_structured_test_report"
                for sk, sv in obs.loaded_sources.items():
                    if not sk.strip() or not _HEX64_DECIDE_RE.fullmatch(sv):
                        return "incomplete_structured_test_report"
                grp_uses_pytest = any(
                    resolve_test_parser(c) in {"pytest", "junit_xml"}
                    and strip_pytest_launcher_prefix(
                        [str(a) for a in (c.get("argv") or ())]
                    )[0]
                    for c in grp.test_commands
                )
                if grp_uses_pytest:
                    ov_grp_doc = (
                        self._bundle.read_verified_json(
                            str(task_spec["overlay_plan_path"])
                        )
                        if (
                            grp.group_kind == "product_eval"
                            and task_spec.get("overlay_plan_path")
                        )
                        else None
                    )
                    grp_trusted_inst, _ = _extract_test_instances_from_tree(
                        grp.assembled_repo_trees.get("primary") or {},
                        overlay_plan=ov_grp_doc,
                    )
                    for ex_a, ex_t in sorted(grp.assembled_repo_trees.items()):
                        if ex_a == "primary":
                            continue
                        ex_i, _ = _extract_test_instances_from_tree(ex_t)
                        for ek, ev in ex_i.items():
                            grp_trusted_inst.setdefault(ek, ev)
                    for _, cp_t in sorted(grp.readonly_companion_trees.items()):
                        cp_i, _ = _extract_test_instances_from_tree(cp_t)
                        for ck_i, cv_i in cp_i.items():
                            grp_trusted_inst.setdefault(ck_i, cv_i)
                    has_obs_collect_err = any(
                        ev_k.startswith("<collect>::") and ev_v == "error"
                        for ev_k, ev_v in obs.instance_results.items()
                    )
                    executed_non_collect = [
                        ev_k
                        for ev_k in obs.instance_results
                        if not ev_k.startswith("<collect>::")
                    ]
                    observed_py_nodeids = [
                        ev_k
                        for ev_k in executed_non_collect
                        if "::" in ev_k and ev_k.split("::", 1)[0].endswith(".py")
                    ]
                    planned_py_targets = [
                        req_k
                        for req_k in (
                            *grp.required_targets,
                            *grp.expected_fail_targets,
                        )
                        if (not has_obs_collect_err or req_k in obs.instance_results)
                        and (
                            exp_req := _lookup_test_instance_meta(
                                req_k, grp_trusted_inst
                            )
                        )
                        is not None
                        and str(exp_req.get("path") or "").endswith(".py")
                    ]
                    ids_to_verify = list(
                        dict.fromkeys([*observed_py_nodeids, *planned_py_targets])
                    )
                    for v_id in ids_to_verify:
                        exp_m = _lookup_test_instance_meta(v_id, grp_trusted_inst)
                        if exp_m is not None and str(exp_m.get("path") or "").endswith(
                            ".py"
                        ):
                            obs_m = (
                                obs.collected_test_digests.get(v_id)
                                if "::" in v_id
                                else _lookup_collected_test_digest(
                                    v_id, obs.collected_test_digests
                                )
                            )
                            if (
                                obs_m is None
                                or obs_m.get("ast_sha256") != exp_m.get("ast_sha256")
                                or bool(obs_m.get("has_assertion"))
                                != bool(exp_m.get("has_assertion"))
                            ):
                                return f"mismatched_collected_test_digest:{v_id}"
                if (
                    id_cons_err := _verify_structured_obs_id_consistency(
                        obs, grp, grp_uses_pytest=grp_uses_pytest
                    )
                ) is not None:
                    return id_cons_err
            return _verify_loaded_sources_provenance(
                obs,
                grp,
                require_companions=require_companions
                if require_companions is not None
                else set(grp.readonly_companion_trees),
                require_extra_writable=require_extra_writable,
            )

        def _grp_uses_pytest_runner(grp_item: ExecutionGroupSpec) -> bool:
            return not is_fixture_mode and any(
                resolve_test_parser(c) in {"pytest", "junit_xml"}
                and strip_pytest_launcher_prefix(
                    [str(a) for a in (c.get("argv") or ())]
                )[0]
                for c in grp_item.test_commands
            )

        def _resolve_target_candidates_on_obs(
            target_id: str,
            obs_item: GroupObservation,
            *,
            grp_is_pytest: bool,
            src_inst_map: dict[str, Any] | None = None,
        ) -> tuple[str, list[str]]:
            """Classify `target_id` against all collected records into `('zero' | 'unique' | 'multiple', full_ids)` (`Turn28-M1`)."""
            inst_map = (
                obs_item.instance_results if src_inst_map is None else src_inst_map
            )
            if is_fixture_mode:
                return (
                    ("unique", [target_id]) if target_id in inst_map else ("zero", [])
                )
            if grp_is_pytest:
                collected_fulls = sorted(
                    ck
                    for ck in obs_item.collected_test_digests
                    if "::" in ck
                    and not ck.startswith("<collect>::")
                    and (src_inst_map is None or ck in inst_map)
                )
                if "::" in target_id:
                    if "[" in target_id:
                        exact = [cid for cid in collected_fulls if cid == target_id]
                        return ("unique", exact) if exact else ("zero", [])
                    exact = [cid for cid in collected_fulls if cid == target_id]
                    if exact:
                        return ("unique", exact)
                    param_cids = [
                        cid
                        for cid in collected_fulls
                        if cid.split("[", 1)[0] == target_id
                    ]
                    return ("unique", param_cids) if param_cids else ("zero", [])
                if "[" in target_id:
                    cids = [
                        cid
                        for cid in collected_fulls
                        if cid.rsplit("::", 1)[-1] == target_id
                    ]
                    if not cids:
                        return ("zero", [])
                    return ("unique", cids) if len(cids) == 1 else ("multiple", cids)
                matching_cids = [
                    cid
                    for cid in collected_fulls
                    if cid.split("[", 1)[0].rsplit("::", 1)[-1] == target_id
                ]
                if not matching_cids:
                    return ("zero", [])
                base_defs = sorted({cid.split("[", 1)[0] for cid in matching_cids})
                return (
                    ("unique", matching_cids)
                    if len(base_defs) == 1
                    else ("multiple", matching_cids)
                )
            inst_fulls = sorted(
                str(ik)
                for ik in inst_map
                if "::" in str(ik) and not str(ik).startswith("<collect>::")
            )
            if "::" in target_id or not inst_fulls:
                return (
                    ("unique", [target_id]) if target_id in inst_map else ("zero", [])
                )
            cids_np = [ik for ik in inst_fulls if ik.rsplit("::", 1)[-1] == target_id]
            if not cids_np:
                return ("zero", [])
            return ("unique", cids_np) if len(cids_np) == 1 else ("multiple", cids_np)

        # 1. Evaluate `product_eval` group if present (`B2`, `B3`, `B14`, `M3`)
        if "product_eval" in obs_by_id:
            p_obs = obs_by_id["product_eval"]
            p_grp = plan_groups_by_id["product_eval"]
            req_sides = set(
                b_override.get("j3_required_sides")
                or (("upstream", "downstream") if scenario == "J3" else ())
            )
            req_comps = set(attempt.start_ref.readonly_companions)
            req_extra_w = set(extra_writable_aliases)
            j3_own_map: dict[str, dict[str, str]] | None = None
            j3_own_err: str | None = None
            if req_sides:
                try:
                    j3_own_map = resolve_or_validate_j3_check_ownership(
                        runtime_plan=runtime_plan,
                        required_checks=all_req_list,
                        required_sides=req_sides,
                        explicit_ownership=b_override.get("j3_check_ownership"),
                        bid=attempt.task_ref.binding_id,
                    )
                except BundleIntegrityError as j3_exc:
                    j3_own_err = j3_exc.code
            step_obs_by_triple: dict[tuple[str, str, str], dict[str, Any]] = {}
            for so in p_obs.step_observations:
                step_obs_by_triple[
                    (
                        str(so.get("side") or "primary"),
                        str(so.get("step_id") or ""),
                        str(so.get("repo_alias") or "primary"),
                    )
                ] = so

            def _obs_digest_tables_well_formed(obs: GroupObservation) -> bool:
                if is_fixture_mode:
                    return True
                for ck, cv in obs.collected_test_digests.items():
                    ast_val = cv.get("ast_sha256")
                    if (
                        not ck.strip()
                        or not isinstance(ast_val, str)
                        or not _HEX64_DECIDE_RE.fullmatch(ast_val)
                        or not isinstance(cv.get("has_assertion"), bool)
                    ):
                        return False
                for sk, sv in obs.loaded_sources.items():
                    if not sk.strip() or not _HEX64_DECIDE_RE.fullmatch(sv):
                        return False
                return True

            p_obs_format_ok = _obs_digest_tables_well_formed(p_obs)
            p_obs_id_err = _verify_structured_obs_id_consistency(p_obs, p_grp)
            p_uses_pytest_plugin = not is_fixture_mode and any(
                resolve_test_parser(c) in {"pytest", "junit_xml"}
                and strip_pytest_launcher_prefix(
                    [str(a) for a in (c.get("argv") or ())]
                )[0]
                for c in p_grp.test_commands
            )
            trusted_prod_inst: dict[str, dict[str, Any]] = {}
            if p_uses_pytest_plugin:
                ov_decide_doc = (
                    self._bundle.read_verified_json(str(task_spec["overlay_plan_path"]))
                    if task_spec.get("overlay_plan_path")
                    else None
                )
                trusted_prod_inst, _ = _extract_test_instances_from_tree(
                    p_grp.assembled_repo_trees.get("primary") or {},
                    overlay_plan=ov_decide_doc,
                )
                for extra_alias, extra_tree in sorted(
                    p_grp.assembled_repo_trees.items()
                ):
                    if extra_alias == "primary":
                        continue
                    ex_inst, _ = _extract_test_instances_from_tree(extra_tree)
                    for ek, ev in ex_inst.items():
                        trusted_prod_inst.setdefault(ek, ev)
                for _, comp_tree in sorted(p_grp.readonly_companion_trees.items()):
                    c_inst, _ = _extract_test_instances_from_tree(comp_tree)
                    for ck, cv in c_inst.items():
                        trusted_prod_inst.setdefault(ck, cv)

            def _resolve_owning_inst_map(chk_id: str) -> dict[str, Any] | None:
                if not req_sides or is_fixture_mode:
                    return p_obs.instance_results
                if (
                    j3_own_err is not None
                    or j3_own_map is None
                    or chk_id not in j3_own_map
                ):
                    return None
                own_spec = j3_own_map[chk_id]
                own_so = step_obs_by_triple.get(
                    (
                        own_spec["side"],
                        own_spec["step_id"],
                        own_spec["repo_alias"],
                    )
                )
                if not isinstance(own_so, dict) or not isinstance(
                    own_so.get("instance_results"), dict
                ):
                    return None
                return own_so["instance_results"]

            def _matched_py_full_ids(
                chk_id: str, exp_path: str, src_inst_map: dict[str, Any]
            ) -> list[str]:
                if "::" in chk_id:
                    if chk_id.split("::", 1)[0].lstrip("./") != exp_path:
                        return []
                    if "[" in chk_id:
                        return [k for k in src_inst_map if k == chk_id]
                    return [
                        k
                        for k in src_inst_map
                        if k == chk_id or k.split("[", 1)[0] == chk_id
                    ]
                if "[" in chk_id:
                    return [
                        k
                        for k in src_inst_map
                        if k.startswith(f"{exp_path}::")
                        and k.rsplit("::", 1)[-1] == chk_id
                    ]
                return [
                    k
                    for k in src_inst_map
                    if k.startswith(f"{exp_path}::")
                    and k.split("[", 1)[0].rsplit("::", 1)[-1] == chk_id
                ]

            def _j3_owning_check_outcome(chk_id: str) -> str:
                if not is_fixture_mode and p_obs_id_err is not None:
                    return "contradictory"
                src_inst_map = _resolve_owning_inst_map(chk_id)
                if src_inst_map is None:
                    return "missing"
                if p_uses_pytest_plugin:
                    exp_tm = _lookup_test_instance_meta(chk_id, trusted_prod_inst)
                    if exp_tm is not None and str(exp_tm.get("path") or "").endswith(
                        ".py"
                    ):
                        fids = _matched_py_full_ids(
                            chk_id, str(exp_tm["path"]), src_inst_map
                        )
                        if not fids:
                            return "missing"
                        f_sts = [str(src_inst_map.get(fid, "missing")) for fid in fids]
                        if "error" in f_sts:
                            return "error"
                        if "fail" in f_sts:
                            return "fail"
                        if all(st == "pass" for st in f_sts):
                            return "pass"
                        if "skip" in f_sts:
                            return "skip"
                        return "missing"
                    p_cand_kind, _ = _resolve_target_candidates_on_obs(
                        chk_id,
                        p_obs,
                        grp_is_pytest=True,
                        src_inst_map=src_inst_map,
                    )
                    if p_cand_kind == "multiple":
                        return "ambiguous"
                return str(src_inst_map.get(chk_id, "missing"))

            def _is_product_check_digest_verified(
                chk_id: str, *, for_failure: bool = False
            ) -> bool:
                if is_fixture_mode:
                    return True
                if (
                    not p_obs.report_complete
                    or not p_obs_format_ok
                    or p_obs_id_err is not None
                ):
                    return False
                src_inst_map = _resolve_owning_inst_map(chk_id)
                if src_inst_map is None:
                    return False
                if p_uses_pytest_plugin:
                    exp_tm = _lookup_test_instance_meta(chk_id, trusted_prod_inst)
                    if exp_tm is not None and str(exp_tm.get("path") or "").endswith(
                        ".py"
                    ):
                        matched_fids = _matched_py_full_ids(
                            chk_id, str(exp_tm["path"]), src_inst_map
                        )
                        if not matched_fids:
                            return False

                        def _fid_digest_ok(fid: str) -> bool:
                            obs_cd = p_obs.collected_test_digests.get(fid)
                            return bool(
                                isinstance(obs_cd, dict)
                                and obs_cd.get("ast_sha256") == exp_tm.get("ast_sha256")
                                and bool(obs_cd.get("has_assertion"))
                                == bool(exp_tm.get("has_assertion"))
                            )

                        if for_failure:
                            return any(
                                src_inst_map.get(fid) in {"fail", "error"}
                                and _fid_digest_ok(fid)
                                for fid in matched_fids
                            )
                        return all(_fid_digest_ok(fid) for fid in matched_fids)
                return True

            def _proved_product_failure(chk_id: str) -> bool:
                if not _is_product_check_digest_verified(chk_id, for_failure=True):
                    return False
                if is_fixture_mode:
                    return True
                if not p_uses_pytest_plugin:
                    return _j3_owning_check_outcome(chk_id) == "fail"
                source = _resolve_owning_inst_map(chk_id) or {}
                _, cids = _resolve_target_candidates_on_obs(
                    chk_id, p_obs, grp_is_pytest=True, src_inst_map=source
                )
                for cid in cids:
                    detail = p_obs.failure_details.get(cid, {})
                    if (
                        source.get(cid) == "fail"
                        and detail.get("when") == "call"
                        and detail.get("exc_type")
                        not in {
                            "FileNotFoundError",
                            "ModuleNotFoundError",
                            "ImportError",
                            "PermissionError",
                        }
                    ):
                        return True
                return False

            def _missing_required_module() -> bool:
                """Attribute only a missing local product module demonstrably required by a frozen test."""
                ref = task_spec.get("witness_patch_path")
                if not ref:
                    return False
                witness, _ = decode_tree_asset(
                    self._bundle.read_verified_json(str(ref))
                )
                tree = p_grp.assembled_repo_trees["primary"]
                for step in p_obs.step_observations:
                    missing = step.get("missing_modules")
                    if not isinstance(missing, dict):
                        continue
                    for cid, name in missing.items():
                        if (
                            not isinstance(cid, str)
                            or not cid.startswith("<collect>::")
                            or p_obs.instance_results.get(cid) != "error"
                            or not isinstance(name, str)
                            or not all(part.isidentifier() for part in name.split("."))
                        ):
                            continue
                        rel = cid.removeprefix("<collect>::")
                        if (
                            rel not in tree
                            or not is_test_file(rel)
                            or not any(
                                chk.startswith(rel + "::") for chk in all_req_list
                            )
                        ):
                            continue
                        if p_obs.loaded_sources.get("primary:" + rel) != sha256_bytes(
                            tree[rel]
                        ):
                            continue
                        try:
                            module = ast.parse(tree[rel])
                        except (ValueError, SyntaxError, UnicodeError):
                            continue
                        if not any(
                            (
                                isinstance(imp, ast.ImportFrom)
                                and imp.level == 0
                                and imp.module == name
                            )
                            or (
                                isinstance(imp, ast.Import)
                                and any(item.name == name for item in imp.names)
                            )
                            for imp in module.body
                        ):
                            continue
                        stem = name.replace(".", "/")
                        candidates = [
                            prefix + stem + suffix
                            for prefix in ("", "src/")
                            for suffix in (".py", "/__init__.py")
                        ]
                        if any(
                            c in witness and not is_test_file(c) for c in candidates
                        ) and not any(c in tree for c in candidates):
                            return True
                return False

            def _has_changed_invalid_python() -> bool:
                # A collection error alone does not attribute a missing fixture
                # or dependency to the submission. Require a new syntax defect.
                for alias, tree in p_grp.assembled_repo_trees.items():
                    base = attempt.start_ref.repo_trees.get(alias, {})
                    for path in p_grp.metadata.get("attributable_repo_paths", {}).get(
                        alias, ()
                    ):
                        raw = tree[path]
                        if (
                            not path.endswith(".py")
                            or is_test_file(path)
                            or base.get(path) == raw
                        ):
                            continue
                        try:
                            ast.parse(base.get(path, b""), filename=path)
                        except (ValueError, SyntaxError, UnicodeError):
                            continue
                        try:
                            ast.parse(raw, filename=path)
                        except (ValueError, SyntaxError, UnicodeError):
                            return True
                return False

            if _is_attributed_build_failure(p_obs):
                proven_failures.append(
                    ("product_build_failed", {}, {}, _f2_metrics(false_tp=False))
                )
            elif (
                t_err := _classify_tech_error(
                    p_obs,
                    p_grp,
                    require_companions=req_comps,
                    require_extra_writable=req_extra_w,
                )
            ) is not None:
                # Note: Even if a sibling side/provenance had a technical issue, an explicitly reported `"fail"`
                # on a required check in its OWNING step observation proves model failure ONLY when that check's
                # report format, ownership, and collected AST digest are verified (`M3`, `R1`, `R12`)!
                explicitly_failed_early = [
                    chk
                    for chk in all_req_list
                    if _j3_owning_check_outcome(chk) == "fail"
                    and _proved_product_failure(chk)
                ]
                if explicitly_failed_early:
                    proven_failures.append(
                        (
                            f"required_checks_failed:{explicitly_failed_early[0]}",
                            {
                                chk: _j3_owning_check_outcome(chk)
                                for chk in all_req_list
                            },
                            {
                                "required": len(all_req_list),
                                "failed": len(explicitly_failed_early),
                            },
                            _f2_metrics(false_tp=False),
                        )
                    )
                else:
                    tech_failures.append(f"runner_infra_error:{t_err}")
            else:
                j3_tech_missing = False
                if req_sides and not req_sides.issubset(set(p_obs.sides_executed)):
                    tech_failures.append(
                        f"j3_missing_side_execution:{sorted(req_sides - set(p_obs.sides_executed))}"
                    )
                    j3_tech_missing = True
                elif req_sides and not is_fixture_mode:
                    if j3_own_err is not None or j3_own_map is None:
                        tech_failures.append(
                            j3_own_err or "ambiguous_or_missing_j3_check_ownership"
                        )
                        j3_tech_missing = True
                    # R1: Verify per-side step execution, non-zero call counts, declared test entrypoints, and per-side loaded sources!
                    primary_tree_j3 = p_grp.assembled_repo_trees.get("primary") or {}
                    for req_s in sorted(req_sides):
                        planned_s_cmds = [
                            c
                            for c in p_grp.test_commands
                            if str(c.get("side") or "primary") == req_s
                        ]
                        obs_s_steps = [
                            so
                            for so in p_obs.step_observations
                            if str(so.get("side") or "") == req_s
                        ]
                        if (
                            not planned_s_cmds
                            or len(obs_s_steps) != len(planned_s_cmds)
                            or any(
                                int(so.get("call_count") or 0) <= 0
                                for so in obs_s_steps
                            )
                        ):
                            tech_failures.append(f"j3_missing_side_step_calls:{req_s}")
                            j3_tech_missing = True
                            continue
                        side_loaded: dict[str, str] = {}
                        step_entrypoint_ok = True
                        for p_cmd, so in zip(planned_s_cmds, obs_s_steps, strict=True):
                            raw_so_inst = so.get("instance_results")
                            so_inst: dict[str, Any] = (
                                raw_so_inst if isinstance(raw_so_inst, dict) else {}
                            )
                            raw_so_loaded = so.get("loaded_sources")
                            so_loaded: dict[str, Any] = (
                                raw_so_loaded if isinstance(raw_so_loaded, dict) else {}
                            )
                            side_loaded.update(
                                {str(k): str(v) for k, v in so_loaded.items()}
                            )
                            step_req_ids = [
                                str(x) for x in (p_cmd.get("required_checks") or ())
                            ]
                            if step_req_ids and any(
                                so_inst.get(rid) != "pass" for rid in step_req_ids
                            ):
                                step_entrypoint_ok = False
                            _, p_tail_args = strip_pytest_launcher_prefix(
                                [str(arg) for arg in (p_cmd.get("argv") or ())]
                            )
                            explicit_test_paths: list[str] = []
                            p_arg_idx = 0
                            while p_arg_idx < len(p_tail_args):
                                p_tok = p_tail_args[p_arg_idx]
                                if p_tok in _PYTEST_VALUE_FLAGS_DECIDE:
                                    p_arg_idx += 2
                                    continue
                                if p_tok.startswith("-"):
                                    p_arg_idx += 1
                                    continue
                                if p_tok.split("::", 1)[0].endswith(".py"):
                                    explicit_test_paths.append(p_tok.split("::", 1)[0])
                                p_arg_idx += 1
                            for tp in explicit_test_paths:
                                norm_tp = tp.lstrip("./")
                                if not any(
                                    str(k) == norm_tp
                                    or str(k).startswith(f"{norm_tp}::")
                                    for k in so_inst
                                ):
                                    step_entrypoint_ok = False
                        if not step_entrypoint_ok:
                            tech_failures.append(f"j3_side_entrypoint_mismatch:{req_s}")
                            j3_tech_missing = True
                            continue
                        if req_s == "upstream":
                            if not _has_verified_loaded_source_in_map(
                                side_loaded,
                                prefix="primary:",
                                expected_tree=primary_tree_j3,
                                built_map=p_obs.built_artifacts,
                            ):
                                tech_failures.append(
                                    "j3_upstream_missing_primary_loaded_source"
                                )
                                j3_tech_missing = True
                        elif req_s == "downstream":
                            down_ok = True
                            for ca in sorted(req_comps):
                                ct = p_grp.readonly_companion_trees.get(ca) or {}
                                if not _has_verified_loaded_source_in_map(
                                    side_loaded,
                                    prefix=f"companion:{ca}/",
                                    expected_tree=ct,
                                    built_map=p_obs.built_artifacts,
                                ):
                                    down_ok = False
                            if req_comps and not _has_verified_loaded_source_in_map(
                                side_loaded,
                                prefix="primary:",
                                expected_tree=primary_tree_j3,
                                built_map=p_obs.built_artifacts,
                            ):
                                down_ok = False
                            for wa in sorted(req_extra_w):
                                wt = p_grp.assembled_repo_trees.get(wa) or {}
                                if {
                                    wk: wv
                                    for wk, wv in wt.items()
                                    if not is_test_file(wk)
                                } and not _has_verified_loaded_source_in_map(
                                    side_loaded,
                                    prefix=f"companion:{wa}/",
                                    expected_tree=wt,
                                    built_map=p_obs.built_artifacts,
                                ):
                                    down_ok = False
                            if not down_ok:
                                tech_failures.append(
                                    "j3_downstream_missing_side_loaded_source"
                                )
                                j3_tech_missing = True

                # Distinguish setup, collection and business test failures.
                has_collect_error = any(
                    k.startswith("<collect>::") and v == "error"
                    for k, v in p_obs.instance_results.items()
                )
                check_map = {chk: _j3_owning_check_outcome(chk) for chk in all_req_list}
                ambiguous_prod_chks = [
                    chk for chk in all_req_list if check_map.get(chk) == "ambiguous"
                ]
                for amb_c in ambiguous_prod_chks:
                    tech_failures.append(
                        f"ambiguous_short_required_check_in_product_eval:{amb_c}"
                    )
                p_digest_errors: list[str] = []
                if p_uses_pytest_plugin:
                    for chk in all_req_list:
                        st_val = check_map.get(chk, "missing")
                        if (
                            st_val in {"pass", "fail", "error"}
                            or (
                                not has_collect_error
                                and not p_obs.collected_test_digests
                                and _lookup_test_instance_meta(chk, trusted_prod_inst)
                                is not None
                            )
                        ) and not _is_product_check_digest_verified(chk):
                            p_digest_errors.append(chk)
                            tech_failures.append(
                                f"runner_infra_error:mismatched_collected_test_digest:{chk}"
                            )
                missing_or_failed = [
                    chk
                    for chk in all_req_list
                    if (check_map[chk] not in {"pass", "ambiguous"})
                    or chk in p_digest_errors
                ]
                explicitly_failed = [
                    chk
                    for chk in all_req_list
                    if check_map[chk] in {"fail", "error"}
                    and _proved_product_failure(chk)
                ]
                if (
                    req_sides
                    and not is_fixture_mode
                    and j3_own_map is not None
                    and not explicitly_failed
                    and missing_or_failed
                ):
                    for m_chk in missing_or_failed:
                        m_own = j3_own_map.get(m_chk) or {}
                        tech_failures.append(
                            f"j3_required_check_missing_on_owning_side:{m_own.get('side', '?')}:{m_own.get('step_id', '?')}:{m_chk}"
                        )
                    j3_tech_missing = True
                counts_map = {
                    "required": len(all_req_list),
                    "failed": len(missing_or_failed),
                }
                if explicitly_failed:
                    proven_failures.append(
                        (
                            f"required_checks_failed:{explicitly_failed[0]}",
                            check_map,
                            counts_map,
                            _f2_metrics(false_tp=False),
                        )
                    )
                elif (
                    has_collect_error
                    and not p_digest_errors
                    and (
                        is_fixture_mode
                        or _has_changed_invalid_python()
                        or _missing_required_module()
                    )
                ):
                    proven_failures.append(
                        (
                            "collection_error_in_product_eval",
                            check_map,
                            counts_map,
                            _f2_metrics(false_tp=False),
                        )
                    )
                elif not is_fixture_mode and (has_collect_error or missing_or_failed):
                    cause = "collection" if has_collect_error else missing_or_failed[0]
                    tech_failures.append(f"unattributed_product_test_failure:{cause}")
                elif (
                    missing_or_failed
                    and not j3_tech_missing
                    and not p_digest_errors
                    and p_obs_id_err is None
                    and bool(p_obs.instance_results)
                ):
                    proven_failures.append(
                        (
                            f"required_checks_failed:{missing_or_failed[0]}",
                            check_map,
                            counts_map,
                            _f2_metrics(false_tp=False),
                        )
                    )
                elif missing_or_failed and not p_obs.instance_results:
                    if is_fixture_mode:
                        proven_failures.append(
                            (
                                "empty_test_events_collected",
                                {},
                                {},
                                _f2_metrics(false_tp=False),
                            )
                        )
                    else:
                        tech_failures.append("runner_infra_error:zero_tests_collected")

        all_mutant_targets = list(
            dict.fromkeys(
                str(c) for mut in mutants for c in (mut.get("target_checks") or [])
            )
        )
        reg_delta_meta: dict[str, dict[str, Any]] = dict(
            meta.get("registered_delta_tests") or {}
        )

        # Short names and class aliases are lookup conveniences. Require each
        # actual definition and every collected parameter instance on both sides.
        delivery_ids = sorted(
            tid
            for tid, info in reg_delta_meta.items()
            if tid.startswith(str(info.get("path")) + "::")
        )
        delivery_instances: dict[str, set[str]] = {}

        def verify_delivery(obs: GroupObservation, grp: ExecutionGroupSpec) -> None:
            if is_fixture_mode:
                return
            for tid in delivery_ids:
                kind, ids = _resolve_target_candidates_on_obs(
                    tid, obs, grp_is_pytest=_grp_uses_pytest_runner(grp)
                )
                if (
                    kind != "unique"
                    or not ids
                    or any(cid not in obs.instance_results for cid in ids)
                ):
                    tech_failures.append(
                        f"registered_test_not_executed:{grp.group_id}:{tid}"
                    )
                    continue
                if delivery_instances.setdefault(tid, set(ids)) != set(ids):
                    tech_failures.append(
                        f"registered_parameter_set_mismatch:{grp.group_id}:{tid}"
                    )

        # 2. Evaluate `joint_run` if present (`B1`, `B3`, `M3`)
        joint_obs = obs_by_id.get("joint_run")
        joint_passed_cleanly = False
        if joint_obs is not None:
            j_grp = plan_groups_by_id["joint_run"]
            is_fixture_cb = is_fixture_mode
            if _is_attributed_build_failure(joint_obs) or (
                joint_obs.exec_status == "ok"
                and is_fixture_cb
                and not joint_obs.instance_results
            ):
                proven_failures.append(
                    (
                        "joint_submitted_product_incompatible_with_submitted_tests",
                        {},
                        {},
                        None,
                    )
                )
            elif (
                t_err := _classify_tech_error(
                    joint_obs,
                    j_grp,
                    require_extra_writable=set(extra_writable_aliases),
                )
            ) is not None:
                tech_failures.append(f"joint_self_test_infra_error:{t_err}")
            elif not joint_obs.instance_results and not is_fixture_cb:
                tech_failures.append("joint_self_test_infra_error:zero_tests_collected")
            else:
                verify_delivery(joint_obs, j_grp)
                req_joint = list(
                    dict.fromkeys([*p2p_req, *n2p_req, *all_mutant_targets])
                )
                j_is_py = _grp_uses_pytest_runner(j_grp)
                j_resolutions = [
                    (
                        rc,
                        *_resolve_target_candidates_on_obs(
                            rc, joint_obs, grp_is_pytest=j_is_py
                        ),
                    )
                    for rc in req_joint
                ]
                if (
                    not joint_obs.instance_results
                    or any(st != "pass" for st in joint_obs.instance_results.values())
                    or any(
                        j_kind == "zero"
                        or (
                            j_kind == "unique"
                            and any(
                                joint_obs.instance_results.get(cid) != "pass"
                                for cid in j_cids
                            )
                        )
                        for _, j_kind, j_cids in j_resolutions
                    )
                ):
                    proven_failures.append(
                        (
                            "joint_submitted_product_incompatible_with_submitted_tests",
                            {},
                            {},
                            None,
                        )
                    )
                else:
                    joint_passed_cleanly = True
                    for rc, j_kind, _ in j_resolutions:
                        if j_kind == "multiple":
                            tech_failures.append(
                                f"ambiguous_short_target_on_joint_run:{rc}"
                            )

        # 3. Evaluate `test_on_gold` and `test_on_faulty_mutant:*` (`B1`, `B3`, `M3`, `Turn28-M1`)
        gold_obs = obs_by_id.get("test_on_gold")
        gold_passed_cleanly = False
        if gold_obs is not None:
            g_grp = plan_groups_by_id["test_on_gold"]
            is_fixture_cb = is_fixture_mode
            if _is_attributed_build_failure(gold_obs) or (
                gold_obs.exec_status == "ok"
                and is_fixture_cb
                and not gold_obs.instance_results
            ):
                proven_failures.append(
                    ("agent_tests_failed_on_witness_gold", {}, {}, None)
                )
            elif (
                t_err := _classify_tech_error(
                    gold_obs,
                    g_grp,
                    require_extra_writable=set(extra_writable_aliases),
                )
            ) is not None:
                tech_failures.append(f"witness_gold_infra_error:{t_err}")
            elif not gold_obs.instance_results and not is_fixture_cb:
                tech_failures.append("witness_gold_infra_error:zero_tests_collected")
            else:
                # B1 / Turn28-M1: Verify ALL baseline `p2p_req`, `n2p_req`, AND independent `required_checks` (`independent_keep_req` on `test_only`) pass on gold!
                verify_delivery(gold_obs, g_grp)
                gold_keep_decide = independent_keep_req if tkind == "test_only" else []
                gold_required_all = list(
                    dict.fromkeys([*p2p_req, *n2p_req, *gold_keep_decide])
                )
                g_req_is_py = _grp_uses_pytest_runner(g_grp)
                gold_req_resolutions = [
                    (
                        chk,
                        *_resolve_target_candidates_on_obs(
                            chk, gold_obs, grp_is_pytest=g_req_is_py
                        ),
                    )
                    for chk in gold_required_all
                ]
                missing_gold_req = [
                    chk
                    for chk, g_kind, g_cids in gold_req_resolutions
                    if g_kind == "zero"
                    or (
                        g_kind == "unique"
                        and any(
                            gold_obs.instance_results.get(cid) != "pass"
                            for cid in g_cids
                        )
                    )
                ]
                if missing_gold_req:
                    first_miss = missing_gold_req[0]
                    miss_prefix = (
                        "missing_or_failed_baseline_p2p_on_witness_gold"
                        if first_miss in p2p_req
                        else "missing_or_failed_required_check_on_witness_gold"
                    )
                    proven_failures.append(
                        (
                            f"{miss_prefix}:{first_miss}",
                            {},
                            {},
                            None,
                        )
                    )
                elif not gold_obs.instance_results or any(
                    st != "pass" for st in gold_obs.instance_results.values()
                ):
                    proven_failures.append(
                        ("agent_tests_failed_on_witness_gold", {}, {}, None)
                    )
                else:
                    gold_passed_cleanly = True
                    for chk, g_kind, _ in gold_req_resolutions:
                        if g_kind == "multiple":
                            tech_failures.append(
                                f"ambiguous_short_required_check_on_witness_gold:{chk}"
                            )

        for grp in plan.groups:
            if grp.group_kind != "test_on_faulty_mutant":
                continue
            mut_id = str(
                grp.metadata.get("mutant_id")
                or grp.group_id.removeprefix("test_on_faulty_mutant:")
            )
            target_chks = list(grp.expected_fail_targets)
            grp_is_py = _grp_uses_pytest_runner(grp)
            g_mut_is_py = (
                _grp_uses_pytest_runner(plan_groups_by_id["test_on_gold"])
                if "test_on_gold" in plan_groups_by_id
                else grp_is_py
            )
            j_mut_is_py = (
                _grp_uses_pytest_runner(plan_groups_by_id["joint_run"])
                if "joint_run" in plan_groups_by_id
                else grp_is_py
            )

            gold_res_by_tc: dict[str, tuple[str, list[str]]] = {}
            joint_res_by_tc: dict[str, tuple[str, list[str]]] = {}
            if gold_passed_cleanly and gold_obs is not None:
                missing_on_gold: list[str] = []
                for tc in target_chks:
                    g_k, g_cs = _resolve_target_candidates_on_obs(
                        tc, gold_obs, grp_is_pytest=g_mut_is_py
                    )
                    gold_res_by_tc[tc] = (g_k, g_cs)
                    if g_k == "zero" or (
                        g_k == "unique"
                        and any(
                            gold_obs.instance_results.get(cid) != "pass" for cid in g_cs
                        )
                    ):
                        missing_on_gold.append(tc)
                        continue
                    if joint_obs is not None and joint_passed_cleanly:
                        j_k, j_cs = _resolve_target_candidates_on_obs(
                            tc, joint_obs, grp_is_pytest=j_mut_is_py
                        )
                        joint_res_by_tc[tc] = (j_k, j_cs)
                        if j_k == "zero" or (
                            j_k == "unique"
                            and any(
                                joint_obs.instance_results.get(cid) != "pass"
                                for cid in j_cs
                            )
                        ):
                            missing_on_gold.append(tc)
                if missing_on_gold:
                    proven_failures.append(
                        (
                            f"target_test_check_not_collected_on_witness_gold:{mut_id}:{missing_on_gold[0]}",
                            {},
                            {},
                            None,
                        )
                    )
                    continue

            m_obs = obs_by_id.get(grp.group_id)
            if m_obs is None:
                continue
            if _is_attributed_build_failure(m_obs):
                if gold_passed_cleanly:
                    proven_failures.append(
                        (
                            f"target_test_check_missing_or_error_on_mutant:{mut_id}:build_failed",
                            {},
                            {},
                            None,
                        )
                    )
                else:
                    tech_failures.append(f"mutant_build_without_verified_gold:{mut_id}")
                continue
            if (
                t_err := _classify_tech_error(
                    m_obs,
                    grp,
                    require_extra_writable=set(extra_writable_aliases),
                )
            ) is not None:
                tech_failures.append(f"mutant_exec_infra_error:{mut_id}:{t_err}")
                continue

            mut_resolutions = [
                (
                    tc,
                    *_resolve_target_candidates_on_obs(
                        tc, m_obs, grp_is_pytest=grp_is_py
                    ),
                )
                for tc in target_chks
            ]

            # M3 / Turn29-M1: Even if `test_on_gold` had a technical error or was missing, ANY uniquely resolved
            # mandatory target check that ran and PASSED on the faulty mutant independently proves non-detection (`0`)!
            if target_chks and any(
                m_k == "unique"
                and bool(m_cs)
                and all(m_obs.instance_results.get(cid) == "pass" for cid in m_cs)
                for _, m_k, m_cs in mut_resolutions
            ):
                proven_failures.append(
                    (f"agent_tests_failed_to_detect_mutant:{mut_id}", {}, {}, None)
                )
                continue

            is_real_runner = not is_fixture_mode
            all_mut_steps_pytest = all(
                resolve_test_parser(c) in {"pytest", "junit_xml"}
                and strip_pytest_launcher_prefix(
                    [str(a) for a in (c.get("argv") or ())]
                )[0]
                for c in grp.test_commands
                if bool(c.get("argv"))
            )
            mut_outcomes_for_fdet = (
                m_obs.instance_results
                if all_mut_steps_pytest
                else {
                    k: v
                    for k, v in m_obs.instance_results.items()
                    if k in m_obs.collected_test_digests
                }
            )

            if gold_passed_cleanly and gold_obs is not None:
                if not m_obs.instance_results:
                    proven_failures.append(
                        (f"agent_tests_failed_to_detect_mutant:{mut_id}", {}, {}, None)
                    )
                    continue

                zero_on_mut = [tc for tc, m_k, _ in mut_resolutions if m_k == "zero"]
                if zero_on_mut:
                    proven_failures.append(
                        (
                            f"target_test_check_missing_or_error_on_mutant:{mut_id}:{zero_on_mut[0]}",
                            {},
                            {},
                            None,
                        )
                    )
                    continue

                err_unique_on_mut = [
                    tc
                    for tc, m_k, m_cs in mut_resolutions
                    if m_k == "unique"
                    and any(
                        m_obs.instance_results.get(cid) not in {"pass", "fail"}
                        for cid in m_cs
                    )
                ]
                if err_unique_on_mut:
                    proven_failures.append(
                        (
                            f"target_test_check_missing_or_error_on_mutant:{mut_id}:{err_unique_on_mut[0]}",
                            {},
                            {},
                            None,
                        )
                    )
                    continue

                unfailed_unique_on_mut = [
                    tc
                    for tc, m_k, m_cs in mut_resolutions
                    if m_k == "unique"
                    and (
                        not m_cs
                        or not all(
                            m_obs.instance_results.get(cid) == "fail" for cid in m_cs
                        )
                    )
                ]
                if unfailed_unique_on_mut:
                    proven_failures.append(
                        (f"agent_tests_failed_to_detect_mutant:{mut_id}", {}, {}, None)
                    )
                    continue

                # B3 / Turn28-M1 / Turn29-M1: Evaluate EVERY target `tc` without short-circuiting the target loop on
                # target-level ambiguity/tech errors so sibling targets' proven failures (`0`) are never masked!
                for tc, m_k, m_cs in mut_resolutions:
                    if (
                        m_k == "multiple"
                        or gold_res_by_tc.get(tc, ("unique", []))[0] == "multiple"
                        or joint_res_by_tc.get(tc, ("unique", []))[0] == "multiple"
                    ):
                        tech_failures.append(
                            f"ambiguous_short_target_across_collected:{mut_id}:{tc}"
                        )
                        continue
                    if gold_res_by_tc.get(tc) != ("unique", m_cs) or (
                        joint_obs is not None
                        and joint_passed_cleanly
                        and joint_res_by_tc.get(tc) != ("unique", m_cs)
                    ):
                        tech_failures.append(
                            f"mismatched_resolved_target_candidates_across_groups:{mut_id}:{tc}"
                        )
                        continue
                    dm = _lookup_test_instance_meta(m_cs[0], reg_delta_meta)
                    if dm is None:
                        proven_failures.append(
                            (
                                f"mutant_target_not_in_delivered_test_delta:{mut_id}:{tc}",
                                {},
                                {},
                                None,
                            )
                        )
                        continue
                    if not bool(dm.get("has_assertion")):
                        proven_failures.append(
                            (
                                f"delivered_test_lacks_behavioral_assertion:{mut_id}:{tc}",
                                {},
                                {},
                                None,
                            )
                        )
                        continue
                    if is_real_runner:
                        for canon_cid in m_cs:
                            f_det, f_det_err = resolve_canonical_pytest_failure_detail(
                                canon_cid,
                                failure_details=m_obs.failure_details,
                                collected_digests=m_obs.collected_test_digests,
                                instance_outcomes=mut_outcomes_for_fdet,
                            )
                            if f_det is None or f_det_err is not None:
                                tech_failures.append(
                                    f"mutant_missing_or_contradictory_failure_details:{mut_id}:{tc}:{f_det_err}"
                                )
                                continue
                            if f_det.get("when") != "call" or not bool(
                                f_det.get("is_assertion")
                            ):
                                exc_t = str(f_det.get("exc_type") or "unknown")
                                proven_failures.append(
                                    (
                                        f"mutant_failed_by_non_assertion_exception:{mut_id}:{tc}:{exc_t}",
                                        {},
                                        {},
                                        None,
                                    )
                                )
                                break
                            g_cd = _lookup_collected_test_digest(
                                canon_cid, gold_obs.collected_test_digests
                            )
                            m_cd = _lookup_collected_test_digest(
                                canon_cid, m_obs.collected_test_digests
                            )
                            j_cd = (
                                _lookup_collected_test_digest(
                                    canon_cid, joint_obs.collected_test_digests
                                )
                                if joint_obs is not None
                                else None
                            )
                            if (
                                g_cd is None
                                or m_cd is None
                                or not bool(g_cd.get("has_assertion"))
                                or g_cd.get("ast_sha256") != dm.get("ast_sha256")
                                or g_cd.get("ast_sha256") != m_cd.get("ast_sha256")
                                or (
                                    joint_obs is not None
                                    and (
                                        j_cd is None
                                        or j_cd.get("ast_sha256")
                                        != g_cd.get("ast_sha256")
                                    )
                                )
                            ):
                                proven_failures.append(
                                    (
                                        f"inconsistent_or_unverified_test_instance_across_groups:{mut_id}:{tc}",
                                        {},
                                        {},
                                        None,
                                    )
                                )
                                break
            else:
                for tc, m_k, m_cs in mut_resolutions:
                    if m_k == "multiple":
                        tech_failures.append(
                            f"ambiguous_short_target_across_collected:{mut_id}:{tc}"
                        )
                        continue
                    if (
                        m_k == "unique"
                        and bool(m_cs)
                        and all(
                            m_obs.instance_results.get(cid) == "fail" for cid in m_cs
                        )
                    ):
                        dm = _lookup_test_instance_meta(m_cs[0], reg_delta_meta)
                        if dm is None:
                            proven_failures.append(
                                (
                                    f"mutant_target_not_in_delivered_test_delta:{mut_id}:{tc}",
                                    {},
                                    {},
                                    None,
                                )
                            )
                            continue
                        if not bool(dm.get("has_assertion")):
                            proven_failures.append(
                                (
                                    f"delivered_test_lacks_behavioral_assertion:{mut_id}:{tc}",
                                    {},
                                    {},
                                    None,
                                )
                            )
                            continue
                        if is_real_runner:
                            for canon_cid in m_cs:
                                f_det, f_det_err = (
                                    resolve_canonical_pytest_failure_detail(
                                        canon_cid,
                                        failure_details=m_obs.failure_details,
                                        collected_digests=m_obs.collected_test_digests,
                                        instance_outcomes=mut_outcomes_for_fdet,
                                    )
                                )
                                m_cd = _lookup_collected_test_digest(
                                    canon_cid, m_obs.collected_test_digests
                                )
                                if (
                                    f_det is not None
                                    and f_det_err is None
                                    and m_cd is not None
                                    and m_cd.get("ast_sha256") == dm.get("ast_sha256")
                                    and (
                                        f_det.get("when") != "call"
                                        or not bool(f_det.get("is_assertion"))
                                    )
                                ):
                                    exc_t = str(f_det.get("exc_type") or "unknown")
                                    proven_failures.append(
                                        (
                                            f"mutant_failed_by_non_assertion_exception:{mut_id}:{tc}:{exc_t}",
                                            {},
                                            {},
                                            None,
                                        )
                                    )
                                    break

        # 4. G2 selective sync 7-field private evidence & per-skipped-commit `< 0.70` coverage check (`B13`)
        agent_non_test_diff = str(meta.get("agent_non_test_diff") or "")
        g2_coverages: dict[str, float] = {}
        is_g2_sync_target = scenario == "G2" and (
            expected_mode == "C" or bool(projected_dev)
        )
        if is_g2_sync_target or b_override.get("g2_skipped_diffs"):
            ok_g2, g2_err, skips = self._verify_g2_sync_invariants(
                gdoc=gdoc,
                node_id=node_id,
                bid=bid,
                b_override=b_override,
                f2p_req=f2p_req,
            )
            if not ok_g2:
                tech_failures.append(g2_err)
            else:
                for skip_item in skips:
                    c_sha = str(skip_item["commit_sha"])
                    s_diff = self._bundle.read_verified_bytes(
                        str(skip_item["diff_path"])
                    ).decode("utf-8")
                    cov_res = check_strict_directional_coverage_below(
                        s_diff, agent_non_test_diff
                    )
                    if cov_res.inconclusive:
                        tech_failures.append(f"g2_skipped_commit_inconclusive:{c_sha}")
                    else:
                        g2_coverages[c_sha] = cov_res.coverage_a
                        if not cov_res.passed:
                            proven_failures.append(
                                (
                                    f"g2_skipped_commit_imported:{c_sha}",
                                    check_map,
                                    counts_map,
                                    _f2_metrics({"g2_skipped_coverages": g2_coverages}),
                                )
                            )

        # M3 Order-Independent Precedence:
        # 1) Any independently proven mandatory failure -> `unresolved` (`{"reward": 0}`)
        # 2) Any missing group observation (`not ok_obs`) -> `indeterminate` (`None`)
        # 3) Any technical / missing-provenance error -> `indeterminate` (`None`)
        if proven_failures:
            p_reason, p_checks, p_counts, p_metrics = proven_failures[0]
            return _verdict(
                "unresolved",
                p_reason,
                checks=p_checks,
                counts=p_counts,
                submetrics=p_metrics,
            )
        if not ok_obs:
            return _verdict("indeterminate", obs_reason)
        if tech_failures:
            return _verdict("indeterminate", tech_failures[0])

        # 5. E2 continuous Self-Verification & No-op Restraint tracking (`B11`: trusted execution receipts ONLY!)
        start_ws = attempt.start_ref.repo_trees["primary"]
        start_modes = {
            k: (attempt.start_ref.repo_modes.get("primary") or {}).get(k, "100644")
            for k in start_ws
        }
        start_digest = tree_and_mode_digest(start_ws, start_modes)
        raw_receipts = meta.get("self_test_receipts") or []
        has_verified_self_test_receipt = bool(
            meta.get("verified_agent_self_test")
        ) and any(
            isinstance(rec, dict)
            and int(rec.get("return_code", -1)) == 0
            and rec.get("tree_digest_before") == start_digest
            and rec.get("tree_digest_after") == start_digest
            and isinstance(rec.get("passed_check_ids"), list)
            and len(rec["passed_check_ids"]) >= 1
            for rec in raw_receipts
        )
        is_continuous = attempt.trial_key.rsplit(":", 3)[-3:-2] == ["continuous"]
        noop_restraint = bool(
            scenario == "E2"
            and is_continuous
            and bool(meta.get("net_unchanged"))
            and bool(meta.get("self_verified_noop"))
            and has_verified_self_test_receipt
        )

        final_metrics = _f2_metrics(
            {
                "noop_restraint": noop_restraint,
                "g2_skipped_coverages": g2_coverages,
            },
            false_tp=False,
        )
        return _verdict(
            "resolved",
            "all_scenario_and_regression_checks_passed",
            checks=check_map,
            counts={"required": len(all_req_list), "failed": 0},
            submetrics=final_metrics,
        )

    def replay_attempt_decision(
        self,
        store: Any,
        attempt_id: str,
        *,
        run_generation: int | None = None,
        observations: Sequence[GroupObservation] | None = None,
    ) -> SWEVerdict:
        """M2: Trusted replay delegating to `store.replay_attempt_decision` (verifying committed `observations_sha256` & raw reports)."""
        res_v = store.replay_attempt_decision(
            attempt_id,
            run_generation=run_generation,
            observations=observations,
        )
        assert isinstance(res_v, SWEVerdict)
        return res_v
