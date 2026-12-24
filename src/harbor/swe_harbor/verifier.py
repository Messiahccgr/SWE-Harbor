"""`SWEHarborVerifier(BaseVerifier)`: Terminal-Bench Harbor custom verifier bridge (`evalcraft-design.md` §6.1–§6.3).

Registered via `TrialConfig.verifier.import_path = "harbor.swe_harbor.verifier:SWEHarborVerifier"`.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import logging
import posixpath
import re
import secrets
import shlex
import tempfile
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, override

from harbor.environments.base import BaseEnvironment
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import (
    VerifierEnvironmentMode,
    resolve_task_verifier_mode,
)
from harbor.models.trial.paths import TrialPaths
from harbor.models.verifier.result import VerifierResult
from harbor.swe_harbor.contracts import (
    AttemptContext,
    ExecutionGroupSpec,
    ExecutionPlan,
    GroupExecStatus,
    GroupObservation,
    SWEVerdict,
    TestInstanceOutcome,
    canonical_json_bytes,
    canonical_sha256,
    compute_structured_raw_report_sha256,
    map_verdict_to_harbor_result,
    sha256_bytes,
    tree_and_mode_digest,
    validate_tree_structure_and_symlinks,
)
from harbor.swe_harbor.errors import (
    ArtifactTransferError,
    SWEHarborError,
    TrustedConfigError,
)
from harbor.swe_harbor.manifest import (
    FreezeCapableEnvironment,
    freeze_environment_at_agent_end,
    reconcile_hop1_on_host,
    reconcile_hop2_in_verifier_env,
)
from harbor.swe_harbor.native import (
    NATIVE_COMMANDS,
    native_probe_for,
    parse_report,
    supports_native_step,
)
from harbor.swe_harbor.overlay import is_exclusive_verifier_test_path
from harbor.swe_harbor.portable_ast import (
    inherited_unittest_methods,
    portable_ast_dump,
    unittest_classes,
)
from harbor.swe_harbor.registry import (
    ActiveAttemptRuntime,
    TrustedControlStore,
    atomic_write_json,
    encode_collision_free_id,
    get_active_control_store,
)
from harbor.trial.hooks import HookCallback, TrialEvent, TrialHookEvent
from harbor.verifier.base import BaseVerifier

GroupExecutorFn = Callable[
    [AttemptContext, ExecutionPlan, ExecutionGroupSpec, BaseEnvironment],
    GroupObservation,
]

_PYTEST_VERBOSE_RE = re.compile(
    r"^(?P<nodeid>\S+::\S+?)\s+(?P<status>PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)(?:\s+\[.*\])?$"
)
_CARGO_TEST_RE = re.compile(
    r"^test\s+(?P<name>\S+)\s+\.\.\.\s+(?P<status>ok|FAILED|ignored)$"
)

_AUTH_PROTECTED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "_SWE_HB_GROUP_TOKEN",
        "SWE_HARBOR_GROUP_ROOT",
        "SWE_HARBOR_WORKSPACE_DIR",
        "SWE_HARBOR_COMPANIONS_DIR",
        "SWE_HARBOR_INPUTS_DIR",
        "SWE_HARBOR_ARTIFACTS_DIR",
        "SWE_HARBOR_LOGS_DIR",
        "SWE_HARBOR_REPORT_PATH",
        "SWE_HARBOR_JUNIT_PATH",
        "SWE_HARBOR_ATTEMPT_ID",
        "SWE_HARBOR_RUN_GENERATION",
        "SWE_HARBOR_PLAN_SHA256",
        "SWE_HARBOR_GROUP_ID",
        "SWE_HARBOR_STEP_IDX",
        "SWE_HARBOR_REPO_ALIAS",
        "SWE_HARBOR_STEP_NONCE",
    }
)
_ISOLATION_MANAGED_PATH_ENV_KEYS: frozenset[str] = frozenset(
    {
        "HOME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "CARGO_TARGET_DIR",
        "GOCACHE",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "PYTHONPYCACHEPREFIX",
    }
)


def resolve_test_parser(
    step: dict[str, Any], default: str = "evalcraft_parser.v1"
) -> str:
    """Use the same parser declaration at admission, execution, decision and replay."""
    aliases = {
        "pytest": "pytest",
        "pytest_plugin_v1": "pytest",
        "evalcraft_parser.v1": "pytest",
        "junit_xml": "junit_xml",
        **{name: name for name in NATIVE_COMMANDS},
    }
    declared = [
        step[key] for key in ("parser_kind", "parser") if step.get(key) is not None
    ]
    selected = {aliases.get(str(v)) for v in (declared or [default])}
    if len(selected) != 1 or None in selected:
        raise TrustedConfigError(
            f"Unsupported or conflicting test parsers {declared!r}",
            code="unsupported_test_parser",
        )
    parser = next(iter(selected))
    if parser in NATIVE_COMMANDS and not supports_native_step(step, str(parser)):
        raise TrustedConfigError(
            "Unsupported native suite command", code="invalid_native_command"
        )
    return str(parser)


def runtime_file_path(step: dict[str, Any], field: str) -> str | None:
    """Resolve a plan file inside the isolated group, without traversal."""
    value = step.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value or "\0" in value:
        raise TrustedConfigError(f"Malformed {field}", code="invalid_runtime_file")
    path = (
        value
        if value.startswith("/")
        else str(step.get("cwd") or "/workspace").rstrip("/") + "/" + value
    )
    roots = (
        ("/workspace/", "/companions/")
        if field == "required_local_binary"
        else ("/workspace/", "/companions/", "/tmp/", "/logs/artifacts/")
    )
    if not path.startswith(roots) or any(
        p in ("", ".", "..") for p in path.split("/")[1:]
    ):
        raise TrustedConfigError(
            f"Invalid group-local {field} {value!r}", code="invalid_runtime_file"
        )
    return path


def strip_pytest_launcher_prefix(argv: Sequence[str]) -> tuple[bool, list[str]]:
    """Strip Python/uv interpreter launcher prefixes (`python3 [...] -m pytest`, `uv run pytest`) before scanning pytest flags (`R1`)."""
    tokens = [str(a) for a in argv]
    if not tokens:
        return False, []
    exe = PurePosixPath(tokens[0]).name.lower()
    if exe == "pytest" or exe.startswith("pytest-"):
        return True, tokens[1:]
    if exe == "uv" and len(tokens) >= 3 and tokens[1] == "run":
        idx = 2
        while idx < len(tokens):
            tok = tokens[idx]
            if tok in {"--python", "-p", "--directory", "--project", "--with"}:
                idx += 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            return strip_pytest_launcher_prefix(tokens[idx:])
        return False, []
    if exe == "python" or exe.startswith(("python3", "pypy3")):
        idx = 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "-m" and idx + 1 < len(tokens):
                return (tokens[idx + 1] == "pytest"), tokens[idx + 2 :]
            if tok in {"-W", "-X", "--check-hash-based-pycs"}:
                idx += 2
                continue
            if tok.startswith(("-W", "-X")) or tok in {
                "-B",
                "-E",
                "-I",
                "-O",
                "-OO",
                "-P",
                "-S",
                "-s",
                "-u",
                "-v",
                "-b",
                "-q",
                "-d",
            }:
                idx += 1
                continue
            break
    return False, tokens[1:]


def _strip_py_fn_docstring(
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


def _unwind_py_call_chain(func_node: ast.expr) -> tuple[str, ...] | None:
    parts_rev: list[str] = []
    cur: ast.expr = func_node
    while True:
        if isinstance(cur, ast.Attribute):
            if not cur.attr:
                return None
            parts_rev.append(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Call):
            cur = cur.func
        elif isinstance(cur, ast.Name):
            if not cur.id:
                return None
            parts_rev.append(cur.id)
            break
        else:
            return None
    parts_rev.reverse()
    return tuple(parts_rev)


def _collect_fn_param_names(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[str]:
    names: set[str] = set()
    for arg in (
        *fn_node.args.posonlyargs,
        *fn_node.args.args,
        *fn_node.args.kwonlyargs,
    ):
        if arg.arg:
            names.add(arg.arg)
    if fn_node.args.vararg and fn_node.args.vararg.arg:
        names.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg and fn_node.args.kwarg.arg:
        names.add(fn_node.args.kwarg.arg)
    return names


def _collect_fn_local_import_nodes(
    stmts: Sequence[ast.stmt],
) -> list[ast.Import | ast.ImportFrom]:
    found: list[ast.Import | ast.ImportFrom] = []
    for st in stmts:
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            found.append(st)
        elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        else:
            for child_field in ("body", "orelse", "finalbody"):
                sub_list = getattr(st, child_field, None)
                if isinstance(sub_list, list):
                    found.extend(_collect_fn_local_import_nodes(sub_list))
            handlers = getattr(st, "handlers", None)
            if isinstance(handlers, list):
                for h in handlers:
                    h_body = getattr(h, "body", None)
                    if isinstance(h_body, list):
                        found.extend(_collect_fn_local_import_nodes(h_body))
            cases = getattr(st, "cases", None)
            if isinstance(cases, list):
                for mc in cases:
                    c_body = getattr(mc, "body", None)
                    if isinstance(c_body, list):
                        found.extend(_collect_fn_local_import_nodes(c_body))
    return found


def _extract_py_assert_and_scoped_calls(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[
    bool,
    set[str],
    set[tuple[str, ...]],
    list[ast.Import | ast.ImportFrom],
    set[str],
]:
    has_direct = False
    bare_calls: set[str] = set()
    chain_calls: set[tuple[str, ...]] = set()
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assert):
            has_direct = True
        elif isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                cname = func.id
                if cname in {"fail"} or cname.startswith("assert"):
                    has_direct = True
                elif cname:
                    bare_calls.add(cname)
            elif isinstance(func, ast.Attribute):
                attr = func.attr
                if attr in {"raises", "fail", "warns"} or attr.startswith("assert"):
                    has_direct = True
                else:
                    chain = _unwind_py_call_chain(func)
                    if chain is not None and len(chain) >= 2:
                        chain_calls.add(chain)
    local_imps = _collect_fn_local_import_nodes(fn_node.body)
    param_names = _collect_fn_param_names(fn_node)
    return has_direct, bare_calls, chain_calls, local_imps, param_names


def _resolve_py_test_import_target(
    cur_rel: str,
    mod_name: str | None,
    level: int,
    available_rels: set[str],
) -> str | None:
    cur_parts = PurePosixPath(cur_rel).parts[:-1]
    if level >= 1:
        up = level - 1
        base_parts = (
            cur_parts[: max(0, len(cur_parts) - up)] if up <= len(cur_parts) else ()
        )
        mod_parts = tuple(p for p in (mod_name or "").split(".") if p)
        rel_parts = (*base_parts, *mod_parts)
        if not rel_parts:
            return None
        for cand in (
            "/".join(rel_parts) + ".py",
            "/".join((*rel_parts, "__init__.py")),
        ):
            if cand in available_rels:
                return cand
        return None
    if mod_name is None or not mod_name:
        return None
    mod_parts = tuple(p for p in mod_name.split(".") if p)
    if not mod_parts:
        return None
    for cand in (
        "/".join(mod_parts) + ".py",
        "/".join((*mod_parts, "__init__.py")),
        "/".join((*cur_parts, *mod_parts)) + ".py",
        "/".join((*cur_parts, *mod_parts, "__init__.py")),
    ):
        if cand in available_rels:
            return cand
    return None


def _index_py_import_stmt(
    node: ast.Import | ast.ImportFrom,
    *,
    cur_rel: str,
    helper_rels_present: set[str],
    s_imp: dict[str, tuple[str, str]],
    m_imp: dict[str, str],
    st_imp: list[str],
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname is not None:
                t_rel = _resolve_py_test_import_target(
                    cur_rel, alias.name, 0, helper_rels_present
                )
                if t_rel is not None:
                    m_imp[alias.asname] = t_rel
            else:
                parts = [p for p in alias.name.split(".") if p]
                for plen in range(1, len(parts) + 1):
                    pref = ".".join(parts[:plen])
                    p_rel = _resolve_py_test_import_target(
                        cur_rel, pref, 0, helper_rels_present
                    )
                    if p_rel is not None:
                        m_imp[pref] = p_rel
    else:
        t_rel = _resolve_py_test_import_target(
            cur_rel, node.module, node.level, helper_rels_present
        )
        for alias in node.names:
            if t_rel is not None:
                if alias.name == "*":
                    st_imp.append(t_rel)
                else:
                    s_imp[alias.asname or alias.name] = (t_rel, alias.name)
            if alias.name != "*":
                sub_mod = (
                    f"{node.module}.{alias.name}"
                    if node.module is not None
                    else alias.name
                )
                sub_t = _resolve_py_test_import_target(
                    cur_rel, sub_mod, node.level, helper_rels_present
                )
                if sub_t is not None:
                    m_imp[alias.asname or alias.name] = sub_t


def compute_python_test_module_digests(
    py_sources: dict[str, str],
    *,
    helper_module_rels: set[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Compute scoped reachable test-helper AST closure digests across Python test modules (`R2`).

    Shared identically between static delta registration (`trinity_backend.py`) and live pytest collection
    (`_PYTEST_PROBE_PLUGIN_PY`). Only definitions inside `helper_module_rels` (exclusive test modules) are
    indexed as test helpers so mixed-file product functions never pollute test digests.
    """
    allowed_helpers = (
        helper_module_rels
        if helper_module_rels is not None
        else {
            rel
            for rel in py_sources
            if is_exclusive_verifier_test_path(rel)
            or PurePosixPath(rel).name == "conftest.py"
        }
    )
    parsed_mods: dict[str, ast.Module] = {}
    has_syntax_err = False
    for rel, text in sorted(py_sources.items()):
        try:
            parsed_mods[rel] = ast.parse(text)
        except SyntaxError:
            has_syntax_err = True

    cases = unittest_classes(parsed_mods)
    helper_rels_present = set(parsed_mods) & allowed_helpers
    # Entry = (dumped, direct, bare_calls, chain_calls, loc_s_imp, loc_m_imp, loc_st_imp, param_names)
    type _FnEntry = tuple[
        str,
        bool,
        set[str],
        set[tuple[str, ...]],
        dict[str, tuple[str, str]],
        dict[str, str],
        list[str],
        set[str],
    ]
    defs: dict[tuple[str, str, str], _FnEntry] = {}
    test_defs: dict[tuple[str, str, str], _FnEntry] = {}
    class_bases: dict[tuple[str, str], list[str]] = {}
    sym_imports: dict[str, dict[str, tuple[str, str]]] = {}
    mod_imports: dict[str, dict[str, str]] = {}
    star_imports: dict[str, list[str]] = {}

    def _build_fn_entry(
        rel_p: str, fn_n: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> _FnEntry:
        cleaned = _strip_py_fn_docstring(fn_n)
        dumped = portable_ast_dump(cleaned)
        direct, bare_c, chain_c, loc_nodes, p_names = (
            _extract_py_assert_and_scoped_calls(cleaned)
        )
        ls_imp: dict[str, tuple[str, str]] = {}
        lm_imp: dict[str, str] = {}
        lst_imp: list[str] = []
        for lnode in loc_nodes:
            _index_py_import_stmt(
                lnode,
                cur_rel=rel_p,
                helper_rels_present=helper_rels_present,
                s_imp=ls_imp,
                m_imp=lm_imp,
                st_imp=lst_imp,
            )
        rebound = set(ls_imp) | {k.split(".", 1)[0] for k in lm_imp}
        eff_params = p_names - rebound
        return (dumped, direct, bare_c, chain_c, ls_imp, lm_imp, lst_imp, eff_params)

    for rel, mod in sorted(parsed_mods.items()):
        is_helper_mod = rel in helper_rels_present
        s_imp: dict[str, tuple[str, str]] = {}
        m_imp: dict[str, str] = {}
        st_imp: list[str] = []
        for node in mod.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                _index_py_import_stmt(
                    node,
                    cur_rel=rel,
                    helper_rels_present=helper_rels_present,
                    s_imp=s_imp,
                    m_imp=m_imp,
                    st_imp=st_imp,
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                entry = _build_fn_entry(rel, node)
                k = (rel, "", node.name)
                if is_helper_mod:
                    defs[k] = entry
                if node.name.startswith("test"):
                    test_defs[k] = entry
            elif isinstance(node, ast.ClassDef):
                # Mirror the probe's qualified pytest node IDs. Two nested
                # classes can have methods with the same name and different ASTs.
                classes = [
                    (
                        node,
                        node.name,
                        node.name.startswith("Test") or (rel, node.name) in cases,
                    )
                ]
                while classes:
                    cls, qualified, collected = classes.pop()
                    class_bases[(rel, qualified)] = [
                        b.id for b in cls.bases if isinstance(b, ast.Name)
                    ]
                    for item in cls.body:
                        if isinstance(item, ast.ClassDef):
                            classes.append(
                                (
                                    item,
                                    f"{qualified}::{item.name}",
                                    collected and item.name.startswith("Test"),
                                )
                            )
                        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            entry_m = _build_fn_entry(rel, item)
                            km = (rel, qualified, item.name)
                            if is_helper_mod:
                                defs[km] = entry_m
                            if collected and item.name.startswith("test"):
                                test_defs[km] = entry_m
        sym_imports[rel] = s_imp
        mod_imports[rel] = m_imp
        star_imports[rel] = st_imp

    for rel, child, parent, name in inherited_unittest_methods(cases, parsed_mods):
        test_defs[(rel, child, name)] = test_defs[(rel, parent, name)]
    all_callable_entries = {**defs, **test_defs}
    methods_by_class: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for d_key in defs:
        if d_key[1]:
            methods_by_class.setdefault((d_key[0], d_key[1]), []).append(d_key)

    def _add_class_method_edge(
        target_rel: str,
        target_cls: str,
        meth_name: str,
        out_edges: set[tuple[str, str, str]],
    ) -> None:
        cand_classes = [(target_rel, target_cls)]
        seen_c = {(target_rel, target_cls)}
        idx_c = 0
        while idx_c < len(cand_classes):
            c_rel, cur_c = cand_classes[idx_c]
            idx_c += 1
            if (c_rel, cur_c, meth_name) in defs:
                out_edges.add((c_rel, cur_c, meth_name))
                return
            for b_c in class_bases.get((c_rel, cur_c), ()):
                if (c_rel, b_c) in class_bases and (c_rel, b_c) not in seen_c:
                    seen_c.add((c_rel, b_c))
                    cand_classes.append((c_rel, b_c))
                elif b_c in (sym_imports.get(c_rel) or {}):
                    imp_r, imp_c = sym_imports[c_rel][b_c]
                    if (imp_r, imp_c) not in seen_c:
                        seen_c.add((imp_r, imp_c))
                        cand_classes.append((imp_r, imp_c))

    def _resolve_edges_for(
        src_key: tuple[str, str, str],
        entry: _FnEntry,
    ) -> set[tuple[str, str, str]]:
        rel, cls_name, _ = src_key
        _, _, bare_c, chain_c, ls_imp, lm_imp, lst_imp, shadowed_params = entry
        out_edges: set[tuple[str, str, str]] = set()
        base_s = sym_imports.get(rel) or {}
        base_m = mod_imports.get(rel) or {}
        eff_s = {k: v for k, v in base_s.items() if k not in shadowed_params}
        eff_s.update(ls_imp)
        eff_m = {
            k: v for k, v in base_m.items() if k.split(".", 1)[0] not in shadowed_params
        }
        eff_m.update(lm_imp)
        eff_st = [*(star_imports.get(rel) or ()), *lst_imp]

        for cname in bare_c:
            if cname in shadowed_params:
                continue
            if (rel, "", cname) in defs:
                out_edges.add((rel, "", cname))
            elif (rel, cname) in methods_by_class:
                out_edges.update(methods_by_class[(rel, cname)])
            elif cname in eff_s:
                t_rel, orig_name = eff_s[cname]
                if (t_rel, "", orig_name) in defs:
                    out_edges.add((t_rel, "", orig_name))
                elif (t_rel, orig_name) in methods_by_class:
                    out_edges.update(methods_by_class[(t_rel, orig_name)])
            else:
                star_hits = [
                    (t_rel, "", cname) for t_rel in eff_st if (t_rel, "", cname) in defs
                ]
                if len(star_hits) == 1:
                    out_edges.add(star_hits[0])

        for chain in chain_c:
            root_id = chain[0]
            if root_id in {"self", "cls"} and cls_name and len(chain) == 2:
                _add_class_method_edge(rel, cls_name, chain[1], out_edges)
                continue
            if root_id in shadowed_params:
                continue

            # R2: Resolve by longest explicitly imported module prefix in current scope!
            matched_mod_prefix = False
            for plen in range(len(chain) - 1, 0, -1):
                pref = ".".join(chain[:plen])
                if pref in eff_m:
                    matched_mod_prefix = True
                    t_rel = eff_m[pref]
                    tail = chain[plen:]
                    while len(tail) >= 2:
                        t_mod_m = mod_imports.get(t_rel) or {}
                        sub_hit = False
                        for sub_len in range(len(tail) - 1, 0, -1):
                            sub_pref = ".".join(tail[:sub_len])
                            if sub_pref in t_mod_m:
                                t_rel = t_mod_m[sub_pref]
                                tail = tail[sub_len:]
                                sub_hit = True
                                break
                        if not sub_hit:
                            break
                    if len(tail) == 1:
                        fn_n = tail[0]
                        if (t_rel, "", fn_n) in defs:
                            out_edges.add((t_rel, "", fn_n))
                        elif (t_rel, fn_n) in methods_by_class:
                            out_edges.update(methods_by_class[(t_rel, fn_n)])
                        elif fn_n in (sym_imports.get(t_rel) or {}):
                            r2, orig2 = sym_imports[t_rel][fn_n]
                            if (r2, "", orig2) in defs:
                                out_edges.add((r2, "", orig2))
                            elif (r2, orig2) in methods_by_class:
                                out_edges.update(methods_by_class[(r2, orig2)])
                    elif len(tail) == 2:
                        _add_class_method_edge(t_rel, tail[0], tail[1], out_edges)
                    break
            if matched_mod_prefix:
                continue

            if len(chain) == 2:
                base_id, attr = chain
                if (rel, base_id, attr) in defs or (rel, base_id) in class_bases:
                    _add_class_method_edge(rel, base_id, attr, out_edges)
                elif base_id in eff_s:
                    t_rel, orig_cls = eff_s[base_id]
                    _add_class_method_edge(t_rel, orig_cls, attr, out_edges)
        return out_edges

    edges: dict[tuple[str, str, str], set[tuple[str, str, str]]] = {
        k: _resolve_edges_for(k, entry) for k, entry in all_callable_entries.items()
    }

    instances: dict[str, dict[str, Any]] = {}
    for t_key, t_entry in sorted(test_defs.items()):
        rel, cls_name, fn_name = t_key
        visited: set[tuple[str, str, str]] = {t_key}
        q: deque[tuple[str, str, str]] = deque(sorted(edges.get(t_key, ())))
        helper_pairs: list[list[str]] = []
        has_assert = bool(t_entry[1])
        while q:
            cur = q.popleft()
            if cur in visited or cur not in defs:
                continue
            visited.add(cur)
            h_dumped = defs[cur][0]
            h_direct = defs[cur][1]
            if h_direct:
                has_assert = True
            h_rel, h_cls, h_fn = cur
            h_id = f"{h_rel}::{h_cls}::{h_fn}" if h_cls else f"{h_rel}::{h_fn}"
            helper_pairs.append([h_id, h_dumped])
            for nxt in sorted(edges.get(cur, ())):
                if nxt not in visited:
                    q.append(nxt)
        helper_pairs.sort(key=lambda pair: pair[0])
        if helper_pairs:
            digest_src = json.dumps(
                {"fn": t_entry[0], "helpers": helper_pairs},
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            digest_src = t_entry[0]
        d_sha = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()
        full_id = f"{rel}::{cls_name}::{fn_name}" if cls_name else f"{rel}::{fn_name}"
        info = {
            "path": rel,
            "name": fn_name,
            "ast_sha256": d_sha,
            "has_assertion": has_assert,
        }
        instances[full_id] = info
        if cls_name:
            instances[f"{cls_name}::{fn_name}"] = info
    return instances, has_syntax_err


def verify_observations_completeness(
    *,
    attempt: AttemptContext,
    plan: ExecutionPlan,
    observations: tuple[GroupObservation, ...],
) -> tuple[bool, str, dict[str, GroupObservation]]:
    """Validate observation authenticity & check completeness (`B8`, `M3`).

    Note (`M3`): Returns `by_id` containing all authentic observations even when some groups are
    missing, so `decide()` can still report `unresolved` (`0`) if an already-collected authentic
    group independently proves a mandatory model failure!
    """
    expected_ids = {g.group_id for g in plan.groups}
    ok_ctx, ctx_reason = plan.verify_matches_context(attempt)
    if not ok_ctx:
        return False, ctx_reason, {}
    expected_ev_mode = str(
        plan.plan_metadata.get("evidence_mode") or attempt.evidence_mode
    )
    if (
        expected_ev_mode not in {"structured_report", "fixture_callback"}
        or expected_ev_mode != attempt.evidence_mode
    ):
        return False, "plan_evidence_mode_mismatch", {}
    by_id: dict[str, GroupObservation] = {}
    for obs in observations:
        if obs.attempt_id != attempt.attempt_id:
            return False, f"observation_attempt_mismatch:{obs.group_id}", {}
        if obs.submission_sha256 != plan.submission_sha256:
            return False, f"observation_submission_mismatch:{obs.group_id}", {}
        if obs.plan_sha256 != plan.plan_sha256:
            return False, f"observation_plan_mismatch:{obs.group_id}", {}
        if obs.run_generation != attempt.run_generation:
            return False, f"observation_generation_mismatch:{obs.group_id}", {}
        if obs.group_id not in expected_ids:
            return False, f"unexpected_observation_group:{obs.group_id}", {}
        if obs.group_id in by_id:
            return False, f"duplicate_observation_group:{obs.group_id}", {}
        has_fix_ref = "fixture_callback" in obs.evidence_refs
        has_nonfix_ref = any(r != "fixture_callback" for r in obs.evidence_refs)
        has_fix_src = any(k.startswith("fixture:") for k in obs.loaded_sources)
        has_nonfix_src = any(not k.startswith("fixture:") for k in obs.loaded_sources)
        if has_fix_ref and has_nonfix_ref:
            return False, f"mixed_observation_evidence_refs:{obs.group_id}", {}
        if has_fix_src and has_nonfix_src:
            return False, f"mixed_observation_loaded_sources:{obs.group_id}", {}
        if expected_ev_mode == "structured_report":
            if has_fix_ref or has_fix_src:
                return (
                    False,
                    f"unauthorized_fixture_observation_on_structured_attempt:{obs.group_id}",
                    {},
                )
        else:
            if has_nonfix_ref or has_nonfix_src or bool(obs.collected_test_digests):
                return (
                    False,
                    f"cross_mode_structured_observation_on_fixture_attempt:{obs.group_id}",
                    {},
                )
        by_id[obs.group_id] = obs

    missing = sorted(expected_ids - set(by_id))
    if missing:
        return False, f"missing_execution_group_observations:{','.join(missing)}", by_id
    return True, "ok", by_id


def _topological_group_order(
    groups: tuple[ExecutionGroupSpec, ...],
) -> list[ExecutionGroupSpec]:
    by_id = {g.group_id: g for g in groups}
    indeg: dict[str, int] = {g.group_id: 0 for g in groups}
    children: dict[str, list[str]] = {g.group_id: [] for g in groups}
    for g in groups:
        for dep in g.depends_on:
            if dep not in by_id:
                raise SWEHarborError(
                    f"Group {g.group_id!r} depends on unknown group {dep!r}",
                    code="invalid_group_dag",
                )
            indeg[g.group_id] += 1
            children[dep].append(g.group_id)

    ready = sorted(gid for gid, deg in indeg.items() if deg == 0)
    ordered: list[ExecutionGroupSpec] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(by_id[cur])
        for child in sorted(children[cur]):
            indeg[child] -= 1
            if indeg[child] == 0:
                ready.append(child)
                ready.sort()

    if len(ordered) != len(groups):
        raise SWEHarborError(
            "Cycle detected in ExecutionPlan group dependency DAG",
            code="group_dag_cycle",
        )
    return ordered


def wire_trial_trust_hooks(
    trial: Any,
    *,
    store: TrustedControlStore,
    runtime: ActiveAttemptRuntime,
) -> None:
    """Attach mandatory `START` (capability preflight), `AGENT_END` (freeze), `VERIFICATION_START` (Hop-1), and `END`/`CANCEL` (lease release) hooks."""

    async def _on_trial_start(_event: TrialHookEvent) -> None:
        if runtime.record.is_regrade:
            return
        agent_env = getattr(trial, "agent_environment", None)
        if agent_env is not None and not isinstance(
            agent_env, FreezeCapableEnvironment
        ):
            raise TrustedConfigError(
                f"Environment {type(agent_env).__name__} lacks FreezeCapableEnvironment support; refusing unsealed agent launch",
                code="missing_freeze_capability",
            )

    async def _on_agent_end(_event: TrialHookEvent) -> None:
        if runtime.record.is_regrade:
            return
        await freeze_environment_at_agent_end(
            env=trial.agent_environment,
            store=store,
            runtime=runtime,
        )

    async def _on_verification_start(_event: TrialHookEvent) -> None:
        if runtime.freeze_status != "ok" or runtime.frozen_manifest is None:
            return
        try:
            runtime.hop1_verified_submission = reconcile_hop1_on_host(
                artifacts_dir=trial.paths.artifacts_dir,
                frozen=runtime.frozen_manifest,
                expected_repo_aliases=set(runtime.start_ref.writable_repo_roots),
                expected_artifact_excludes=runtime.start_ref.excluded_untracked_dirs,
                lock_readonly=True,
            )
            runtime.hop1_error = None
        except ArtifactTransferError as exc:
            runtime.hop1_verified_submission = None
            runtime.hop1_error = f"{exc.code}:{exc}"

    async def _on_trial_end(_event: TrialHookEvent) -> None:
        t_checksum = ""
        res_obj = getattr(trial, "result", None)
        if res_obj is not None:
            t_checksum = str(getattr(res_obj, "task_checksum", "") or "")
        store.finalize_attempt_lease(
            runtime.record.attempt_id,
            task_checksum=t_checksum or None,
        )

    cb_start: HookCallback = _on_trial_start
    cb_end: HookCallback = _on_agent_end
    cb_ver: HookCallback = _on_verification_start
    cb_fin: HookCallback = _on_trial_end
    trial.add_hook(TrialEvent.START, cb_start)
    trial.add_hook(TrialEvent.AGENT_END, cb_end)
    trial.add_hook(TrialEvent.VERIFICATION_START, cb_ver)
    trial.add_hook(TrialEvent.END, cb_fin)
    trial.add_hook(TrialEvent.CANCEL, cb_fin)


_STAGE_FROM_FILE_PY = r"""
import base64, hashlib, json, os, shutil, stat, sys
from pathlib import Path

bundle_path = Path(sys.argv[1]).resolve()
payload = json.loads(bundle_path.read_text(encoding="utf-8"))
groot = bundle_path.parent.parent
tmp_root = groot.parent.resolve()
def sha256_b(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _snapshot_shared_dir(d: Path) -> dict:
    if not d.exists() or d.is_symlink() or not d.is_dir():
        return {"exists": False, "entries": {}}
    entries = {}
    for folder, dirs, fnames in os.walk(d, followlinks=False):
        parent = Path(folder)
        for sd in list(dirs):
            sdp = parent / sd
            rel_d = sdp.relative_to(d).as_posix()
            if sdp.is_symlink():
                entries[rel_d] = "sym:" + sha256_b(os.readlink(sdp).encode("utf-8", "surrogateescape"))
                dirs.remove(sd)
            else:
                entries[rel_d] = "dir"
        for fn in sorted(fnames):
            fp = parent / fn
            rel_f = fp.relative_to(d).as_posix()
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                entries[rel_f] = "sym:" + sha256_b(os.readlink(fp).encode("utf-8", "surrogateescape"))
            elif stat.S_ISREG(st.st_mode):
                entries[rel_f] = "reg:" + sha256_b(fp.read_bytes())
    return {"exists": True, "entries": entries}

pre_tmp_entries = sorted(
    p.name
    for p in tmp_root.iterdir()
    if p.resolve() != groot.resolve()
)
sandbox_root = tmp_root.parent.resolve()
shared_watch_rels = (
    "workspace",
    "companions",
    "inputs",
    "tests",
    "solution",
    "logs/agent",
    "logs/verifier",
    "logs/artifacts",
)
pre_shared = {
    rel: _snapshot_shared_dir(sandbox_root / rel)
    for rel in shared_watch_rels
}
pre_root_entries = sorted(p.name for p in sandbox_root.iterdir())
(bundle_path.parent / "pre_tmp_entries.json").write_text(
    json.dumps(pre_tmp_entries), encoding="utf-8"
)
(bundle_path.parent / "pre_shared_state.json").write_text(
    json.dumps({"dirs": pre_shared, "root_entries": pre_root_entries}),
    encoding="utf-8",
)
for sub in (
    "workspace",
    "companions",
    "inputs",
    "tests",
    "solution",
    "artifacts",
    "logs",
    "logs/agent",
    "logs/verifier",
    "build",
    "tmp",
    "home",
    "cache",
    "config",
    "data",
    "state",
    "run",
    "probe",
    "reports",
):
    (groot / sub).mkdir(parents=True, exist_ok=True)
    os.chmod(groot / sub, 0o777)

def canonical_sha(obj) -> str:
    return sha256_b(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))

def write_and_verify_tree(base: Path, files_b64: dict, modes: dict, expected_digest: str, readonly: bool = False):
    base.mkdir(parents=True, exist_ok=True)
    for rel, b64 in sorted(files_b64.items()):
        fp = base / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = base64.b64decode(b64.encode("ascii"))
        m = modes.get(rel, "100644")
        if m == "120000":
            os.symlink(raw.decode("utf-8", "surrogateescape"), fp)
        else:
            fp.write_bytes(raw)
            os.chmod(fp, (0o555 if m == "100755" else 0o444) if readonly else (0o755 if m == "100755" else 0o644))
        if not readonly and payload.get("writer_uid") is not None:
            os.chown(fp, payload["writer_uid"], payload["writer_uid"], follow_symlinks=False)
    actual = {}
    for folder, dirs, fnames in os.walk(base, followlinks=False):
        parent = Path(folder)
        if not readonly:
            os.chmod(parent, 0o777)
        for d in list(dirs):
            dp = parent / d
            if dp.is_symlink():
                rel_d = dp.relative_to(base).as_posix()
                actual[rel_d] = [sha256_b(os.readlink(dp).encode("utf-8", "surrogateescape")), "120000"]
                dirs.remove(d)
        for fn in sorted(fnames):
            fp = parent / fn
            rel_f = fp.relative_to(base).as_posix()
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                actual[rel_f] = [sha256_b(os.readlink(fp).encode("utf-8", "surrogateescape")), "120000"]
            else:
                mode_s = "100755" if (st.st_mode & 0o111) else "100644"
                actual[rel_f] = [sha256_b(fp.read_bytes()), mode_s]
    if canonical_sha(actual) != expected_digest:
        raise RuntimeError(f"Staged tree digest mismatch at {base}")
    if readonly:
        for folder, _, _ in os.walk(base, topdown=False):
            os.chmod(folder, 0o555)

if payload.get("inputs_b64"):
    write_and_verify_tree(groot / "inputs", payload["inputs_b64"], {}, payload["expected_inputs_digest"], readonly=True)

for alias, files_b64 in sorted(payload["repo_trees_b64"].items()):
    target = (groot / "workspace") if alias == "primary" else (groot / "companions" / alias)
    write_and_verify_tree(
        target,
        files_b64,
        payload["repo_modes"].get(alias, {}),
        payload["expected_repo_digests"][alias],
        readonly=False,
    )

for calias, cfiles_b64 in sorted(payload["readonly_companions_b64"].items()):
    if calias in payload["repo_trees_b64"]:
        continue
    write_and_verify_tree(
        groot / "companions" / calias,
        cfiles_b64,
        payload.get("readonly_companion_modes", {}).get(calias, {}),
        payload["expected_companion_digests"][calias],
        readonly=True,
    )

(groot / "probe" / "swe_hb_pytest_plugin.py").write_text(payload["pytest_plugin_src"], encoding="utf-8")
os.chmod(groot / "companions", 0o755)
os.chmod(groot / "probe" / "swe_hb_pytest_plugin.py", 0o444)
os.chmod(groot / "probe", 0o555)
print("STAGED_OK")
"""

_SCAN_BUILT_ARTIFACTS_PY = r"""
import hashlib, json, os, sys
from pathlib import Path

bundle_path = Path(sys.argv[1]).resolve()
payload = json.loads(bundle_path.read_text(encoding="utf-8"))
groot = bundle_path.parent.parent
ws_root = (groot / "workspace").resolve()
comp_root = (groot / "companions").resolve()

staged_primary = payload["repo_trees_b64"].get("primary", {})
import base64
staged_sha = {
    f"primary:{rel}": hashlib.sha256(base64.b64decode(b64.encode("ascii"))).hexdigest()
    for rel, b64 in staged_primary.items()
}
for alias, fmap in payload["repo_trees_b64"].items():
    if alias == "primary":
        continue
    for rel, b64 in fmap.items():
        staged_sha[f"companion:{alias}/{rel}"] = hashlib.sha256(base64.b64decode(b64.encode("ascii"))).hexdigest()

built = {}
if ws_root.is_dir():
    for fp in ws_root.rglob("*"):
        if fp.is_file() and not fp.is_symlink():
            rel = fp.relative_to(ws_root).as_posix()
            k = f"primary:{rel}"
            d = hashlib.sha256(fp.read_bytes()).hexdigest()
            if staged_sha.get(k) != d:
                built[k] = d
if comp_root.is_dir():
    for fp in comp_root.rglob("*"):
        if fp.is_file() and not fp.is_symlink():
            rel = fp.relative_to(comp_root).as_posix()
            k = f"companion:{rel}"
            if k in staged_sha or any(rel.startswith(f"{a}/") for a in payload["repo_trees_b64"] if a != "primary"):
                d = hashlib.sha256(fp.read_bytes()).hexdigest()
                if staged_sha.get(k) != d:
                    built[k] = d
print(json.dumps(built, sort_keys=True))
"""

_PYTEST_PROBE_PLUGIN_PY = (
    Path(__file__).with_name("portable_ast.py").read_text(encoding="utf-8")
    + r"""
import ast, copy, hashlib, io, json, os, re, sys, tokenize
from collections import deque
import pytest
from pathlib import Path, PurePosixPath

def _decode_py_bytes_strict(raw):
    if b"\x00" in raw:
        return None
    try:
        enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        return raw.decode(enc)
    except (SyntaxError, LookupError, UnicodeDecodeError):
        return None

_EVENTS = []
_COLLECT_LOADED = {}
_FAILURE_DETAILS = {}
_COLLECTED_DIGESTS = {}
_DISPLAY_IDS = {}

# These absolute file paths must also work on Python 3.8, before Path.is_relative_to.
def _test_id_map(items, ws_root):
    # Map the collected module's own absolute path in a parameter to its workspace path.
    display = {}
    owners = {}
    for item in items:
        raw = item.nodeid
        public = raw
        head, sep, param = raw.partition("[")
        rel = head.partition("::")[0]
        if sep and param.endswith("]") and rel.endswith(".py"):
            source = ws_root / rel
            path = getattr(item, "path", None)
            if (
                path is not None and ws_root in source.parents
                and source.resolve() == source == Path(path).resolve()
                and not Path(rel).is_absolute() and Path(rel).as_posix() == rel
                and param.startswith(str(source))
                and re.fullmatch(r"(?::[\w.]+)?\]", param[len(str(source)):])
            ):
                public = head + "[/workspace/" + rel + param[len(str(source)):]
        if owners.setdefault(public, raw) != raw:
            raise ValueError("Ambiguous workspace-relative pytest parameter")
        display[raw] = public
    return display

_DEDICATED_TEST_DIRS = frozenset(
    {
        "test",
        "tests",
        "__tests__",
        "spec",
        "specs",
        "itest",
        "itests",
        "unittest",
        "unittests",
        "testing",
        "testdata",
        "fixtures",
        "__fixtures__",
        "__snapshots__",
    }
)

def _is_excl_test_path(relpath: str) -> bool:
    posix = PurePosixPath(relpath)
    parts_lower = [p.lower() for p in posix.parts[:-1]]
    if any(p in _DEDICATED_TEST_DIRS for p in parts_lower):
        return True
    name_lower = posix.name.lower()
    stem_lower = posix.stem.lower()
    if name_lower == "conftest.py" or name_lower.startswith(("test_", "tb_eval_")) or stem_lower.endswith(
        ("_test", "_tests", ".test", ".spec", "_spec")
    ):
        return True
    return bool(posix.stem.endswith(("Test", "Tests", "IT", "Spec")))

def _strip_fn_docstring(fn_node):
    cleaned = copy.deepcopy(fn_node)
    if cleaned.body:
        first_stmt = cleaned.body[0]
        if (
            isinstance(first_stmt, ast.Expr)
            and isinstance(getattr(first_stmt, "value", None), ast.Constant)
            and isinstance(first_stmt.value.value, str)
        ):
            cleaned.body = cleaned.body[1:] or [ast.Pass()]
    return cleaned

def _unwind_py_call_chain(func_node):
    parts_rev = []
    cur = func_node
    while True:
        if isinstance(cur, ast.Attribute):
            if not cur.attr:
                return None
            parts_rev.append(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Call):
            cur = cur.func
        elif isinstance(cur, ast.Name):
            if not cur.id:
                return None
            parts_rev.append(cur.id)
            break
        else:
            return None
    parts_rev.reverse()
    return tuple(parts_rev)

def _collect_fn_param_names(fn_node):
    names = set()
    for arg in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs):
        if arg.arg:
            names.add(arg.arg)
    if fn_node.args.vararg and fn_node.args.vararg.arg:
        names.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg and fn_node.args.kwarg.arg:
        names.add(fn_node.args.kwarg.arg)
    return names

def _collect_fn_local_import_nodes(stmts):
    found = []
    for st in stmts:
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            found.append(st)
        elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        else:
            for child_field in ("body", "orelse", "finalbody"):
                sub_list = getattr(st, child_field, None)
                if isinstance(sub_list, list):
                    found.extend(_collect_fn_local_import_nodes(sub_list))
            handlers = getattr(st, "handlers", None)
            if isinstance(handlers, list):
                for h in handlers:
                    h_body = getattr(h, "body", None)
                    if isinstance(h_body, list):
                        found.extend(_collect_fn_local_import_nodes(h_body))
            cases = getattr(st, "cases", None)
            if isinstance(cases, list):
                for mc in cases:
                    c_body = getattr(mc, "body", None)
                    if isinstance(c_body, list):
                        found.extend(_collect_fn_local_import_nodes(c_body))
    return found

def _extract_py_assert_and_scoped_calls(fn_node):
    has_direct = False
    bare_calls = set()
    chain_calls = set()
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assert):
            has_direct = True
        elif isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                cname = func.id
                if cname in {"fail"} or cname.startswith("assert"):
                    has_direct = True
                elif cname:
                    bare_calls.add(cname)
            elif isinstance(func, ast.Attribute):
                attr = func.attr
                if attr in {"raises", "fail", "warns"} or attr.startswith("assert"):
                    has_direct = True
                else:
                    chain = _unwind_py_call_chain(func)
                    if chain is not None and len(chain) >= 2:
                        chain_calls.add(chain)
    local_imps = _collect_fn_local_import_nodes(fn_node.body)
    param_names = _collect_fn_param_names(fn_node)
    return has_direct, bare_calls, chain_calls, local_imps, param_names

def _resolve_py_test_import_target(cur_rel, mod_name, level, available_rels):
    cur_parts = PurePosixPath(cur_rel).parts[:-1]
    if level >= 1:
        up = level - 1
        base_parts = cur_parts[: max(0, len(cur_parts) - up)] if up <= len(cur_parts) else ()
        mod_parts = tuple(p for p in (mod_name or "").split(".") if p)
        rel_parts = (*base_parts, *mod_parts)
        if not rel_parts:
            return None
        for cand in ("/".join(rel_parts) + ".py", "/".join((*rel_parts, "__init__.py"))):
            if cand in available_rels:
                return cand
        return None
    if mod_name is None or not mod_name:
        return None
    mod_parts = tuple(p for p in mod_name.split(".") if p)
    if not mod_parts:
        return None
    for cand in (
        "/".join(mod_parts) + ".py",
        "/".join((*mod_parts, "__init__.py")),
        "/".join((*cur_parts, *mod_parts)) + ".py",
        "/".join((*cur_parts, *mod_parts, "__init__.py")),
    ):
        if cand in available_rels:
            return cand
    return None

def _index_py_import_stmt(node, *, cur_rel, helper_rels_present, s_imp, m_imp, st_imp):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname is not None:
                t_rel = _resolve_py_test_import_target(cur_rel, alias.name, 0, helper_rels_present)
                if t_rel is not None:
                    m_imp[alias.asname] = t_rel
            else:
                parts = [p for p in alias.name.split(".") if p]
                for plen in range(1, len(parts) + 1):
                    pref = ".".join(parts[:plen])
                    p_rel = _resolve_py_test_import_target(cur_rel, pref, 0, helper_rels_present)
                    if p_rel is not None:
                        m_imp[pref] = p_rel
    elif isinstance(node, ast.ImportFrom):
        t_rel = _resolve_py_test_import_target(cur_rel, node.module, node.level, helper_rels_present)
        for alias in node.names:
            if t_rel is not None:
                if alias.name == "*":
                    st_imp.append(t_rel)
                else:
                    s_imp[alias.asname or alias.name] = (t_rel, alias.name)
            if alias.name != "*":
                sub_mod = f"{node.module}.{alias.name}" if node.module is not None else alias.name
                sub_t = _resolve_py_test_import_target(cur_rel, sub_mod, node.level, helper_rels_present)
                if sub_t is not None:
                    m_imp[alias.asname or alias.name] = sub_t

def _compute_session_test_digests(items):
    groot_s = os.environ.get("SWE_HARBOR_GROUP_ROOT", "")
    ws_root = (Path(groot_s).resolve() / "workspace").resolve() if groot_s else Path.cwd().resolve()
    py_sources = {}
    helper_rels = set()
    if ws_root.is_dir():
        for fp in sorted(ws_root.rglob("*.py")):
            if fp.is_file() and not fp.is_symlink():
                rel = fp.resolve().relative_to(ws_root).as_posix()
                if _is_excl_test_path(rel):
                    dec_txt = _decode_py_bytes_strict(fp.read_bytes())
                    if dec_txt is not None:
                        py_sources[rel] = dec_txt
                        helper_rels.add(rel)
    for item in items:
        raw_p = getattr(item, "path", None) or getattr(item, "fspath", None)
        if raw_p is not None:
            fp = Path(str(raw_p)).resolve()
            if fp.is_file():
                rel = fp.relative_to(ws_root).as_posix() if ws_root in fp.parents else item.nodeid.split("::", 1)[0]
                if rel not in py_sources:
                    dec_txt = _decode_py_bytes_strict(fp.read_bytes())
                    if dec_txt is not None:
                        py_sources[rel] = dec_txt
                        if _is_excl_test_path(rel):
                            helper_rels.add(rel)

    parsed_mods = {}
    for rel, text in sorted(py_sources.items()):
        try:
            parsed_mods[rel] = ast.parse(text)
        except SyntaxError:
            continue
    cases = unittest_classes(parsed_mods)
    helper_rels_present = set(parsed_mods) & helper_rels
    defs = {}
    test_defs = {}
    class_bases = {}
    sym_imports = {}
    mod_imports = {}
    star_imports = {}

    def _build_fn_entry(rel_p, fn_n):
        cleaned = _strip_fn_docstring(fn_n)
        dumped = portable_ast_dump(cleaned)
        direct, bare_c, chain_c, loc_nodes, p_names = _extract_py_assert_and_scoped_calls(cleaned)
        ls_imp = {}
        lm_imp = {}
        lst_imp = []
        for lnode in loc_nodes:
            _index_py_import_stmt(
                lnode,
                cur_rel=rel_p,
                helper_rels_present=helper_rels_present,
                s_imp=ls_imp,
                m_imp=lm_imp,
                st_imp=lst_imp,
            )
        rebound = set(ls_imp) | {k.split(".", 1)[0] for k in lm_imp}
        eff_params = p_names - rebound
        return (dumped, direct, bare_c, chain_c, ls_imp, lm_imp, lst_imp, eff_params)

    for rel, mod in sorted(parsed_mods.items()):
        is_helper_mod = rel in helper_rels_present
        s_imp = {}
        m_imp = {}
        st_imp = []
        for node in mod.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                _index_py_import_stmt(
                    node,
                    cur_rel=rel,
                    helper_rels_present=helper_rels_present,
                    s_imp=s_imp,
                    m_imp=m_imp,
                    st_imp=st_imp,
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                entry = _build_fn_entry(rel, node)
                k = (rel, "", node.name)
                if is_helper_mod:
                    defs[k] = entry
                if node.name.startswith("test"):
                    test_defs[k] = entry
            elif isinstance(node, ast.ClassDef):
                classes = [(node, node.name, node.name.startswith("Test") or (rel, node.name) in cases)]
                while classes:
                    cls, qualified, collected = classes.pop()
                    class_bases[(rel, qualified)] = [b.id for b in cls.bases if isinstance(b, ast.Name)]
                    for elem in cls.body:
                        if isinstance(elem, ast.ClassDef):
                            classes.append((elem, f"{qualified}::{elem.name}", collected and elem.name.startswith("Test")))
                        elif isinstance(elem, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            entry_m = _build_fn_entry(rel, elem)
                            km = (rel, qualified, elem.name)
                            if is_helper_mod:
                                defs[km] = entry_m
                            if collected and elem.name.startswith("test"):
                                test_defs[km] = entry_m
        sym_imports[rel] = s_imp
        mod_imports[rel] = m_imp
        star_imports[rel] = st_imp

    for rel, child, parent, name in inherited_unittest_methods(cases, parsed_mods):
        test_defs[(rel, child, name)] = test_defs[(rel, parent, name)]
    all_callable_entries = {**defs, **test_defs}
    methods_by_class = {}
    for d_key in defs:
        if d_key[1]:
            methods_by_class.setdefault((d_key[0], d_key[1]), []).append(d_key)

    def _add_class_method_edge(target_rel, target_cls, meth_name, out_edges):
        cand_classes = [(target_rel, target_cls)]
        seen_c = {(target_rel, target_cls)}
        idx_c = 0
        while idx_c < len(cand_classes):
            c_rel, cur_c = cand_classes[idx_c]
            idx_c += 1
            if (c_rel, cur_c, meth_name) in defs:
                out_edges.add((c_rel, cur_c, meth_name))
                return
            for b_c in class_bases.get((c_rel, cur_c), ()):
                if (c_rel, b_c) in class_bases and (c_rel, b_c) not in seen_c:
                    seen_c.add((c_rel, b_c))
                    cand_classes.append((c_rel, b_c))
                elif b_c in (sym_imports.get(c_rel) or {}):
                    imp_r, imp_c = sym_imports[c_rel][b_c]
                    if (imp_r, imp_c) not in seen_c:
                        seen_c.add((imp_r, imp_c))
                        cand_classes.append((imp_r, imp_c))

    edges = {}
    for src_key, entry in all_callable_entries.items():
        rel, cls_name, _ = src_key
        _, _, bare_c, chain_c, ls_imp, lm_imp, lst_imp, shadowed_params = entry
        out_edges = set()
        base_s = sym_imports.get(rel) or {}
        base_m = mod_imports.get(rel) or {}
        eff_s = {k: v for k, v in base_s.items() if k not in shadowed_params}
        eff_s.update(ls_imp)
        eff_m = {k: v for k, v in base_m.items() if k.split(".", 1)[0] not in shadowed_params}
        eff_m.update(lm_imp)
        eff_st = [*(star_imports.get(rel) or ()), *lst_imp]

        for cname in bare_c:
            if cname in shadowed_params:
                continue
            if (rel, "", cname) in defs:
                out_edges.add((rel, "", cname))
            elif (rel, cname) in methods_by_class:
                out_edges.update(methods_by_class[(rel, cname)])
            elif cname in eff_s:
                t_rel, orig_name = eff_s[cname]
                if (t_rel, "", orig_name) in defs:
                    out_edges.add((t_rel, "", orig_name))
                elif (t_rel, orig_name) in methods_by_class:
                    out_edges.update(methods_by_class[(t_rel, orig_name)])
            else:
                star_hits = [(t_rel, "", cname) for t_rel in eff_st if (t_rel, "", cname) in defs]
                if len(star_hits) == 1:
                    out_edges.add(star_hits[0])

        for chain in chain_c:
            root_id = chain[0]
            if root_id in {"self", "cls"} and cls_name and len(chain) == 2:
                _add_class_method_edge(rel, cls_name, chain[1], out_edges)
                continue
            if root_id in shadowed_params:
                continue
            matched_mod_prefix = False
            for plen in range(len(chain) - 1, 0, -1):
                pref = ".".join(chain[:plen])
                if pref in eff_m:
                    matched_mod_prefix = True
                    t_rel = eff_m[pref]
                    tail = chain[plen:]
                    while len(tail) >= 2:
                        t_mod_m = mod_imports.get(t_rel) or {}
                        sub_hit = False
                        for sub_len in range(len(tail) - 1, 0, -1):
                            sub_pref = ".".join(tail[:sub_len])
                            if sub_pref in t_mod_m:
                                t_rel = t_mod_m[sub_pref]
                                tail = tail[sub_len:]
                                sub_hit = True
                                break
                        if not sub_hit:
                            break
                    if len(tail) == 1:
                        fn_n = tail[0]
                        if (t_rel, "", fn_n) in defs:
                            out_edges.add((t_rel, "", fn_n))
                        elif (t_rel, fn_n) in methods_by_class:
                            out_edges.update(methods_by_class[(t_rel, fn_n)])
                        elif fn_n in (sym_imports.get(t_rel) or {}):
                            r2, orig2 = sym_imports[t_rel][fn_n]
                            if (r2, "", orig2) in defs:
                                out_edges.add((r2, "", orig2))
                            elif (r2, orig2) in methods_by_class:
                                out_edges.update(methods_by_class[(r2, orig2)])
                    elif len(tail) == 2:
                        _add_class_method_edge(t_rel, tail[0], tail[1], out_edges)
                    break
            if matched_mod_prefix:
                continue
            if len(chain) == 2:
                base_id, attr = chain
                if (rel, base_id, attr) in defs or (rel, base_id) in class_bases:
                    _add_class_method_edge(rel, base_id, attr, out_edges)
                elif base_id in eff_s:
                    t_rel, orig_cls = eff_s[base_id]
                    _add_class_method_edge(t_rel, orig_cls, attr, out_edges)
        edges[src_key] = out_edges

    digests = {}
    for t_key, t_entry in sorted(test_defs.items()):
        rel, cls_name, fn_name = t_key
        visited = {t_key}
        q = deque(sorted(edges.get(t_key, ())))
        helper_pairs = []
        has_assert = bool(t_entry[1])
        while q:
            cur = q.popleft()
            if cur in visited or cur not in defs:
                continue
            visited.add(cur)
            h_dumped = defs[cur][0]
            h_direct = defs[cur][1]
            if h_direct:
                has_assert = True
            h_rel, h_cls, h_fn = cur
            h_id = f"{h_rel}::{h_cls}::{h_fn}" if h_cls else f"{h_rel}::{h_fn}"
            helper_pairs.append([h_id, h_dumped])
            for nxt in sorted(edges.get(cur, ())):
                if nxt not in visited:
                    q.append(nxt)
        helper_pairs.sort(key=lambda pair: pair[0])
        if helper_pairs:
            digest_src = json.dumps({"fn": t_entry[0], "helpers": helper_pairs}, sort_keys=True, separators=(",", ":"))
        else:
            digest_src = t_entry[0]
        d_sha = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()
        full_id = f"{rel}::{cls_name}::{fn_name}" if cls_name else f"{rel}::{fn_name}"
        digests[full_id] = {"ast_sha256": d_sha, "has_assertion": has_assert}
    return digests, ws_root

def pytest_collection_modifyitems(session, config, items):
    digests_by_id, ws_root = _compute_session_test_digests(items)
    _DISPLAY_IDS.update(_test_id_map(items, ws_root))
    for item in items:
        base_nid = item.nodeid.split("[", 1)[0]
        info = digests_by_id.get(base_nid)
        if info is None:
            raw_p = getattr(item, "path", None) or getattr(item, "fspath", None)
            if raw_p is not None:
                fp = Path(str(raw_p)).resolve()
                if ws_root in fp.parents:
                    rel = fp.relative_to(ws_root).as_posix()
                    tail = "::".join(base_nid.split("::")[1:])
                    info = digests_by_id.get(f"{rel}::{tail}" if tail else rel)
        if info is None and item.nodeid.endswith(".txt"):
            # Pytest collects one file-backed doctest per text file. Bind the complete file.
            from _pytest.doctest import DoctestItem
            if isinstance(item, DoctestItem):
                fp = Path(str(item.fspath)).resolve()
                if ws_root in fp.parents and fp.name.startswith("test") and fp.suffix == ".txt":
                    rel = fp.relative_to(ws_root).as_posix()
                    if (item.nodeid == rel + "::" + fp.name and _is_excl_test_path(rel)
                            and Path(item.dtest.filename).resolve() == fp and item.dtest.examples):
                        info = {"ast_sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
                                "has_assertion": any(ex.want for ex in item.dtest.examples)}
        if info is not None:
            # R12: Record ONLY exact collected `item.nodeid` (NEVER base function alias for parameterized items)!
            _COLLECTED_DIGESTS[_DISPLAY_IDS[item.nodeid]] = dict(info)

def pytest_collectreport(report):
    if report.failed:
        nid = getattr(report, "nodeid", "") or "root"
        event = {"id": f"<collect>::{nid}", "when": "collect", "status": "error"}
        missing = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", report.longreprtext)
        if missing:
            event["missing_module"] = missing.group(1)
        _EVENTS.append(event)
        groot_s = os.environ.get("SWE_HARBOR_GROUP_ROOT", "")
        if groot_s and nid:
            cand = Path(groot_s).resolve() / "workspace" / nid
            if cand.is_file():
                _COLLECT_LOADED[f"primary:{nid}"] = hashlib.sha256(cand.read_bytes()).hexdigest()

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None:
        exc_type = call.excinfo.typename
        is_assert = bool(
            call.when == "call"
            and (
                isinstance(call.excinfo.value, AssertionError)
                or exc_type in ("AssertionError", "Failed")
            )
        )
        _FAILURE_DETAILS[_DISPLAY_IDS.get(item.nodeid, item.nodeid)] = {
            "when": call.when,
            "exc_type": str(exc_type),
            "is_assertion": is_assert,
        }

def pytest_runtest_logreport(report):
    case_id = _DISPLAY_IDS.get(report.nodeid, report.nodeid)
    if report.when == "call":
        st = "pass" if report.passed else ("skip" if report.skipped else "fail")
        _EVENTS.append({"id": case_id, "when": "call", "status": st})
    elif report.when in ("setup", "teardown") and (report.failed or report.skipped):
        st = "skip" if report.skipped else ("error" if report.when == "setup" else "fail")
        _EVENTS.append({"id": case_id, "when": report.when, "status": st})

def _record_runtime_path(fp: Path, ws_root: Path, comp_root: Path, loaded: dict):
    try:
        rp = fp.resolve()
        if not rp.is_file():
            return
        if ws_root in rp.parents:
            rel = rp.relative_to(ws_root).as_posix()
            d = hashlib.sha256(rp.read_bytes()).hexdigest()
            loaded[f"primary:{rel}"] = d
        elif comp_root in rp.parents:
            rel = rp.relative_to(comp_root).as_posix()
            d = hashlib.sha256(rp.read_bytes()).hexdigest()
            loaded[f"companion:{rel}"] = d
    except Exception:
        pass

def pytest_sessionfinish(session, exitstatus):
    out_path = os.environ.get("SWE_HARBOR_REPORT_PATH")
    if not out_path:
        return
    groot_s = os.environ.get("SWE_HARBOR_GROUP_ROOT", "")
    groot = Path(groot_s).resolve() if groot_s else None
    loaded = dict(_COLLECT_LOADED)
    mapped_binaries = {}
    if groot is not None and groot.is_dir():
        ws_root = (groot / "workspace").resolve()
        comp_root = (groot / "companions").resolve()
        # 1. Record Python/C-extension modules actually imported into `sys.modules` (`B14`)
        for _mod_name, mod in list(sys.modules.items()):
            f_attr = getattr(mod, "__file__", None)
            if f_attr:
                _record_runtime_path(Path(f_attr), ws_root, comp_root, loaded)
        # 2. Record shared libraries actually memory-mapped by the OS kernel (`/proc/self/maps`),
        #    NEVER enumerating unopened `.so` files sitting on disk (`B14`)!
        maps_p = Path("/proc/self/maps")
        if maps_p.is_file():
            try:
                for ln in maps_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = ln.split(None, 5)
                    if len(parts) == 6 and "x" in parts[1] and parts[5].startswith("/"):
                        binary = Path(parts[5].strip())
                        if binary.stat().st_ino == int(parts[4]):
                            _record_runtime_path(binary, ws_root, comp_root, mapped_binaries)
                loaded.update(mapped_binaries)
            except Exception:
                pass
    doc = {
        "schema": "swe_harbor_report.v1",
        "attempt_id": os.environ.get("SWE_HARBOR_ATTEMPT_ID", ""),
        "run_generation": int(os.environ.get("SWE_HARBOR_RUN_GENERATION", "0") or 0),
        "plan_sha256": os.environ.get("SWE_HARBOR_PLAN_SHA256", ""),
        "group_id": os.environ.get("SWE_HARBOR_GROUP_ID", ""),
        "step_idx": int(os.environ.get("SWE_HARBOR_STEP_IDX", "-1") or -1),
        "repo_alias": os.environ.get("SWE_HARBOR_REPO_ALIAS", ""),
        "step_nonce": os.environ.get("SWE_HARBOR_STEP_NONCE", ""),
        "session_finished": True,
        "collect_only": bool(getattr(session.config.option, "collectonly", False)),
        "exitstatus": int(exitstatus),
        "events": _EVENTS,
        "failure_details": _FAILURE_DETAILS,
        "collected_test_digests": _COLLECTED_DIGESTS,
        "loaded_sources": loaded,
        "mapped_binaries": mapped_binaries,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
"""
)

_CLEANUP_GROUP_PY = r"""
import hashlib, json, os, shutil, signal, stat, sys, time
from pathlib import Path

groot = Path(sys.argv[1]).resolve()
token = sys.argv[2]
pre_tmp_path = groot / "control" / "pre_tmp_entries.json"
pre_tmp_set = set(json.loads(pre_tmp_path.read_text(encoding="utf-8"))) if pre_tmp_path.is_file() else None
pre_shared_path = groot / "control" / "pre_shared_state.json"
raw_pre_shared = json.loads(pre_shared_path.read_text(encoding="utf-8")) if pre_shared_path.is_file() else {}
if isinstance(raw_pre_shared, dict) and "dirs" in raw_pre_shared:
    pre_shared = raw_pre_shared.get("dirs") or {}
    pre_root_set = set(raw_pre_shared.get("root_entries") or ())
else:
    pre_shared = raw_pre_shared if isinstance(raw_pre_shared, dict) else {}
    pre_root_set = None

def _find_group_pids():
    found = []
    if not Path("/proc").is_dir():
        return found
    my_pid = os.getpid()
    my_uid = os.getuid()
    token_b = f"_SWE_HB_GROUP_TOKEN={token}".encode("utf-8")
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            if entry.stat().st_uid != my_uid:
                continue
            st_txt = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rp = st_txt.rfind(")")
            if rp != -1 and len(st_txt) > rp + 2 and st_txt[rp + 2] == "Z":
                continue
            env_b = (entry / "environ").read_bytes()
            if token_b in env_b:
                found.append(pid)
                continue
            cwd_p = Path(os.readlink(entry / "cwd")).resolve()
            if cwd_p == groot or groot in cwd_p.parents:
                found.append(pid)
        except Exception:
            pass
    return found

deadline = time.monotonic() + 5.0
while True:
    pids = _find_group_pids()
    if not pids:
        break
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    if time.monotonic() >= deadline:
        rem = _find_group_pids()
        if rem:
            raise RuntimeError(f"Surviving group processes after cleanup: {rem}")
        break
    time.sleep(0.015)

def _rm_tree_strict(target: Path):
    # R6: NEVER chmod regular files during cleanup so any external hardlinked inode keeps its exact permissions!
    if target.is_symlink() or target.is_file():
        target.unlink()
        return
    if not target.exists():
        return
    for folder, _, _ in os.walk(target, topdown=False):
        dp = Path(folder)
        if not dp.is_symlink():
            os.chmod(dp, 0o700)
    shutil.rmtree(target)

def _sha256_b(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

tmp_root = groot.parent.resolve()
sandbox_root = tmp_root.parent.resolve()
unrecoverable_pollution = []
if pre_root_set is not None and sandbox_root.is_dir():
    for r_item in list(sandbox_root.iterdir()):
        if r_item.name not in pre_root_set:
            _rm_tree_strict(r_item)
            if r_item.exists() or r_item.is_symlink():
                unrecoverable_pollution.append(f"unremovable_root_entry:{r_item.name}")
    for exp_root_name in pre_root_set:
        if not (sandbox_root / exp_root_name).exists() and not (sandbox_root / exp_root_name).is_symlink():
            unrecoverable_pollution.append(f"deleted_root_entry:{exp_root_name}")
for rel, snap in sorted(pre_shared.items()):
    sd = sandbox_root / rel
    if not snap.get("exists"):
        if sd.exists() or sd.is_symlink():
            _rm_tree_strict(sd)
            if sd.exists() or sd.is_symlink():
                unrecoverable_pollution.append(f"unremovable_shared_dir:{rel}")
        continue
    if not sd.is_dir() or sd.is_symlink():
        unrecoverable_pollution.append(f"missing_or_symlink_shared_dir:{rel}")
        continue
    orig_entries = snap.get("entries") or {}
    # Remove any newly created files/dirs inside shared sandbox dir (`R4`)
    cur_paths = []
    for folder, dirs, fnames in os.walk(sd, followlinks=False):
        parent = Path(folder)
        for sub_d in list(dirs):
            sdp = parent / sub_d
            rel_d = sdp.relative_to(sd).as_posix()
            cur_paths.append((rel_d, sdp))
            if sdp.is_symlink():
                dirs.remove(sub_d)
        for fn in fnames:
            fp = parent / fn
            cur_paths.append((fp.relative_to(sd).as_posix(), fp))
    for rel_e, ep in sorted(cur_paths, key=lambda kv: len(kv[0]), reverse=True):
        if rel_e not in orig_entries:
            _rm_tree_strict(ep)
            if ep.exists() or ep.is_symlink():
                unrecoverable_pollution.append(f"unremovable_created:{rel}/{rel_e}")
    # Verify pre-existing entries were not mutated or deleted (`R4`)
    for rel_e, exp_sig in orig_entries.items():
        ep = sd / rel_e
        if not ep.exists() and not ep.is_symlink():
            unrecoverable_pollution.append(f"deleted:{rel}/{rel_e}")
            continue
        st = ep.lstat()
        if exp_sig == "dir":
            if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
                unrecoverable_pollution.append(f"mutated_dir:{rel}/{rel_e}")
        elif exp_sig.startswith("sym:"):
            if not stat.S_ISLNK(st.st_mode) or ("sym:" + _sha256_b(os.readlink(ep).encode("utf-8", "surrogateescape"))) != exp_sig:
                unrecoverable_pollution.append(f"mutated_sym:{rel}/{rel_e}")
        elif exp_sig.startswith("reg:"):
            if not stat.S_ISREG(st.st_mode) or ("reg:" + _sha256_b(ep.read_bytes())) != exp_sig:
                unrecoverable_pollution.append(f"mutated_file:{rel}/{rel_e}")

if pre_tmp_set is not None and tmp_root.is_dir():
    for item in list(tmp_root.iterdir()):
        if item.resolve() == groot:
            continue
        if item.name == ".swe_harbor_export":
            continue
        if item.name not in pre_tmp_set:
            _rm_tree_strict(item)
            if item.exists() or item.is_symlink():
                unrecoverable_pollution.append(f"unremovable_tmp:{item.name}")

_rm_tree_strict(groot)
if groot.exists():
    raise RuntimeError(f"Group root still exists after cleanup: {groot}")
if unrecoverable_pollution:
    raise RuntimeError(f"Shared sandbox state unrecoverably polluted by group: {unrecoverable_pollution}")
print("CLEANUP_OK")
"""


def _record_event_strict(
    raw_id: str,
    status: str,
    *,
    statuses_by_id: dict[str, list[TestInstanceOutcome]],
) -> None:
    tid = raw_id.strip()
    if not tid or status not in ("pass", "fail", "skip", "error"):
        return
    lit: TestInstanceOutcome = (
        "pass"
        if status == "pass"
        else ("fail" if status == "fail" else ("skip" if status == "skip" else "error"))
    )
    statuses_by_id.setdefault(tid, []).append(lit)


def _parse_junit_xml_bytes(
    xml_bytes: bytes,
    *,
    statuses_by_id: dict[str, list[TestInstanceOutcome]],
) -> bool:
    try:
        root = ET.fromstring(xml_bytes.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return False
    if root.tag not in {"testsuite", "testsuites"}:
        return False
    cases = list(root.iter("testcase"))
    if not cases:
        return False
    for tc in cases:
        cname = (tc.attrib.get("classname") or "").strip()
        name = (tc.attrib.get("name") or "").strip()
        if not name:
            return False
        full_id = f"{cname}::{name}" if cname else name
        if tc.find("error") is not None:
            st = "error"
        elif tc.find("failure") is not None:
            st = "fail"
        elif tc.find("skipped") is not None:
            st = "skip"
        else:
            st = "pass"
        _record_event_strict(full_id, st, statuses_by_id=statuses_by_id)
    return True


def _pytest_matches_junit(raw: bytes, results: dict[str, TestInstanceOutcome]) -> bool:
    """Reconcile pytest's path-style node IDs with the JUnit classname and name."""
    xml: dict[str, list[TestInstanceOutcome]] = {}
    if not _parse_junit_xml_bytes(raw, statuses_by_id=xml):
        return False
    expected: dict[str, list[TestInstanceOutcome]] = {}
    for cid, status in results.items():
        if "::" not in cid:
            continue
        file, _, test = cid.partition("::")
        if file == "<collect>":
            # pytest emits collection errors as a module name with an empty
            # JUnit classname. They cannot match a collected test function.
            if status != "error" or not test.endswith(".py") or "::" in test:
                return False
            module = test.removesuffix(".py").replace("/", ".")
            expected.setdefault(module, []).append(status)
            continue
        base, bracket, params = test.partition("[")
        *classes, name = base.split("::")
        classname = ".".join([file.removesuffix(".py").replace("/", "."), *classes])
        expected.setdefault(f"{classname}::{name}{bracket}{params}", []).append(status)
    return xml == expected and all(len(events) == 1 for events in xml.values())


def _parse_structured_stdout(
    stdout_text: str,
    *,
    statuses_by_id: dict[str, list[TestInstanceOutcome]],
    loaded_sources: dict[str, str],
) -> bool:
    """Parse structured test events from stdout without colon-truncating parameterized IDs (`B2`)."""
    saw_structured = False
    for raw_line in stdout_text.splitlines():
        ls = raw_line.strip()
        if not ls:
            continue
        if ls.startswith("SWE_HARBOR_EVENT:"):
            payload_s = ls.removeprefix("SWE_HARBOR_EVENT:").strip()
            try:
                ev = json.loads(payload_s)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict):
                saw_structured = True
                if isinstance(ev.get("id"), str) and isinstance(ev.get("status"), str):
                    _record_event_strict(
                        ev["id"], ev["status"], statuses_by_id=statuses_by_id
                    )
                if isinstance(ev.get("loaded_sources"), dict):
                    for sk, sv in ev["loaded_sources"].items():
                        if isinstance(sk, str) and isinstance(sv, str) and sk and sv:
                            loaded_sources[sk] = sv
            continue

        if ls.startswith("SWE_ARK_EVENT:"):
            # Use `rsplit(":", 1)` so colons inside `tests/test_a.py::test_x[1:2]` are NEVER truncated!
            body = ls.removeprefix("SWE_ARK_EVENT:")
            if ":" in body:
                tid_part, st_part = body.rsplit(":", 1)
                if st_part in {"pass", "fail", "skip", "error"} and tid_part.strip():
                    saw_structured = True
                    _record_event_strict(
                        tid_part, st_part, statuses_by_id=statuses_by_id
                    )
            continue

        if ls.startswith("{") and ls.endswith("}"):
            try:
                go_ev = json.loads(ls)
            except json.JSONDecodeError:
                go_ev = None
            if (
                isinstance(go_ev, dict)
                and isinstance(go_ev.get("Test"), str)
                and go_ev.get("Action") in {"pass", "fail", "skip"}
            ):
                saw_structured = True
                _record_event_strict(
                    go_ev["Test"], str(go_ev["Action"]), statuses_by_id=statuses_by_id
                )
                continue

        m_py = _PYTEST_VERBOSE_RE.match(ls)
        if m_py is not None:
            saw_structured = True
            raw_st = m_py.group("status")
            mapped = {
                "PASSED": "pass",
                "XFAIL": "pass",
                "FAILED": "fail",
                "XPASS": "fail",
                "SKIPPED": "skip",
                "ERROR": "error",
            }[raw_st]
            _record_event_strict(
                m_py.group("nodeid"), mapped, statuses_by_id=statuses_by_id
            )
            continue

        m_rs = _CARGO_TEST_RE.match(ls)
        if m_rs is not None:
            saw_structured = True
            raw_rs = m_rs.group("status")
            mapped_rs = (
                "pass" if raw_rs == "ok" else ("fail" if raw_rs == "FAILED" else "skip")
            )
            _record_event_strict(
                m_rs.group("name"), mapped_rs, statuses_by_id=statuses_by_id
            )
            continue

    return saw_structured


def _add_unambiguous_short_aliases[T](mapping: dict[str, T]) -> dict[str, T]:
    out = dict(mapping)
    short_candidates: dict[str, list[str]] = {}
    for tid in out:
        if "::" in tid:
            short_name = tid.rsplit("::", 1)[-1]
            if short_name not in out:
                short_candidates.setdefault(short_name, []).append(tid)
    for short_name, full_ids in short_candidates.items():
        if len(full_ids) == 1:
            out[short_name] = out[full_ids[0]]
    return out


_VALID_PYTEST_FAILURE_PHASES = frozenset({"setup", "call", "teardown"})


def is_valid_pytest_failure_detail(detail: Any) -> bool:
    """Validate canonical pytest failure detail entry (`when`, `is_assertion`, `exc_type`)."""
    if not isinstance(detail, dict):
        return False
    when = detail.get("when")
    is_assertion = detail.get("is_assertion")
    exc_type = detail.get("exc_type")
    if not isinstance(when, str) or when not in _VALID_PYTEST_FAILURE_PHASES:
        return False
    if not isinstance(is_assertion, bool):
        return False
    if not isinstance(exc_type, str) or not exc_type.strip():
        return False
    return not (is_assertion and when != "call")


def pytest_failure_details_match(left: Any, right: Any) -> bool:
    """Check exact agreement on `when`, `is_assertion`, `exc_type`, and full detail payload."""
    if not (
        is_valid_pytest_failure_detail(left) and is_valid_pytest_failure_detail(right)
    ):
        return False
    return bool(
        left["when"] == right["when"]
        and left["is_assertion"] is right["is_assertion"]
        and left["exc_type"] == right["exc_type"]
        and left == right
    )


def validate_and_canonicalize_pytest_failure_details(
    raw_failure_details: Any,
    *,
    collected_digests: Mapping[Any, Any],
    instance_outcomes: Mapping[Any, Any] | None = None,
    allow_valid_short_aliases: bool = True,
) -> tuple[bool, str, dict[str, dict[str, Any]]]:
    """Shared rule across report parsing, raw-report replay, and direct `decide()` (`Turn27-M1`).

    Full pytest nodeids (`path::test`) are the sole authoritative basis for `failure_details`.
    Unique short names are derived across ALL collected instances (`collected_digests`).
    Any pre-existing short name in `raw_failure_details` must uniquely resolve across collected
    instances and match its canonical full-ID detail (`when`, `is_assertion`, `exc_type`).
    """
    if not isinstance(raw_failure_details, Mapping):
        return False, "failure_details_not_dict", {}

    collected_full_ids: set[str] = set()
    short_to_collected_fulls: dict[str, list[str]] = {}
    for raw_ck in collected_digests:
        if (
            isinstance(raw_ck, str)
            and "::" in raw_ck
            and not raw_ck.startswith("<collect>::")
        ):
            collected_full_ids.add(raw_ck)
    for cid in sorted(collected_full_ids):
        short_to_collected_fulls.setdefault(cid.rsplit("::", 1)[-1], []).append(cid)

    full_details: dict[str, dict[str, Any]] = {}
    short_details: dict[str, dict[str, Any]] = {}
    for raw_fk, raw_fv in raw_failure_details.items():
        if (
            not isinstance(raw_fk, str)
            or not raw_fk.strip()
            or raw_fk != raw_fk.strip()
        ):
            return False, f"malformed_failure_detail_key:{raw_fk!r}", {}
        if raw_fk.startswith("<collect>::"):
            return False, f"collect_id_in_failure_details:{raw_fk}", {}
        if not is_valid_pytest_failure_detail(raw_fv):
            return False, f"malformed_failure_detail:{raw_fk}", {}
        if "::" in raw_fk:
            if raw_fk not in collected_full_ids:
                return False, f"uncollected_full_id_in_failure_details:{raw_fk}", {}
            if instance_outcomes is not None and str(
                instance_outcomes.get(raw_fk) or ""
            ) not in {"fail", "error"}:
                return (
                    False,
                    f"failure_detail_for_non_failing_instance:{raw_fk}",
                    {},
                )
            full_details[raw_fk] = dict(raw_fv)
        else:
            short_details[raw_fk] = dict(raw_fv)

    if instance_outcomes is not None:
        for raw_ik, raw_iv in instance_outcomes.items():
            ik = str(raw_ik)
            iv = str(raw_iv)
            if (
                iv in {"fail", "error"}
                and "::" in ik
                and not ik.startswith("<collect>::")
                and ik not in full_details
            ):
                return (
                    False,
                    f"missing_failure_details_for_failed_pytest_instance:{ik}",
                    {},
                )

    for sk, sv in short_details.items():
        cands = short_to_collected_fulls.get(sk)
        if cands is None or len(cands) == 0:
            return False, f"uncollected_short_alias_in_failure_details:{sk}", {}
        if len(cands) != 1:
            return False, f"ambiguous_short_alias_in_failure_details:{sk}", {}
        canon_full = cands[0]
        canon_fv = full_details.get(canon_full)
        if canon_fv is None:
            return (
                False,
                f"short_alias_without_full_failure_detail:{sk}->{canon_full}",
                {},
            )
        if not pytest_failure_details_match(sv, canon_fv):
            return (
                False,
                f"contradictory_short_alias_failure_detail:{sk}!={canon_full}",
                {},
            )

    canonical_out: dict[str, dict[str, Any]] = {
        fk: dict(fv) for fk, fv in sorted(full_details.items())
    }
    if allow_valid_short_aliases:
        for fk, fv in sorted(full_details.items()):
            short_nm = fk.rsplit("::", 1)[-1]
            if (
                short_nm not in canonical_out
                and len(short_to_collected_fulls.get(short_nm, ())) == 1
            ):
                canonical_out[short_nm] = dict(fv)
    return True, "ok", canonical_out


def resolve_canonical_pytest_failure_detail(
    target_id: str,
    *,
    failure_details: Mapping[Any, Any],
    collected_digests: Mapping[Any, Any],
    instance_outcomes: Mapping[Any, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve `target_id` (full nodeid or unique collected short name) solely via canonical full-ID `failure_details` (`Turn27-M1`)."""
    ok_fd, err_fd, canon_full_only = validate_and_canonicalize_pytest_failure_details(
        failure_details,
        collected_digests=collected_digests,
        instance_outcomes=instance_outcomes,
        allow_valid_short_aliases=False,
    )
    if not ok_fd:
        return None, err_fd

    collected_full_ids = {
        ck
        for ck in collected_digests
        if isinstance(ck, str) and "::" in ck and not ck.startswith("<collect>::")
    }
    if "::" in target_id:
        if target_id not in collected_full_ids:
            return None, f"uncollected_full_target:{target_id}"
        canonical_full_id = target_id
    else:
        cands = sorted(
            cid for cid in collected_full_ids if cid.rsplit("::", 1)[-1] == target_id
        )
        if not cands:
            return None, f"uncollected_short_target:{target_id}"
        if len(cands) != 1:
            return None, f"ambiguous_short_target:{target_id}"
        canonical_full_id = cands[0]

    canon_det = canon_full_only.get(canonical_full_id)
    if canon_det is None:
        return None, f"missing_canonical_full_failure_detail:{canonical_full_id}"
    return dict(canon_det), None


_INFRA_BUILD_ERROR_MARKERS = (
    "builder offline",
    "connection refused",
    "temporary failure",
    "network is unreachable",
    "no space left on device",
    "resource temporarily unavailable",
    "cannot connect to the docker daemon",
)
_COMPILER_DIAG_MARKERS = (
    "error:",
    "error[",
    "syntaxerror",
    "indentationerror",
    "undefined reference",
    "cannot find symbol",
    "undeclared identifier",
    "compilation terminated",
    "compile error",
    "failed to compile",
    "linker command failed",
)


_COLON_LINE_DIAG_RE = re.compile(
    r"(?m)^\s*([^\s:()\"']+?\.[A-Za-z0-9_+]+):(\d+)(?::\d+)?:\s*(?:fatal\s+)?error(?:\[[A-Za-z0-9_]+\])?:"
)
_RUST_ARROW_DIAG_RE = re.compile(r"(?m)^\s*-->\s+([^\s:\n]+):(\d+):\d+")
_PY_FILE_LINE_DIAG_RE = re.compile(r'File\s+"([^"\n]+)",\s+line\s+(\d+)')
_PY_SORRY_PAREN_DIAG_RE = re.compile(
    r"(?:SyntaxError|IndentationError|TabError)[^\n]*\(([^()\n]+),\s*line\s+(\d+)\)"
)
_REPORT_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _normalize_build_diag_relpath(
    raw_diag_path: str,
    *,
    groot: str,
    raw_cwd: str,
    step_repo_alias: str,
) -> tuple[str, str] | None:
    """Normalize a compiler/syntax diagnostic location to `(repo_key, repo_relpath)` (`R10`)."""
    cleaned = raw_diag_path.strip().strip("'\"")
    if not cleaned or cleaned.startswith("<"):
        return None
    if step_repo_alias.startswith("companion:"):
        repo_key = step_repo_alias.removeprefix("companion:")
        container_root = f"/companions/{repo_key}"
        staged_root = f"{groot}/companions/{repo_key}"
    else:
        repo_key = "primary"
        container_root = "/workspace"
        staged_root = f"{groot}/workspace"

    step_rel_cwd = ""
    if raw_cwd == container_root or raw_cwd.startswith(f"{container_root}/"):
        step_rel_cwd = raw_cwd.removeprefix(container_root).strip("/")

    if cleaned.startswith(f"{staged_root}/"):
        rel_cand = posixpath.normpath(cleaned.removeprefix(f"{staged_root}/"))
    elif cleaned.startswith(f"{container_root}/"):
        rel_cand = posixpath.normpath(cleaned.removeprefix(f"{container_root}/"))
    elif not cleaned.startswith("/"):
        joined = f"{step_rel_cwd}/{cleaned}" if step_rel_cwd else cleaned
        rel_cand = posixpath.normpath(joined)
    else:
        return None

    if rel_cand in {"", ".", ".."} or rel_cand.startswith("../"):
        return None
    return repo_key, rel_cand


def _is_build_failure_attributable_to_workspace(
    *,
    return_code: int,
    stdout_text: str,
    stderr_text: str,
    group: ExecutionGroupSpec,
    groot: str = "",
    raw_cwd: str = "/workspace",
    step_repo_alias: str = "primary",
) -> bool:
    """Return True ONLY when structured compiler/syntax diagnostics point to a normalized repo-relative path in `group` (`R10`)."""
    # Exit codes 75 (EX_TEMPFAIL), 125/126/127 (runner/exec), or >=128 (fatal signal/OOM) are NEVER attributed to code!
    if return_code <= 0 or return_code in {75, 125, 126, 127} or return_code >= 128:
        return False
    combined = f"{stdout_text}\n{stderr_text}"
    lowered = combined.lower()
    if any(m in lowered for m in _INFRA_BUILD_ERROR_MARKERS):
        return False
    if not any(m in lowered for m in _COMPILER_DIAG_MARKERS):
        return False

    diag_candidates: list[tuple[str, int | None]] = []
    for m_col in _COLON_LINE_DIAG_RE.finditer(combined):
        diag_candidates.append((str(m_col.group(1)), int(m_col.group(2))))
    if "error" in lowered:
        for m_rs in _RUST_ARROW_DIAG_RE.finditer(combined):
            diag_candidates.append((str(m_rs.group(1)), int(m_rs.group(2))))
    if any(k in lowered for k in ("syntaxerror", "indentationerror", "taberror")):
        for m_py in _PY_FILE_LINE_DIAG_RE.finditer(combined):
            diag_candidates.append((str(m_py.group(1)), int(m_py.group(2))))
        for m_sp in _PY_SORRY_PAREN_DIAG_RE.finditer(combined):
            diag_candidates.append((str(m_sp.group(1)), int(m_sp.group(2))))

    raw_attr_map = group.metadata.get("attributable_repo_paths")
    raw_splice_map = group.metadata.get("overlay_spliced_line_ranges")

    for raw_diag, diag_line in diag_candidates:
        norm_pair = _normalize_build_diag_relpath(
            raw_diag,
            groot=groot,
            raw_cwd=raw_cwd,
            step_repo_alias=step_repo_alias,
        )
        if norm_pair is None:
            continue
        repo_key, rel_norm = norm_pair
        repo_tree = group.assembled_repo_trees.get(repo_key) or {}
        if rel_norm not in repo_tree:
            continue
        if isinstance(raw_attr_map, dict):
            allowed_rels = {str(p) for p in (raw_attr_map.get(repo_key) or ())}
            if rel_norm not in allowed_rels:
                continue
        elif is_exclusive_verifier_test_path(rel_norm):
            continue
        if isinstance(raw_splice_map, dict):
            repo_splices = raw_splice_map.get(repo_key)
            if isinstance(repo_splices, dict) and rel_norm in repo_splices:
                s_ranges = repo_splices.get(rel_norm) or ()
                if diag_line is None or any(
                    isinstance(rng, (list, tuple))
                    and len(rng) == 2
                    and int(rng[0]) <= diag_line <= int(rng[1])
                    for rng in s_ranges
                ):
                    continue
        return True
    return False


def _collection_missing_modules(report: dict[str, Any]) -> dict[str, str]:
    return {
        str(event["id"]): str(event["missing_module"])
        for event in report.get("events", ())
        if event.get("when") == "collect" and event.get("missing_module")
    }


def _validate_and_ingest_pytest_report_doc(
    rep_doc: Any,
    *,
    expected_attempt_id: str,
    expected_run_generation: int,
    expected_plan_sha256: str,
    expected_group_id: str,
    expected_step_idx: int,
    expected_repo_alias: str,
    expected_step_nonce: str | None,
    actual_return_code: int,
    statuses_by_id: dict[str, list[TestInstanceOutcome]],
    failure_details: dict[str, dict[str, Any]],
    collected_test_digests: dict[str, dict[str, Any]],
    loaded_sources: dict[str, str],
) -> tuple[bool, str, int, dict[str, TestInstanceOutcome], dict[str, str]]:
    """Validate all 8 authenticated identity fields, exit-code equality, call-phase proof, and collected-vs-executed consistency (`B2`, `R1`, `R12`)."""
    if not isinstance(rep_doc, dict):
        return False, "report_not_json_object", 0, {}, {}
    if rep_doc.get("schema") != "swe_harbor_report.v1":
        return False, f"invalid_report_schema:{rep_doc.get('schema')!r}", 0, {}, {}
    if rep_doc.get("session_finished") is not True:
        return False, "report_missing_session_finished", 0, {}, {}
    if rep_doc.get("collect_only") is True:
        return False, "collect_only_session_rejected", 0, {}, {}
    if rep_doc.get("attempt_id") != expected_attempt_id:
        return False, "report_attempt_id_mismatch", 0, {}, {}
    if rep_doc.get("run_generation") != expected_run_generation:
        return False, "report_run_generation_mismatch", 0, {}, {}
    if rep_doc.get("plan_sha256") != expected_plan_sha256:
        return False, "report_plan_sha256_mismatch", 0, {}, {}
    if rep_doc.get("group_id") != expected_group_id:
        return False, "report_group_id_mismatch", 0, {}, {}
    if rep_doc.get("step_idx") != expected_step_idx:
        return False, "report_step_idx_mismatch", 0, {}, {}
    if rep_doc.get("repo_alias") != expected_repo_alias:
        return False, "report_repo_alias_mismatch", 0, {}, {}
    if expected_step_nonce is not None:
        if not expected_step_nonce or rep_doc.get("step_nonce") != expected_step_nonce:
            return False, "report_step_nonce_mismatch", 0, {}, {}
    else:
        raw_nonce = rep_doc.get("step_nonce")
        if not isinstance(raw_nonce, str) or not raw_nonce.strip():
            return False, "report_step_nonce_missing", 0, {}, {}
    rep_exit = rep_doc.get("exitstatus")
    if (
        not isinstance(rep_exit, int)
        or isinstance(rep_exit, bool)
        or rep_exit != actual_return_code
    ):
        return (
            False,
            f"report_exitstatus_contradicts_process_rc:{rep_exit}!={actual_return_code}",
            0,
            {},
            {},
        )
    events = rep_doc.get("events")
    if not isinstance(events, list):
        return False, "report_events_not_list", 0, {}, {}
    raw_cdigests = rep_doc.get("collected_test_digests")
    if not isinstance(raw_cdigests, dict):
        return False, "report_collected_digests_not_dict", 0, {}, {}
    step_cd_fulls: dict[str, dict[str, Any]] = {}
    step_cd_shorts: dict[str, dict[str, Any]] = {}
    step_short_to_fulls: dict[str, list[str]] = {}
    for ck, cv in raw_cdigests.items():
        if (
            not isinstance(ck, str)
            or not ck.strip()
            or ck != ck.strip()
            or ck.startswith("<collect>::")
            or not isinstance(cv, dict)
            or not isinstance(cv.get("ast_sha256"), str)
            or not _REPORT_HEX64_RE.fullmatch(cv["ast_sha256"])
            or not isinstance(cv.get("has_assertion"), bool)
        ):
            return (
                False,
                f"report_malformed_collected_test_digest:{ck!r}",
                0,
                {},
                {},
            )
        if "::" in ck:
            step_cd_fulls[ck] = dict(cv)
            step_short_to_fulls.setdefault(ck.rsplit("::", 1)[-1], []).append(ck)
        else:
            step_cd_shorts[ck] = dict(cv)
    for b_ck, b_cv in step_cd_shorts.items():
        c_fulls = step_short_to_fulls.get(b_ck)
        if (
            c_fulls is None
            or len(c_fulls) != 1
            or step_cd_fulls[c_fulls[0]].get("ast_sha256") != b_cv.get("ast_sha256")
            or bool(step_cd_fulls[c_fulls[0]].get("has_assertion"))
            != bool(b_cv.get("has_assertion"))
        ):
            return (
                False,
                f"report_contradictory_short_collected_digest:{b_ck!r}",
                0,
                {},
                {},
            )
    raw_loaded = rep_doc.get("loaded_sources")
    if not isinstance(raw_loaded, dict):
        return False, "report_loaded_sources_not_dict", 0, {}, {}
    mapped_binaries = rep_doc.get("mapped_binaries", {})
    if not isinstance(mapped_binaries, dict) or any(
        not isinstance(digest, str)
        or not _REPORT_HEX64_RE.fullmatch(digest)
        or raw_loaded.get(key) != digest
        for key, digest in mapped_binaries.items()
    ):
        return False, "invalid_mapped_binary_evidence", 0, {}, {}
    for sk, sv in raw_loaded.items():
        if (
            not isinstance(sk, str)
            or not sk.strip()
            or not isinstance(sv, str)
            or not _REPORT_HEX64_RE.fullmatch(sv)
        ):
            return (
                False,
                f"report_malformed_loaded_source_digest:{sk!r}",
                0,
                {},
                {},
            )
    raw_fdetails = rep_doc.get("failure_details")
    if raw_fdetails is not None and not isinstance(raw_fdetails, dict):
        return False, "report_failure_details_not_dict", 0, {}, {}

    step_statuses: dict[str, list[TestInstanceOutcome]] = {}
    call_count = 0
    for ev in events:
        if not isinstance(ev, dict) or not isinstance(ev.get("id"), str):
            return False, "report_malformed_event_entry", 0, {}, {}
        ev_id = ev["id"].strip()
        raw_ev_st = ev.get("status")
        raw_ev_when = ev.get("when")
        if (
            not ev_id
            or not isinstance(raw_ev_st, str)
            or raw_ev_st not in ("pass", "fail", "skip", "error")
        ):
            return False, f"report_invalid_event_status:{raw_ev_st!r}", 0, {}, {}
        if not isinstance(raw_ev_when, str) or raw_ev_when not in (
            "collect",
            "setup",
            "call",
            "teardown",
        ):
            return False, f"report_invalid_event_phase:{raw_ev_when!r}", 0, {}, {}
        ev_st = raw_ev_st
        ev_when = raw_ev_when
        # R12: ONLY actual `call` phase execution can ever prove `"pass"`!
        if ev_st == "pass" and ev_when != "call":
            return (
                False,
                f"invalid_pass_outside_call_phase:{ev_id}:{ev_when}",
                0,
                {},
                {},
            )
        if ev_id.startswith("<collect>::"):
            if ev_when != "collect" or ev_st != "error":
                return False, f"invalid_collect_event_combination:{ev_id}", 0, {}, {}
        else:
            if ev_when == "collect":
                return False, f"non_collect_id_in_collect_phase:{ev_id}", 0, {}, {}
            # R12: Executed test instances (including full parameterized IDs) MUST match exact collected FULL nodeid entries with canonical 64-hex digest!
            cd_entry = step_cd_fulls.get(ev_id)
            if cd_entry is None:
                return (
                    False,
                    f"executed_event_missing_from_collected_digests:{ev_id}",
                    0,
                    {},
                    {},
                )
            if ev_when == "call":
                call_count += 1
        _record_event_strict(ev_id, ev_st, statuses_by_id=statuses_by_id)
        _record_event_strict(ev_id, ev_st, statuses_by_id=step_statuses)

    step_inst, step_contra = _finalize_parsed_instances(step_statuses)
    if step_contra:
        return (
            False,
            f"step_duplicate_or_contradictory_ids:{','.join(step_contra[:5])}",
            0,
            {},
            {},
        )
    ok_fdet, fdet_err, step_canon_fdet = (
        validate_and_canonicalize_pytest_failure_details(
            raw_fdetails or {},
            collected_digests=step_cd_fulls,
            instance_outcomes=step_inst,
            allow_valid_short_aliases=False,
        )
    )
    if not ok_fdet:
        return (
            False,
            f"report_invalid_failure_details:{fdet_err}",
            0,
            {},
            {},
        )
    for fk, fv in step_canon_fdet.items():
        if fk in failure_details and not pytest_failure_details_match(
            failure_details[fk], fv
        ):
            return (
                False,
                f"cross_step_contradictory_failure_detail:{fk}",
                0,
                {},
                {},
            )
        failure_details[fk] = dict(fv)
    for ck, cv in step_cd_fulls.items():
        if ck in collected_test_digests and (
            collected_test_digests[ck].get("ast_sha256") != cv.get("ast_sha256")
            or bool(collected_test_digests[ck].get("has_assertion"))
            != bool(cv.get("has_assertion"))
        ):
            return (
                False,
                f"cross_step_contradictory_collected_digest:{ck}",
                0,
                {},
                {},
            )
        collected_test_digests[ck] = dict(cv)
    step_loaded: dict[str, str] = {}
    for sk, sv in raw_loaded.items():
        if isinstance(sk, str) and isinstance(sv, str) and sk and sv:
            loaded_sources[sk] = sv
            step_loaded[sk] = sv
    return True, "ok", call_count, step_inst, step_loaded


def _finalize_parsed_instances(
    statuses_by_id: dict[str, list[TestInstanceOutcome]],
    *,
    aliases: bool = True,
) -> tuple[dict[str, TestInstanceOutcome], tuple[str, ...]]:
    """Collapse per-ID events without silent last-write-wins overwrites, adding unambiguous short aliases."""
    contradictions: list[str] = []
    canonical: dict[str, TestInstanceOutcome] = {}
    for tid, st_list in sorted(statuses_by_id.items()):
        if len(set(st_list)) > 1 or len(st_list) > 1:
            contradictions.append(tid)
        canonical[tid] = st_list[0]
    aliased: dict[str, TestInstanceOutcome] = (
        _add_unambiguous_short_aliases(canonical) if aliases else canonical
    )
    return aliased, tuple(sorted(contradictions))


class SWEHarborVerifier(BaseVerifier):
    """Harbor `BaseVerifier` entrypoint bridging isolated SWE execution groups to `VerifierResult`."""

    def __init__(
        self,
        *,
        task: Task,
        trial_paths: TrialPaths,
        environment: BaseEnvironment,
        override_env: dict[str, str] | None = None,
        logger: logging.Logger | None = None,
        verifier_env: dict[str, str] | None = None,
        step_name: str | None = None,
        include_logs: list[str] | None = None,
        exclude_logs: list[str] | None = None,
        store_id: str | None = None,
        attempt_id: str | None = None,
        attempt_token: str | None = None,
        run_generation: int | None = None,
        **extra_kwargs: Any,
    ) -> None:
        super().__init__(
            task=task,
            trial_paths=trial_paths,
            environment=environment,
            override_env=override_env,
            logger=logger,
            verifier_env=verifier_env,
            step_name=step_name,
            include_logs=include_logs,
            exclude_logs=exclude_logs,
            **extra_kwargs,
        )
        # Reject any untrusted override attempts from task/verifier env dicts (§1 line 13)
        for env_dict in (
            self.task.config.verifier.env,
            self.verifier_env or {},
            self.override_env,
        ):
            for forbidden_key in (
                "SWE_HARBOR_STORE_ID",
                "SWE_HARBOR_ATTEMPT_ID",
                "SWE_HARBOR_ATTEMPT_TOKEN",
                "SWE_HARBOR_PROTOCOL",
            ):
                if forbidden_key in env_dict:
                    raise TrustedConfigError(
                        f"Untrusted verifier env key {forbidden_key!r} is forbidden",
                        code="untrusted_verifier_env_key",
                    )
        has_handle = (attempt_id is not None and bool(attempt_id)) or (
            attempt_token is not None and bool(attempt_token)
        )
        if store_id is None or not store_id or not has_handle:
            raise TrustedConfigError(
                "SWEHarborVerifier requires trusted host kwargs ('store_id' and 'attempt_id')",
                code="missing_trusted_verifier_handle",
            )
        self._store = get_active_control_store(store_id)
        exp_trial_uuid = str(extra_kwargs.get("trial_uuid") or "") or None
        exp_trial_name: str | None = str(extra_kwargs.get("trial_name") or "") or None
        if exp_trial_name is None and self.trial_paths.config_path.is_file():
            try:
                cfg_doc = json.loads(
                    self.trial_paths.config_path.read_text(encoding="utf-8")
                )
                if isinstance(cfg_doc, dict) and cfg_doc.get("trial_name"):
                    exp_trial_name = str(cfg_doc["trial_name"])
            except (OSError, ValueError) as cfg_exc:
                self.logger.debug("Unable to parse trial config.json: %s", cfg_exc)
        if exp_trial_name is None:
            exp_trial_name = self.trial_paths.trial_dir.name or None
        self._runtime = self._store.resolve_for_verifier(
            attempt_id=attempt_id,
            attempt_token=attempt_token,
            expected_task_name=self.task.name,
            expected_generation=run_generation,
            expected_trial_uuid=exp_trial_uuid,
            expected_trial_name=exp_trial_name,
        )

    def _make_indeterminate_verdict(
        self, reason: str, *, submission_sha256: str = ""
    ) -> SWEVerdict:
        ctx = self._runtime.attempt_ctx
        return SWEVerdict(
            attempt_id=ctx.attempt_id,
            trial_key=ctx.trial_key,
            protocol_id=ctx.task_ref.protocol_id,
            outcome="indeterminate",
            reason=reason,
            plan_sha256="",
            submission_sha256=submission_sha256,
            answer_fingerprint=ctx.answer_fingerprint,
            grader_fingerprint=ctx.grader_fingerprint,
            effective_grader_fingerprint=ctx.effective_grader_fingerprint,
        )

    def _make_agent_violation_verdict(self, reason: str) -> SWEVerdict:
        ctx = self._runtime.attempt_ctx
        return SWEVerdict(
            attempt_id=ctx.attempt_id,
            trial_key=ctx.trial_key,
            protocol_id=ctx.task_ref.protocol_id,
            outcome="unresolved",
            reason=reason,
            plan_sha256="",
            submission_sha256="",
            answer_fingerprint=ctx.answer_fingerprint,
            grader_fingerprint=ctx.grader_fingerprint,
            effective_grader_fingerprint=ctx.effective_grader_fingerprint,
        )

    def _persist_and_return(
        self,
        *,
        plan: ExecutionPlan | None,
        observations: tuple[GroupObservation, ...],
        verdict: SWEVerdict,
    ) -> VerifierResult:
        self._store.persist_verdict_bundle(
            self._runtime.record.attempt_id,
            plan=plan,
            observations=observations,
            verdict=verdict,
        )
        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            self.trial_paths.verifier_dir / "verdict_summary.json",
            {
                "attempt_id": verdict.attempt_id,
                "protocol_id": verdict.protocol_id,
                "outcome": verdict.outcome,
                "reason": verdict.reason,
                "answer_fingerprint": verdict.answer_fingerprint,
                "grader_fingerprint": verdict.grader_fingerprint,
                "effective_grader_fingerprint": (
                    verdict.effective_grader_fingerprint
                    or self._runtime.record.effective_grader_fingerprint
                ),
            },
        )
        return map_verdict_to_harbor_result(verdict)

    async def _execute_group_in_environment(
        self,
        attempt: AttemptContext,
        plan: ExecutionPlan,
        group: ExecutionGroupSpec,
    ) -> GroupObservation:
        """Execute one isolated `ExecutionGroupSpec` via bounded file staging and structured report collection (`B2`, `M1`)."""
        if self._store.group_executor is not None:
            isolated_attempt = copy.deepcopy(attempt)
            isolated_plan = copy.deepcopy(plan)
            isolated_group = copy.deepcopy(group)
            return self._store.group_executor(
                isolated_attempt, isolated_plan, isolated_group, self.environment
            )

        import base64

        safe_grp = encode_collision_free_id(group.group_id, label="group_id")
        group_nonce = secrets.token_hex(12)
        group_token = secrets.token_hex(16)
        # M1: Standalone unpredictable root per group (ZERO shared attempt parent dir across groups!)
        groot = f"/tmp/swe_hb_g_{group_nonce}"
        control_dir = f"{groot}/control"

        expected_repo_digests = {
            alias: tree_and_mode_digest(t, group.assembled_repo_modes.get(alias))
            for alias, t in sorted(group.assembled_repo_trees.items())
        }
        expected_comp_digests = {
            calias: tree_and_mode_digest(ct, group.readonly_companion_modes.get(calias))
            for calias, ct in sorted(group.readonly_companion_trees.items())
        }
        inputs = self._runtime.prepared.public_inputs
        validate_tree_structure_and_symlinks(inputs, {})
        stage_payload = {
            "writer_uid": getattr(self.environment, "verifier_writer_uid", None),
            "inputs_b64": {
                k: base64.b64encode(v).decode("ascii") for k, v in inputs.items()
            },
            "expected_inputs_digest": tree_and_mode_digest(inputs, {}),
            "group_root": groot,
            "repo_trees_b64": {
                alias: {
                    k: base64.b64encode(v).decode("ascii") for k, v in sorted(t.items())
                }
                for alias, t in sorted(group.assembled_repo_trees.items())
            },
            "repo_modes": group.assembled_repo_modes,
            "expected_repo_digests": expected_repo_digests,
            "readonly_companions_b64": {
                calias: {
                    k: base64.b64encode(v).decode("ascii")
                    for k, v in sorted(ct.items())
                }
                for calias, ct in sorted(group.readonly_companion_trees.items())
            },
            "readonly_companion_modes": group.readonly_companion_modes,
            "expected_companion_digests": expected_comp_digests,
            "pytest_plugin_src": _PYTEST_PROBE_PLUGIN_PY,
        }

        with tempfile.TemporaryDirectory(prefix="swe_hb_host_stage_") as host_tmp_s:
            host_tmp = Path(host_tmp_s)
            host_bundle_p = host_tmp / "stage_bundle.json"
            host_stage_py_p = host_tmp / "stage_group.py"
            host_scan_built_py_p = host_tmp / "scan_built.py"
            host_cleanup_py_p = host_tmp / "cleanup_group.py"
            host_bundle_p.write_bytes(canonical_json_bytes(stage_payload))
            host_stage_py_p.write_text(_STAGE_FROM_FILE_PY, encoding="utf-8")
            host_scan_built_py_p.write_text(_SCAN_BUILT_ARTIFACTS_PY, encoding="utf-8")
            host_cleanup_py_p.write_text(_CLEANUP_GROUP_PY, encoding="utf-8")

            try:
                begin_group = getattr(self.environment, "begin_execution_group", None)
                if callable(begin_group):
                    await begin_group()
                await self.environment.upload_file(
                    host_bundle_p, f"{control_dir}/stage_bundle.json"
                )
                await self.environment.upload_file(
                    host_stage_py_p, f"{control_dir}/stage_group.py"
                )
                await self.environment.upload_file(
                    host_scan_built_py_p, f"{control_dir}/scan_built.py"
                )
                await self.environment.upload_file(
                    host_cleanup_py_p, f"{control_dir}/cleanup_group.py"
                )
                st_res = await self.environment.exec(
                    f"python3 {shlex.quote(f'{control_dir}/stage_group.py')} {shlex.quote(f'{control_dir}/stage_bundle.json')}",
                    cwd="/tmp",
                    user="root",
                    timeout_sec=120,
                )
            except Exception as exc:  # noqa: BLE001
                return GroupObservation(
                    attempt_id=attempt.attempt_id,
                    submission_sha256=plan.submission_sha256,
                    plan_sha256=plan.plan_sha256,
                    group_id=group.group_id,
                    run_generation=attempt.run_generation,
                    exec_status="infra_error",
                    failed_phase="stage",
                    attribution_proven=False,
                    report_complete=False,
                    infra_error=f"group_stage_upload_exception:{exc}",
                    raw_report_sha256=canonical_sha256({"stage_exc": str(exc)}),
                    evidence_refs=("structured_runner.v1",),
                )

            if st_res.return_code != 0:
                return GroupObservation(
                    attempt_id=attempt.attempt_id,
                    submission_sha256=plan.submission_sha256,
                    plan_sha256=plan.plan_sha256,
                    group_id=group.group_id,
                    run_generation=attempt.run_generation,
                    exec_status="infra_error",
                    failed_phase="stage",
                    attribution_proven=False,
                    report_complete=False,
                    infra_error=f"group_stage_failed:{st_res.stderr or st_res.stdout}",
                    raw_report_sha256=canonical_sha256(
                        {"stage_rc": st_res.return_code}
                    ),
                    evidence_refs=("structured_runner.v1",),
                )

            base_env = {
                "HOME": f"{groot}/home",
                "TMPDIR": f"{groot}/tmp",
                "TMP": f"{groot}/tmp",
                "TEMP": f"{groot}/tmp",
                "XDG_CACHE_HOME": f"{groot}/cache",
                "XDG_CONFIG_HOME": f"{groot}/config",
                "XDG_DATA_HOME": f"{groot}/data",
                "XDG_STATE_HOME": f"{groot}/state",
                "XDG_RUNTIME_DIR": f"{groot}/run",
                "CARGO_TARGET_DIR": f"{groot}/build/cargo",
                "GOCACHE": f"{groot}/cache/go",
                "PIP_CACHE_DIR": f"{groot}/cache/pip",
                "UV_CACHE_DIR": f"{groot}/cache/uv",
                "PYTHONPYCACHEPREFIX": f"{groot}/build/pycache",
                "PYTHONDONTWRITEBYTECODE": "1",
                "SWE_HARBOR_GROUP_ROOT": groot,
                "SWE_HARBOR_WORKSPACE_DIR": f"{groot}/workspace",
                "SWE_HARBOR_COMPANIONS_DIR": f"{groot}/companions",
                "SWE_HARBOR_INPUTS_DIR": f"{groot}/inputs",
                "SWE_HARBOR_ARTIFACTS_DIR": f"{groot}/artifacts",
                "SWE_HARBOR_LOGS_DIR": f"{groot}/logs",
                "_SWE_HB_GROUP_TOKEN": group_token,
                "LC_ALL": "C.UTF-8",
            }
            sides_ran: set[str] = set()
            statuses_by_id: dict[str, list[TestInstanceOutcome]] = {}
            failure_details: dict[str, dict[str, Any]] = {}
            collected_test_digests: dict[str, dict[str, Any]] = {}
            loaded_sources: dict[str, str] = {}
            built_artifacts: dict[str, str] = {}
            step_report_sha256s: dict[str, str] = {}
            step_observations_list: list[dict[str, Any]] = []
            raw_outputs: list[dict[str, Any]] = []
            test_return_codes: list[int] = []
            expected_test_step_count = 0
            verified_test_step_count = 0
            exec_status: GroupExecStatus = "ok"
            failed_phase: str | None = None
            attribution_proven = False
            infra_err: str | None = None
            built_scanned = False

            raw_reports_dir = (
                self._store.attempt_dir(attempt.attempt_id) / "raw_reports"
            )
            raw_reports_dir.mkdir(parents=True, exist_ok=True)

            try:
                all_phases = (
                    [("prep", c) for c in group.prep_commands]
                    + [("native_rebuild", c) for c in group.native_rebuild_commands]
                    + [("build", c) for c in group.build_commands]
                    + [("test", c) for c in group.test_commands]
                )
                has_build_steps = bool(
                    group.native_rebuild_commands or group.build_commands
                )
                for step_idx, (phase_kind, cmd_spec) in enumerate(all_phases):
                    if phase_kind == "test" and has_build_steps and not built_scanned:
                        built_scanned = True
                        sb_res = await self.environment.exec(
                            f"python3 {shlex.quote(f'{control_dir}/scan_built.py')} {shlex.quote(f'{control_dir}/stage_bundle.json')}",
                            cwd="/tmp",
                            user="root",
                            timeout_sec=60,
                        )
                        if sb_res.return_code == 0 and (sb_res.stdout or "").strip():
                            try:
                                parsed_b = json.loads(
                                    (sb_res.stdout or "").strip().splitlines()[-1]
                                )
                                if isinstance(parsed_b, dict):
                                    built_artifacts.update(
                                        {
                                            str(k): str(v)
                                            for k, v in parsed_b.items()
                                            if isinstance(k, str) and isinstance(v, str)
                                        }
                                    )
                            except json.JSONDecodeError:
                                pass

                    argv = [str(x) for x in cmd_spec.get("argv") or ()]
                    if not argv:
                        continue
                    raw_cwd = str(cmd_spec.get("cwd") or "/workspace")
                    step_repo_alias = group.repo_alias
                    if raw_cwd == "/workspace" or raw_cwd.startswith("/workspace/"):
                        eff_cwd = f"{groot}/workspace" + raw_cwd.removeprefix(
                            "/workspace"
                        )
                        step_repo_alias = "primary"
                    elif raw_cwd.startswith("/companions/"):
                        comp_tail = raw_cwd.removeprefix("/companions/")
                        eff_cwd = f"{groot}/companions/" + comp_tail
                        step_repo_alias = f"companion:{comp_tail.split('/', 1)[0]}"
                    else:
                        eff_cwd = f"{groot}/workspace"

                    def _remap_to_group_root(val: str) -> str:
                        def _sub_fn(m: re.Match[str]) -> str:
                            seg = str(m.group(1))
                            tail = val[m.start(1) :]
                            if tail == groot or tail.startswith(f"{groot}/"):
                                return seg
                            if seg == "/logs/artifacts":
                                return f"{groot}/artifacts"
                            return f"{groot}{seg}"

                        return re.sub(
                            r"(?:^|(?<=[\s'\"=:;,(]))(/logs/artifacts|/logs/agent|/logs/verifier|/logs|/workspace|/companions|/inputs|/tests|/solution|/tmp)(?=/|[\s'\"=:;,)]|$)",
                            _sub_fn,
                            val,
                        )

                    step_nonce = secrets.token_hex(16)
                    report_container_p = (
                        f"{groot}/reports/step_{step_idx}_{step_nonce[:8]}_report.json"
                    )
                    junit_container_p = (
                        f"{groot}/reports/step_{step_idx}_{step_nonce[:8]}_junit.xml"
                    )
                    step_parser = (
                        resolve_test_parser(cmd_spec, group.parser_version)
                        if phase_kind == "test"
                        else ""
                    )
                    if (
                        phase_kind == "test"
                        and (event_path := runtime_file_path(cmd_spec, "event_file"))
                        is not None
                    ):
                        mapped_event = _remap_to_group_root(event_path)
                        if step_parser == "junit_xml":
                            junit_container_p = mapped_event
                        else:
                            report_container_p = mapped_event
                        # A checked-in or earlier step's file is never evidence.
                        quoted_event = shlex.quote(mapped_event)
                        fresh = await self.environment.exec(
                            f"test ! -e {quoted_event} && test ! -L {quoted_event}",
                            cwd="/tmp",
                            user="root",
                            timeout_sec=15,
                        )
                        if fresh.return_code:
                            exec_status = "infra_error"
                            failed_phase = "test"
                            infra_err = "preexisting_event_file"
                            break
                    raw_allowlist = cmd_spec.get("env_allowlist") or {}
                    conflicting_env_key: str | None = None
                    sanitized_allowlist: dict[str, str] = {}
                    for raw_ek, raw_ev in raw_allowlist.items():
                        ek = str(raw_ek)
                        if (
                            ek in _AUTH_PROTECTED_ENV_KEYS
                            or ek in _ISOLATION_MANAGED_PATH_ENV_KEYS
                        ):
                            conflicting_env_key = ek
                            break
                        sanitized_allowlist[ek] = _remap_to_group_root(str(raw_ev))
                    if conflicting_env_key is not None:
                        exec_status = "infra_error"
                        failed_phase = phase_kind
                        attribution_proven = False
                        infra_err = f"conflicting_managed_env_key:{conflicting_env_key}"
                        break

                    step_env = {
                        **base_env,
                        "SWE_HARBOR_REPORT_PATH": report_container_p,
                        "SWE_HARBOR_JUNIT_PATH": junit_container_p,
                        "SWE_HARBOR_ATTEMPT_ID": attempt.attempt_id,
                        "SWE_HARBOR_RUN_GENERATION": str(attempt.run_generation),
                        "SWE_HARBOR_PLAN_SHA256": plan.plan_sha256,
                        "SWE_HARBOR_GROUP_ID": group.group_id,
                        "SWE_HARBOR_STEP_IDX": str(step_idx),
                        "SWE_HARBOR_REPO_ALIAS": step_repo_alias,
                        "SWE_HARBOR_STEP_NONCE": step_nonce,
                        **sanitized_allowlist,
                    }

                    eff_argv = [_remap_to_group_root(a) for a in argv]
                    is_pytest_cmd, _ = strip_pytest_launcher_prefix(eff_argv)
                    is_pytest_invocation = phase_kind == "test" and is_pytest_cmd
                    if is_pytest_invocation:
                        existing_pp = step_env.get("PYTHONPATH", "")
                        probe_pp = f"{groot}/probe:{eff_cwd}"
                        step_env["PYTHONPATH"] = (
                            f"{probe_pp}:{existing_pp}" if existing_pp else probe_pp
                        )
                        if (
                            "-p" not in eff_argv
                            or "swe_hb_pytest_plugin" not in eff_argv
                        ):
                            eff_argv.extend(["-p", "swe_hb_pytest_plugin"])

                    if step_parser in NATIVE_COMMANDS:
                        eff_argv = [
                            "python3",
                            "-I",
                            "-c",
                            native_probe_for(tuple(eff_argv), env=raw_allowlist),
                            step_parser,
                            *eff_argv,
                        ]
                    cmd_str = " ".join(shlex.quote(a) for a in eff_argv)
                    t_sec = int(cmd_spec.get("timeout_sec") or group.timeout_sec)
                    r = await self.environment.exec(
                        cmd_str,
                        cwd=eff_cwd,
                        env=step_env,
                        timeout_sec=t_sec,
                        user=self.task.config.agent.user,
                    )
                    stdout_full = r.stdout or ""
                    stderr_full = r.stderr or ""
                    raw_outputs.append(
                        {
                            "phase": phase_kind,
                            "step_id": cmd_spec.get("step_id"),
                            "step_idx": step_idx,
                            "rc": r.return_code,
                            "stdout_sha256": sha256_bytes(stdout_full.encode("utf-8")),
                            "stderr_sha256": sha256_bytes(stderr_full.encode("utf-8")),
                        }
                    )
                    if r.return_code == 127:
                        exec_status = "infra_error"
                        failed_phase = phase_kind
                        attribution_proven = False
                        infra_err = f"command_not_found:{argv[0]}"
                        break
                    if phase_kind == "prep" and r.return_code != 0:
                        # M3: Infrastructure preparation failure is NEVER attributed to the model!
                        exec_status = "prep_failed"
                        failed_phase = "prep"
                        attribution_proven = False
                        infra_err = f"prep_command_failed:rc={r.return_code}"
                        break
                    if phase_kind in {"native_rebuild", "build"} and r.return_code != 0:
                        exec_status = "build_failed"
                        failed_phase = phase_kind
                        attribution_proven = (
                            _is_build_failure_attributable_to_workspace(
                                return_code=r.return_code,
                                stdout_text=stdout_full,
                                stderr_text=stderr_full,
                                group=group,
                                groot=groot,
                                raw_cwd=raw_cwd,
                                step_repo_alias=step_repo_alias,
                            )
                        )
                        if not attribution_proven:
                            infra_err = f"unattributed_build_failure:rc={r.return_code}"
                        break
                    if phase_kind == "test":
                        expected_test_step_count += 1
                        test_return_codes.append(r.return_code)
                        step_statuses_before = sum(
                            len(v) for v in statuses_by_id.values()
                        )
                        declared_side = str(cmd_spec.get("side") or "primary")
                        step_call_count = 0
                        step_inst_map: dict[str, TestInstanceOutcome] = {}
                        step_loaded_map: dict[str, str] = {}
                        rep_rel_key = ""
                        step_details: dict[str, Any] = {}

                        # JUnit on pytest requires both the declared XML and
                        # the authenticated per-step identity and loading evidence.
                        raw_xml_b = b""
                        if step_parser == "junit_xml":
                            host_junit_p = host_tmp / f"step_{step_idx}_junit.xml"
                            try:
                                await self.environment.download_file(
                                    junit_container_p, host_junit_p
                                )
                            except Exception:  # noqa: BLE001
                                host_junit_p = Path("/nonexistent")
                            if not host_junit_p.is_file():
                                exec_status = "unparsed_or_empty_report"
                                failed_phase = "test"
                                infra_err = f"missing_junit_xml_report:step_{step_idx}"
                                break
                            raw_xml_b = host_junit_p.read_bytes()
                            xml_fname = f"gen{attempt.run_generation}_{safe_grp}_step{step_idx}.xml"
                            rep_rel_key = f"raw_reports/{xml_fname}"
                            saved_xml_p = raw_reports_dir / xml_fname
                            saved_xml_p.write_bytes(raw_xml_b)
                            xml_sha = sha256_bytes(raw_xml_b)
                            step_report_sha256s[rep_rel_key] = xml_sha
                            raw_outputs[-1]["report_sha256"] = xml_sha
                            raw_outputs[-1]["report_relpath"] = rep_rel_key
                        if step_parser in NATIVE_COMMANDS:
                            host_native = host_tmp / f"step_{step_idx}_native.json"
                            try:
                                await self.environment.download_file(
                                    report_container_p, host_native
                                )
                                if (
                                    not host_native.is_file()
                                    or host_native.is_symlink()
                                ):
                                    raise ValueError("Missing native report")
                                raw_native = host_native.read_bytes()
                                step_inst_map, step_loaded_map = parse_report(
                                    raw_native,
                                    parser=step_parser,
                                    expected_argv=tuple(cmd_spec["argv"]),
                                    suite=group.assembled_repo_trees["primary"],
                                    attempt=attempt.attempt_id,
                                    generation=attempt.run_generation,
                                    plan=plan.plan_sha256,
                                    group=group.group_id,
                                    index=step_idx,
                                    alias=step_repo_alias,
                                    nonce=step_nonce,
                                    rc=r.return_code,
                                )
                            except (
                                TypeError,
                                ValueError,
                                KeyError,
                                OSError,
                                RuntimeError,
                            ) as exc:
                                exec_status = "unparsed_or_empty_report"
                                failed_phase = "test"
                                infra_err = f"invalid_native_evidence:step_{step_idx}:{type(exc).__name__}"
                                break
                            rep_fname = f"gen{attempt.run_generation}_{safe_grp}_step{step_idx}.json"
                            (raw_reports_dir / rep_fname).write_bytes(raw_native)
                            rep_rel_key = f"raw_reports/{rep_fname}"
                            rep_sha = sha256_bytes(raw_native)
                            step_report_sha256s[rep_rel_key] = rep_sha
                            raw_outputs[-1].update(
                                report_sha256=rep_sha, report_relpath=rep_rel_key
                            )
                            for name, state in step_inst_map.items():
                                statuses_by_id.setdefault(name, []).append(state)
                            step_call_count = len(step_inst_map)
                            loaded_sources.update(step_loaded_map)
                            verified_test_step_count += 1
                            attribution_proven = True
                        elif step_parser == "pytest" or is_pytest_invocation:
                            host_rep_p = host_tmp / f"step_{step_idx}_report.json"
                            try:
                                await self.environment.download_file(
                                    report_container_p, host_rep_p
                                )
                            except Exception:  # noqa: BLE001
                                host_rep_p = Path("/nonexistent")
                            if not host_rep_p.is_file():
                                exec_status = "unparsed_or_empty_report"
                                failed_phase = "test"
                                infra_err = f"missing_authenticated_pytest_report:step_{step_idx}"
                                break
                            raw_rep_bytes = host_rep_p.read_bytes()
                            rep_fname = f"gen{attempt.run_generation}_{safe_grp}_step{step_idx}.json"
                            saved_rep_p = raw_reports_dir / rep_fname
                            saved_rep_p.write_bytes(raw_rep_bytes)
                            rep_sha = sha256_bytes(raw_rep_bytes)
                            if step_parser == "junit_xml":
                                step_details["pytest_report_sha256"] = rep_sha
                            else:
                                rep_rel_key = f"raw_reports/{rep_fname}"
                                step_report_sha256s[rep_rel_key] = rep_sha
                                raw_outputs[-1]["report_sha256"] = rep_sha
                                raw_outputs[-1]["report_relpath"] = rep_rel_key
                            try:
                                rep_doc = json.loads(raw_rep_bytes.decode("utf-8"))
                            except Exception as rep_exc:  # noqa: BLE001
                                exec_status = "unparsed_or_empty_report"
                                failed_phase = "test"
                                infra_err = f"malformed_pytest_report_json:{rep_exc}"
                                break
                            (
                                ok_rep,
                                rep_err,
                                step_call_count,
                                step_inst_map,
                                step_loaded_map,
                            ) = _validate_and_ingest_pytest_report_doc(
                                rep_doc,
                                expected_attempt_id=attempt.attempt_id,
                                expected_run_generation=attempt.run_generation,
                                expected_plan_sha256=plan.plan_sha256,
                                expected_group_id=group.group_id,
                                expected_step_idx=step_idx,
                                expected_repo_alias=step_repo_alias,
                                expected_step_nonce=step_nonce,
                                actual_return_code=r.return_code,
                                statuses_by_id=statuses_by_id,
                                failure_details=failure_details,
                                collected_test_digests=collected_test_digests,
                                loaded_sources=loaded_sources,
                            )
                            if not ok_rep:
                                exec_status = "contradictory_report"
                                failed_phase = "test"
                                infra_err = rep_err
                                break
                            if step_parser == "junit_xml" and not _pytest_matches_junit(
                                raw_xml_b, step_inst_map
                            ):
                                exec_status = "contradictory_report"
                                failed_phase = "test"
                                infra_err = f"junit_pytest_mismatch:step_{step_idx}"
                                break
                            if rep_doc.get("mapped_binaries"):
                                step_details["mapped_binaries"] = rep_doc[
                                    "mapped_binaries"
                                ]
                            missing_modules = _collection_missing_modules(rep_doc)
                            if missing_modules:
                                step_details["missing_modules"] = missing_modules
                            verified_test_step_count += 1
                            attribution_proven = True
                        else:
                            junit_step_st: dict[str, list[TestInstanceOutcome]] = {}
                            if not _parse_junit_xml_bytes(
                                raw_xml_b, statuses_by_id=statuses_by_id
                            ) or not _parse_junit_xml_bytes(
                                raw_xml_b, statuses_by_id=junit_step_st
                            ):
                                exec_status = "unparsed_or_empty_report"
                                failed_phase = "test"
                                infra_err = (
                                    f"malformed_junit_xml_report:step_{step_idx}"
                                )
                                break
                            step_inst_map, _ = _finalize_parsed_instances(junit_step_st)
                            step_call_count = len(junit_step_st)
                            verified_test_step_count += 1
                            attribution_proven = True
                        step_statuses_after = sum(
                            len(v) for v in statuses_by_id.values()
                        )
                        step_delta_events = step_statuses_after - step_statuses_before
                        # R1: NEVER mark a side executed merely because `r.return_code == 0` (e.g., `--collect-only` with 0 calls)!
                        if step_call_count > 0 or step_delta_events > 0:
                            sides_ran.add(declared_side)
                        step_observations_list.append(
                            {
                                "step_idx": step_idx,
                                "step_id": str(
                                    cmd_spec.get("step_id") or f"step_{step_idx}"
                                ),
                                "side": declared_side,
                                "repo_alias": step_repo_alias,
                                "call_count": step_call_count,
                                "instance_results": step_inst_map,
                                "loaded_sources": step_loaded_map,
                                "report_relpath": rep_rel_key,
                                **step_details,
                            }
                        )
            except TimeoutError:
                exec_status = "timeout"
                failed_phase = failed_phase or "test"
                attribution_proven = False
                infra_err = "group_command_timeout"
            except Exception as exc:  # noqa: BLE001
                exec_status = "infra_error"
                failed_phase = failed_phase or "test"
                attribution_proven = False
                infra_err = f"group_exec_exception:{exc}"
            finally:
                # B5 / M1: Fail-closed cleanup — non-zero or exception aborts and marks technical `cleanup_failed`!
                try:
                    stop_writers = getattr(self.environment, "stop_group_writers", None)
                    if callable(stop_writers):
                        await stop_writers()
                    cln_res = await self.environment.exec(
                        f"python3 {shlex.quote(f'{control_dir}/cleanup_group.py')} {shlex.quote(groot)} {shlex.quote(group_token)}",
                        cwd="/tmp",
                        user="root",
                        timeout_sec=60,
                    )
                    if cln_res.return_code != 0:
                        exec_status = "cleanup_failed"
                        failed_phase = "cleanup"
                        attribution_proven = False
                        infra_err = f"group_cleanup_nonzero_rc:{cln_res.return_code}:{cln_res.stderr or cln_res.stdout}"
                except Exception as cln_exc:  # noqa: BLE001
                    exec_status = "cleanup_failed"
                    failed_phase = "cleanup"
                    attribution_proven = False
                    infra_err = f"group_cleanup_exception:{cln_exc}"

        native = any(
            resolve_test_parser(step, group.parser_version) in NATIVE_COMMANDS
            for step in group.test_commands
        )
        instance_results, contradictions = _finalize_parsed_instances(
            statuses_by_id, aliases=not native
        )
        pytest_scoped_outcomes = {
            k: v for k, v in instance_results.items() if k in collected_test_digests
        }
        ok_grp_fdet, grp_fdet_err, aliased_failure_details = (
            validate_and_canonicalize_pytest_failure_details(
                failure_details,
                collected_digests=collected_test_digests,
                instance_outcomes=pytest_scoped_outcomes,
                allow_valid_short_aliases=True,
            )
        )
        aliased_collected_digests = _add_unambiguous_short_aliases(
            collected_test_digests
        )
        report_complete = (
            expected_test_step_count > 0
            and verified_test_step_count == expected_test_step_count
            and exec_status == "ok"
        )
        if exec_status == "ok":
            if contradictions:
                exec_status = "contradictory_report"
                failed_phase = "test"
                report_complete = False
                infra_err = f"duplicate_or_contradictory_test_ids:{','.join(contradictions[:5])}"
            elif not ok_grp_fdet:
                exec_status = "contradictory_report"
                failed_phase = "test"
                report_complete = False
                infra_err = f"invalid_group_failure_details:{grp_fdet_err}"
            elif not report_complete:
                exec_status = "unparsed_or_empty_report"
                failed_phase = "test"
                infra_err = "no_structured_test_report_produced"
            elif any(rc != 0 for rc in test_return_codes) and not any(
                st in {"fail", "error"} for st in instance_results.values()
            ):
                exec_status = "command_failed_without_failing_test"
                failed_phase = "test"
                report_complete = False
                infra_err = f"nonzero_exit_without_failed_test:{test_return_codes}"

        committed_raw_sha = (
            compute_structured_raw_report_sha256(
                attempt_id=attempt.attempt_id,
                plan_sha256=plan.plan_sha256,
                group_id=group.group_id,
                run_generation=attempt.run_generation,
                step_report_sha256s=step_report_sha256s,
                step_observations=step_observations_list,
                instance_results=instance_results,
                failure_details=aliased_failure_details,
                collected_test_digests=aliased_collected_digests,
                command_return_codes=test_return_codes,
                built_artifacts=built_artifacts,
            )
            if report_complete
            else canonical_sha256(
                {"steps": raw_outputs, "reports": step_report_sha256s}
            )
        )
        return GroupObservation(
            attempt_id=attempt.attempt_id,
            submission_sha256=plan.submission_sha256,
            plan_sha256=plan.plan_sha256,
            group_id=group.group_id,
            run_generation=attempt.run_generation,
            exec_status=exec_status,
            failed_phase=failed_phase,
            attribution_proven=attribution_proven,
            report_complete=report_complete,
            infra_error=infra_err,
            loaded_sources=loaded_sources,
            built_artifacts=built_artifacts,
            sides_executed=tuple(sorted(sides_ran)),
            instance_results=instance_results,
            failure_details=aliased_failure_details,
            collected_test_digests=aliased_collected_digests,
            duplicate_or_contradictory_ids=contradictions,
            command_return_codes=tuple(test_return_codes),
            step_report_sha256s=step_report_sha256s,
            step_observations=tuple(step_observations_list),
            raw_report_sha256=committed_raw_sha,
            evidence_refs=("structured_runner.v1",),
        )

    @override
    async def verify(self) -> VerifierResult:
        mode = resolve_task_verifier_mode(self.task.config)
        if mode != VerifierEnvironmentMode.SEPARATE:
            verdict = self._make_indeterminate_verdict("shared_verifier_mode_forbidden")
            return self._persist_and_return(plan=None, observations=(), verdict=verdict)

        if self._runtime.freeze_status == "agent_violation":
            verdict = self._make_agent_violation_verdict(
                f"agent_workspace_violation:{self._runtime.agent_violation_reason}"
            )
            return self._persist_and_return(plan=None, observations=(), verdict=verdict)

        if self._runtime.freeze_status != "ok" or self._runtime.frozen_manifest is None:
            verdict = self._make_indeterminate_verdict(
                f"missing_valid_freeze_receipt:{self._runtime.freeze_error_code or self._runtime.freeze_status}"
            )
            return self._persist_and_return(plan=None, observations=(), verdict=verdict)

        # Hop-1 check (re-verify if VERIFICATION_START hook reported error or was not run yet)
        if self._runtime.hop1_error is not None:
            verdict = self._make_indeterminate_verdict(
                f"hop1_transfer_failed:{self._runtime.hop1_error}"
            )
            return self._persist_and_return(plan=None, observations=(), verdict=verdict)

        if self._runtime.hop1_verified_submission is None:
            try:
                self._runtime.hop1_verified_submission = reconcile_hop1_on_host(
                    artifacts_dir=self.trial_paths.artifacts_dir,
                    frozen=self._runtime.frozen_manifest,
                    expected_repo_aliases=set(
                        self._runtime.start_ref.writable_repo_roots
                    ),
                    expected_artifact_excludes=self._runtime.start_ref.excluded_untracked_dirs,
                    lock_readonly=True,
                )
            except ArtifactTransferError as exc:
                verdict = self._make_indeterminate_verdict(
                    f"hop1_transfer_failed:{exc.code}"
                )
                return self._persist_and_return(
                    plan=None, observations=(), verdict=verdict
                )

        # Hop-2 check inside the separate verifier environment
        try:
            hop2_sub = await reconcile_hop2_in_verifier_env(
                verifier_env=self.environment,
                frozen=self._runtime.frozen_manifest,
            )
        except ArtifactTransferError as exc:
            verdict = self._make_indeterminate_verdict(
                f"hop2_transfer_failed:{exc.code}"
            )
            return self._persist_and_return(plan=None, observations=(), verdict=verdict)

        if (
            hop2_sub.submission_sha256
            != self._runtime.hop1_verified_submission.submission_sha256
        ):
            verdict = self._make_indeterminate_verdict(
                "hop1_hop2_submission_digest_mismatch"
            )
            return self._persist_and_return(plan=None, observations=(), verdict=verdict)

        backend = self._runtime.backend
        plan = backend.plan(copy.deepcopy(self._runtime.attempt_ctx), hop2_sub)
        ok_plan_ctx, plan_ctx_err = plan.verify_matches_context(
            self._runtime.attempt_ctx
        )
        if not ok_plan_ctx or plan.submission_sha256 != hop2_sub.submission_sha256:
            verdict = self._make_indeterminate_verdict(
                plan_ctx_err if not ok_plan_ctx else "plan_submission_sha256_mismatch",
                submission_sha256=hop2_sub.submission_sha256,
            )
            return self._persist_and_return(plan=plan, observations=(), verdict=verdict)

        if plan.is_terminal:
            verdict = backend.decide(
                copy.deepcopy(self._runtime.attempt_ctx), copy.deepcopy(plan), ()
            )
            return self._persist_and_return(plan=plan, observations=(), verdict=verdict)

        frozen_plan = copy.deepcopy(plan)
        ordered_groups = _topological_group_order(frozen_plan.groups)
        observations: list[GroupObservation] = []
        for group in ordered_groups:
            obs = await self._execute_group_in_environment(
                self._runtime.attempt_ctx, frozen_plan, group
            )
            observations.append(obs)
            # B5 / M1: Abort subsequent groups immediately if cleanup failed so unreset state never leaks!
            if obs.exec_status == "cleanup_failed":
                break

        obs_tuple = tuple(observations)
        ok_post_ctx, post_ctx_err = frozen_plan.verify_matches_context(
            self._runtime.attempt_ctx
        )
        if not ok_post_ctx:
            verdict = self._make_indeterminate_verdict(
                post_ctx_err,
                submission_sha256=hop2_sub.submission_sha256,
            )
            return self._persist_and_return(
                plan=frozen_plan, observations=obs_tuple, verdict=verdict
            )

        # M3: Always pass `obs_tuple` into `backend.decide` so order-independent proven failures (`0`)
        # are preserved even when another sibling group had a technical failure or missing observation!
        verdict = backend.decide(
            copy.deepcopy(self._runtime.attempt_ctx),
            copy.deepcopy(frozen_plan),
            obs_tuple,
        )
        return self._persist_and_return(
            plan=frozen_plan, observations=obs_tuple, verdict=verdict
        )


def verify_observations_against_raw_reports(
    attempt_dir: Path,
    attempt: AttemptContext,
    plan: ExecutionPlan,
    observations: Sequence[GroupObservation],
) -> str | None:
    """M2: Re-read, hash-check, and re-parse on-disk per-step raw reports against `observations`."""
    if attempt.evidence_mode != "structured_report" or plan.is_terminal:
        return None
    obs_by_gid = {o.group_id: o for o in observations}
    if len(obs_by_gid) != len(observations):
        return "duplicate_group_observations"
    for grp in plan.groups:
        obs = obs_by_gid.get(grp.group_id)
        if obs is None:
            continue
        if "structured_runner.v1" not in obs.evidence_refs:
            return f"missing_structured_runner_evidence_ref:{grp.group_id}"
        if obs.exec_status != "ok" or not obs.report_complete:
            continue
        base_off = (
            len(grp.prep_commands)
            + len(grp.native_rebuild_commands)
            + len(grp.build_commands)
        )
        safe_grp = encode_collision_free_id(grp.group_id, label="group_id")
        junit_pytest_steps: set[int] = set()
        planned_steps: list[tuple[int, str, str, str, str, str]] = []
        for t_off, c_spec in enumerate(grp.test_commands):
            c_argv = [str(x) for x in (c_spec.get("argv") or ())]
            if not c_argv:
                continue
            s_idx = base_off + t_off
            s_id = str(c_spec.get("step_id") or f"step_{s_idx}")
            s_side = str(c_spec.get("side") or "primary")
            raw_cwd = str(c_spec.get("cwd") or "/workspace")
            if raw_cwd == "/workspace" or raw_cwd.startswith("/workspace/"):
                s_repo = "primary"
            elif raw_cwd.startswith("/companions/"):
                s_repo = (
                    f"companion:{raw_cwd.removeprefix('/companions/').split('/', 1)[0]}"
                )
            else:
                s_repo = grp.repo_alias
            s_parser = resolve_test_parser(c_spec, grp.parser_version)
            if s_parser == "junit_xml" and strip_pytest_launcher_prefix(c_argv)[0]:
                junit_pytest_steps.add(s_idx)
            ext = "xml" if s_parser == "junit_xml" else "json"
            rep_rel = (
                f"raw_reports/gen{obs.run_generation}_{safe_grp}_step{s_idx}.{ext}"
            )
            planned_steps.append((s_idx, s_id, s_side, s_repo, s_parser, rep_rel))

        if (
            len(obs.step_observations) != len(planned_steps)
            or len(obs.command_return_codes) != len(planned_steps)
            or set(obs.step_report_sha256s.keys()) != {p[5] for p in planned_steps}
        ):
            return f"step_or_report_count_mismatch:{grp.group_id}"

        statuses_by_id: dict[str, list[TestInstanceOutcome]] = {}
        failure_details: dict[str, dict[str, Any]] = {}
        collected_digests: dict[str, dict[str, Any]] = {}
        loaded_sources: dict[str, str] = {}
        for t_i, (
            so,
            (s_idx, s_id, s_side, s_repo, s_parser, rep_rel),
        ) in enumerate(zip(obs.step_observations, planned_steps, strict=True)):
            if (
                so.get("step_idx") != s_idx
                or str(so.get("step_id") or "") != s_id
                or str(so.get("side") or "primary") != s_side
                or str(so.get("repo_alias") or "primary") != s_repo
                or str(so.get("report_relpath") or "") != rep_rel
            ):
                return f"step_metadata_mismatch:{grp.group_id}:{s_id}"
            rep_path = attempt_dir / rep_rel
            if not rep_path.is_file() or rep_path.is_symlink():
                return f"missing_raw_report_file:{rep_rel}"
            raw_b = rep_path.read_bytes()
            if sha256_bytes(raw_b) != obs.step_report_sha256s.get(rep_rel):
                return f"raw_report_sha256_mismatch:{rep_rel}"
            raw_xml = raw_b
            if s_idx in junit_pytest_steps:
                aux = rep_path.with_suffix(".json")
                if aux.is_symlink() or not aux.is_file():
                    return f"missing_auxiliary_pytest_report:{rep_rel}"
                raw_b = aux.read_bytes()
                if sha256_bytes(raw_b) != so.get("pytest_report_sha256"):
                    return f"auxiliary_report_sha256_mismatch:{rep_rel}"
            if s_parser == "pytest" or s_idx in junit_pytest_steps:
                try:
                    rep_doc = json.loads(raw_b.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    return f"malformed_raw_report_json:{rep_rel}"
                (
                    ok_rep,
                    rep_err,
                    step_calls,
                    step_inst,
                    step_loaded,
                ) = _validate_and_ingest_pytest_report_doc(
                    rep_doc,
                    expected_attempt_id=obs.attempt_id,
                    expected_run_generation=obs.run_generation,
                    expected_plan_sha256=obs.plan_sha256,
                    expected_group_id=obs.group_id,
                    expected_step_idx=s_idx,
                    expected_repo_alias=s_repo,
                    expected_step_nonce=None,
                    actual_return_code=int(obs.command_return_codes[t_i]),
                    statuses_by_id=statuses_by_id,
                    failure_details=failure_details,
                    collected_test_digests=collected_digests,
                    loaded_sources=loaded_sources,
                )
                if not ok_rep:
                    return f"invalid_raw_report_doc:{rep_rel}:{rep_err}"
                if s_idx in junit_pytest_steps and not _pytest_matches_junit(
                    raw_xml, step_inst
                ):
                    return f"junit_pytest_mismatch:{rep_rel}"
                if (
                    so.get("instance_results") != step_inst
                    or so.get("call_count") != step_calls
                    or so.get("loaded_sources") != step_loaded
                    or so.get("mapped_binaries", {})
                    != rep_doc.get("mapped_binaries", {})
                    or so.get("missing_modules", {})
                    != _collection_missing_modules(rep_doc)
                ):
                    return f"step_observation_contradicts_raw_report:{rep_rel}"
            elif s_parser in NATIVE_COMMANDS:
                try:
                    native_results, native_files = parse_report(
                        raw_b,
                        parser=s_parser,
                        expected_argv=tuple(
                            grp.test_commands[s_idx - base_off]["argv"]
                        ),
                        suite=grp.assembled_repo_trees["primary"],
                        attempt=obs.attempt_id,
                        generation=obs.run_generation,
                        plan=obs.plan_sha256,
                        group=grp.group_id,
                        index=s_idx,
                        alias=s_repo,
                        nonce=None,
                        rc=obs.command_return_codes[t_i],
                    )
                except (TypeError, ValueError, KeyError, UnicodeError):
                    return f"malformed_native_report:{rep_rel}"
                if (
                    so.get("instance_results") != native_results
                    or so.get("call_count") != len(native_results)
                    or so.get("loaded_sources") != native_files
                ):
                    return f"native_step_contradicts_raw_report:{rep_rel}"
                for name, state in native_results.items():
                    statuses_by_id.setdefault(name, []).append(state)
                loaded_sources.update(native_files)
            elif s_parser == "junit_xml":
                j_step: dict[str, list[TestInstanceOutcome]] = {}
                if not _parse_junit_xml_bytes(
                    raw_b, statuses_by_id=statuses_by_id
                ) or not _parse_junit_xml_bytes(raw_b, statuses_by_id=j_step):
                    return f"malformed_raw_junit_xml:{rep_rel}"
                j_inst, _ = _finalize_parsed_instances(j_step)
                if so.get("instance_results") != j_inst or so.get("call_count") != len(
                    j_step
                ):
                    return f"junit_step_contradicts_raw_report:{rep_rel}"
            else:
                return f"unsupported_step_parser_on_replay:{s_parser}"

        native = any(step[4] in NATIVE_COMMANDS for step in planned_steps)
        re_inst, re_contra = _finalize_parsed_instances(
            statuses_by_id, aliases=not native
        )
        re_pytest_outcomes = {
            k: v for k, v in re_inst.items() if k in collected_digests
        }
        ok_re_fdet, re_fdet_err, re_fdet = (
            validate_and_canonicalize_pytest_failure_details(
                failure_details,
                collected_digests=collected_digests,
                instance_outcomes=re_pytest_outcomes,
                allow_valid_short_aliases=True,
            )
        )
        if not ok_re_fdet:
            return f"invalid_group_failure_details:{grp.group_id}:{re_fdet_err}"
        re_cdig = _add_unambiguous_short_aliases(collected_digests)
        if collected_digests or obs.failure_details:
            ok_obs_fdet, obs_fdet_err, _ = (
                validate_and_canonicalize_pytest_failure_details(
                    obs.failure_details,
                    collected_digests=obs.collected_test_digests,
                    instance_outcomes={
                        k: v
                        for k, v in obs.instance_results.items()
                        if k in collected_digests
                    },
                    allow_valid_short_aliases=True,
                )
            )
            if not ok_obs_fdet:
                return (
                    f"invalid_observation_failure_details:{grp.group_id}:{obs_fdet_err}"
                )
        if (
            re_contra
            or re_inst != obs.instance_results
            or re_fdet != obs.failure_details
            or re_cdig != obs.collected_test_digests
            or loaded_sources != obs.loaded_sources
        ):
            return f"summary_observation_contradicts_raw_reports:{grp.group_id}"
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
            return f"raw_report_binding_sha_mismatch:{grp.group_id}"
    return None
