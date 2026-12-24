"""Protocol-agnostic `overlay_plan.v1` verifier overlay assembler (`evalcraft-design.md` §5.2 & §6.2).

Preserves legitimate model product edits in mixed files (`anchored_splice`, `rust_eof_mod_append`,
approved `git_apply_3way`) without whole-file resetting mixed files to `B` or `G`.
"""

from __future__ import annotations

import ast
import codecs
import hashlib
import io
import os
import re
import subprocess
import symtable
import tempfile
import tokenize
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from harbor.swe_harbor.contracts import (
    sha256_bytes,
    validate_safe_relpath,
    validate_tree_structure_and_symlinks,
)
from harbor.swe_harbor.errors import FreezeIntegrityError, SWEHarborError

_VALID_OVERLAY_OPS = frozenset(
    {
        "file_put",
        "file_delete",
        "rust_eof_mod_append",
        "anchored_splice",
        "git_apply_3way",
    }
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DEDICATED_VERIFIER_DIRS = frozenset(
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


class OverlayPlanCorruptError(SWEHarborError):
    """Raised when the frozen `overlay_plan.v1` itself is malformed or its payload digest fails."""

    def __init__(self, message: str, *, code: str = "overlay_plan_corrupt") -> None:
        super().__init__(message, code=code)


@dataclass(frozen=True)
class OverlayAssemblyResult:
    status: Literal["applied", "tampered", "inconclusive_overlay_conflict"]
    reason: str
    assembled_files: dict[str, bytes]
    assembled_modes: dict[str, str]
    spliced_line_ranges: dict[str, tuple[tuple[int, int], ...]] = field(
        default_factory=dict
    )


def is_exclusive_verifier_test_path(relpath: str) -> bool:
    """Return True only if `relpath` is an exclusive dedicated test/fixture path (never a product source file)."""
    posix = PurePosixPath(relpath)
    parts_lower = [p.lower() for p in posix.parts[:-1]]
    if any(p in _DEDICATED_VERIFIER_DIRS for p in parts_lower):
        return True
    name_lower = posix.name.lower()
    stem_lower = posix.stem.lower()
    if name_lower.startswith(("test_", "tb_eval_")) or stem_lower.endswith(
        ("_test", "_tests", ".test", ".spec", "_spec")
    ):
        return True
    return bool(posix.stem.endswith(("Test", "Tests", "IT", "Spec")))


_AUTHORIZED_3WAY_HARNESS_CONFIG_NAMES: frozenset[str] = frozenset(
    {
        "Cargo.toml",
        "Cargo.lock",
        "CMakeLists.txt",
        "Makefile",
        "GNUmakefile",
        "meson.build",
        "BUILD",
        "BUILD.bazel",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
        "pyproject.toml",
        "setup.cfg",
        "pytest.ini",
        "tox.ini",
        "package.json",
        "tsconfig.json",
        "vitest.config.ts",
        "vitest.config.js",
        "jest.config.js",
        "jest.config.ts",
        ".rspec",
    }
)


def is_authorized_3way_overlay_path(
    relpath: str,
    *,
    exclusive_verifier_path_fn: Callable[[str], bool] = is_exclusive_verifier_test_path,
) -> bool:
    """Return True ONLY for dedicated verifier test/fixture paths or frozen build/harness config files (`R3`/`B4`)."""
    if exclusive_verifier_path_fn(relpath):
        return True
    return PurePosixPath(relpath).name in _AUTHORIZED_3WAY_HARNESS_CONFIG_NAMES


_FORBIDDEN_DECORATOR_CALL_NAMES = frozenset(
    {
        "__import__",
        "compile",
        "delattr",
        "eval",
        "exec",
        "globals",
        "import_module",
        "locals",
        "setattr",
        "vars",
    }
)


_ALLOWED_PYTHON_TEST_CLASS_LIFECYCLE_METHODS = frozenset(
    {
        "setUp",
        "tearDown",
        "setUpClass",
        "tearDownClass",
        "setup_method",
        "teardown_method",
        "setup_class",
        "teardown_class",
        "setup_function",
        "teardown_function",
        "setup",
        "teardown",
    }
)


def _fn_body_returns_non_none_value(
    fn_stmt: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    """Return True if `fn_stmt`'s own scope (excluding nested defs/classes/lambdas) contains `return <non-None>` (`B1`)."""
    stack: list[ast.AST] = list(fn_stmt.body)
    while stack:
        node = stack.pop()
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        if (
            isinstance(node, ast.Return)
            and node.value is not None
            and not (isinstance(node.value, ast.Constant) and node.value.value is None)
        ):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _is_valid_python_inline_test_fn_def(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    """B1: Require inline Python test function to have valid test name, safe decorators, zero undecorated params, and void return (unless `*selftest*`)."""
    if not _is_valid_python_inline_test_fn_name(stmt.name):
        return False
    if _has_unsafe_python_decorator(stmt.decorator_list):
        return False
    has_params = bool(
        stmt.args.posonlyargs
        or stmt.args.args
        or stmt.args.kwonlyargs
        or stmt.args.vararg is not None
        or stmt.args.kwarg is not None
    )
    if has_params and not stmt.decorator_list:
        return False
    return not (
        "selftest" not in stmt.name.lower() and _fn_body_returns_non_none_value(stmt)
    )


def _is_valid_python_inline_test_fn_name(name: str) -> bool:
    return (
        name == "test"
        or name.startswith(("test_", "_test", "_inline_test"))
        or "selftest" in name.lower()
        or name.lower().endswith(("_test", "_tests"))
    )


def _is_valid_python_inline_test_class_def(stmt: ast.ClassDef) -> bool:
    """B1: Require `Test*` inline class to contain >= 1 real `test*` method, zero `__init__`/`__new__`, and zero non-test public methods."""
    stripped = stmt.name.lstrip("_")
    if not (
        (stmt.name.startswith(("Test", "_Test")) and len(stripped) > 4)
        or stmt.name.lower().endswith(("_test", "_tests"))
    ):
        return False
    if _has_unsafe_python_decorator(stmt.decorator_list):
        return False
    saw_test_method = False
    for item in stmt.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if item.name in {"__init__", "__new__"}:
                return False
            if _has_unsafe_python_decorator(item.decorator_list):
                return False
            if item.name == "test" or item.name.startswith("test_"):
                method_extra_params = bool(
                    [*item.args.posonlyargs, *item.args.args][1:]
                    or item.args.kwonlyargs
                    or item.args.vararg is not None
                    or item.args.kwarg is not None
                )
                if method_extra_params and not item.decorator_list:
                    return False
                if _fn_body_returns_non_none_value(item):
                    return False
                saw_test_method = True
            elif (
                item.name in _ALLOWED_PYTHON_TEST_CLASS_LIFECYCLE_METHODS
                or item.name.startswith("_")
            ):
                continue
            else:
                return False
        elif (
            (
                isinstance(item, ast.Expr)
                and isinstance(item.value, ast.Constant)
                and isinstance(item.value.value, str)
            )
            or isinstance(item, ast.Pass)
            or (
                isinstance(item, ast.Assign)
                and all(
                    isinstance(t, ast.Name)
                    and t.id != "__test__"
                    and (t.id == "pytestmark" or t.id.startswith("_"))
                    for t in item.targets
                )
            )
        ):
            continue
        else:
            return False
    return saw_test_method


def _has_unsafe_python_decorator(decorators: Sequence[ast.expr]) -> bool:
    for dec in decorators:
        for sub in ast.walk(dec):
            if isinstance(sub, ast.NamedExpr):
                return True
            if isinstance(sub, ast.Call):
                fn = sub.func
                if (
                    isinstance(fn, ast.Name)
                    and fn.id in _FORBIDDEN_DECORATOR_CALL_NAMES
                ):
                    return True
                if isinstance(
                    fn, ast.Attribute
                ) and fn.attr in _FORBIDDEN_DECORATOR_CALL_NAMES | {
                    "__setitem__",
                    "__delitem__",
                }:
                    return True
    return False


def _mask_brace_lang_comments_and_literals(src: str, *, is_rust: bool) -> str | None:
    """Mask comments and string/char literal bodies with spaces while preserving delimiters & line structure."""
    out: list[str] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            depth = 1
            while i < n and depth > 0:
                c0 = src[i]
                c1 = src[i + 1] if i + 1 < n else ""
                if is_rust and c0 == "/" and c1 == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif c0 == "*" and c1 == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if c0 == "\n" else " ")
                    i += 1
            if depth != 0:
                return None
            continue
        if is_rust and ch in ("r", "b"):
            # Check Rust raw string `r#"..."#` / `br#"..."#` or byte string `b"..."`
            j = i
            if src[j] == "b":
                j += 1
            if j < n and src[j] == "r":
                j += 1
                hashes = 0
                while j < n and src[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and src[j] == '"':
                    out.append(" " * (j - i) + '"')
                    j += 1
                    close_seq = '"' + ("#" * hashes)
                    end_idx = src.find(close_seq, j)
                    if end_idx < 0:
                        return None
                    for k in range(j, end_idx):
                        out.append("\n" if src[k] == "\n" else " ")
                    out.append('"' + (" " * hashes))
                    i = end_idx + len(close_seq)
                    continue
        if ch == '"':
            out.append('"')
            i += 1
            closed = False
            while i < n:
                c0 = src[i]
                if c0 == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c0 == '"':
                    out.append('"')
                    i += 1
                    closed = True
                    break
                out.append("\n" if c0 == "\n" else " ")
                i += 1
            if not closed:
                return None
            continue
        if ch == "'":
            if is_rust:
                # Distinguish Rust char literal ('x' or '\...') from lifetime ('a)
                if i + 2 < n and src[i + 1] != "\\" and src[i + 2] == "'":
                    out.append("' '")
                    i += 3
                    continue
                if i + 1 < n and src[i + 1] == "\\":
                    end_q = src.find("'", i + 2)
                    if end_q < 0:
                        return None
                    out.append("'" + (" " * (end_q - i - 1)) + "'")
                    i = end_q + 1
                    continue
                out.append("'")
                i += 1
                continue
            out.append("'")
            i += 1
            closed_c = False
            while i < n:
                c0 = src[i]
                if c0 == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c0 == "'":
                    out.append("'")
                    i += 1
                    closed_c = True
                    break
                if c0 == "\n":
                    return None
                out.append(" ")
                i += 1
            if not closed_c:
                return None
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _advance_balanced_delim(
    src: str, open_idx: int, open_ch: str, close_ch: str
) -> int | None:
    if open_idx >= len(src) or src[open_idx] != open_ch:
        return None
    depth = 0
    for idx in range(open_idx, len(src)):
        ch = src[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx + 1
        elif ch in "([{":
            pass
    return None


_RUST_MOD_HDR_RE = re.compile(
    r"^(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
)
_RUST_FN_HDR_RE = re.compile(
    r"^(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:const|async|unsafe)\s+)*fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)


def _is_entire_rust_chunk_inline_tests(chunk_text: str) -> bool:
    """Prove EVERY top-level item from byte 0 to EOF in a Rust splice/anchor belongs to test code (`R3`)."""
    clean = _mask_brace_lang_comments_and_literals(chunk_text, is_rust=True)
    if clean is None:
        return False
    n = len(clean)
    pos = 0
    saw_item = False
    while pos < n:
        while pos < n and clean[pos].isspace():
            pos += 1
        if pos >= n:
            break
        attrs: list[str] = []
        while pos < n and clean[pos] == "#":
            if pos + 1 < n and clean[pos + 1] == "!":
                return False
            idx_b = pos + 1
            while idx_b < n and clean[idx_b].isspace():
                idx_b += 1
            if idx_b >= n or clean[idx_b] != "[":
                return False
            end_b = _advance_balanced_delim(clean, idx_b, "[", "]")
            if end_b is None:
                return False
            compact_attr = "#" + re.sub(r"\s+", "", clean[idx_b:end_b])
            attrs.append(compact_attr)
            pos = end_b
            while pos < n and clean[pos].isspace():
                pos += 1
        if pos >= n:
            return False

        has_cfg_test = any(a == "#[cfg(test)]" for a in attrs)
        has_test_fn_attr = any(
            a in {"#[test]", "#[rstest]"}
            or a.endswith("::test]")
            or a.startswith(("#[test(", "#[rstest("))
            or "::test(" in a
            for a in attrs
        )

        tail = clean[pos:]
        m_mod = _RUST_MOD_HDR_RE.match(tail)
        if m_mod is not None:
            mod_name = str(m_mod.group(1))
            if not (
                has_cfg_test or mod_name == "tests" or mod_name.startswith("tb_eval_")
            ):
                return False
            brace_idx = pos + m_mod.end() - 1
            after_brace = _advance_balanced_delim(clean, brace_idx, "{", "}")
            if after_brace is None:
                return False
            saw_item = True
            pos = after_brace
            continue

        m_fn = _RUST_FN_HDR_RE.match(tail)
        if m_fn is not None:
            if not (has_cfg_test or has_test_fn_attr):
                return False
            scan = pos + m_fn.end()
            brace_idx = -1
            while scan < n:
                if clean[scan] == "(":
                    nxt_p = _advance_balanced_delim(clean, scan, "(", ")")
                    if nxt_p is None:
                        return False
                    scan = nxt_p
                    continue
                if clean[scan] == "{":
                    brace_idx = scan
                    break
                if clean[scan] == ";":
                    return False
                scan += 1
            if brace_idx < 0:
                return False
            after_fn = _advance_balanced_delim(clean, brace_idx, "{", "}")
            if after_fn is None:
                return False
            saw_item = True
            pos = after_fn
            continue

        if not has_cfg_test:
            return False
        # Strictly `#[cfg(test)]`-gated auxiliary item (e.g. `#[cfg(test)] use ...;` or `#[cfg(test)] const ...;`)
        scan_g = pos
        advanced = False
        while scan_g < n:
            if clean[scan_g] == ";":
                pos = scan_g + 1
                saw_item = True
                advanced = True
                break
            if clean[scan_g] == "{":
                after_g = _advance_balanced_delim(clean, scan_g, "{", "}")
                if after_g is None:
                    return False
                pos = after_g
                saw_item = True
                advanced = True
                break
            scan_g += 1
        if not advanced:
            return False
    return saw_item


_OTHER_TOP_TEST_ITEM_RE = re.compile(
    r"^(?:"
    r"(?:DOCTEST_[A-Za-z0-9_]+|TEST_CASE|TEST_F|TEST_P|TEST|BOOST_AUTO_TEST_CASE)\s*\("
    r"|func\s+Test[A-Z0-9_][A-Za-z0-9_]*\s*\("
    r"|(?:(?:static|inline|const|unsigned|signed)\s+)*(?:int|void|bool|auto)\s+"
    r"(?:test_[A-Za-z0-9_]+|_test_[A-Za-z0-9_]+|_inline_selftest[A-Za-z0-9_]*)\s*\("
    r"|(?:describe|it|test)\s*\("
    r")"
)
_PREPROC_TEST_IF_RE = re.compile(
    r"^#\s*(?:ifdef\s+(?:UNIT_TEST|TESTING|ENABLE_TESTS)\b|if\s+defined\s*\(\s*(?:UNIT_TEST|TESTING|ENABLE_TESTS)\s*\))"
)
_PREPROC_ANY_IF_RE = re.compile(r"^#\s*(?:ifdef|ifndef|if)\b")
_PREPROC_ENDIF_RE = re.compile(r"^#\s*endif\b")


def _is_single_preproc_test_guarded_block(clean: str) -> bool:
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(lines) < 2 or not _PREPROC_TEST_IF_RE.match(lines[0]):
        return False
    depth = 0
    for idx, ln in enumerate(lines):
        if _PREPROC_ANY_IF_RE.match(ln):
            depth += 1
        elif _PREPROC_ENDIF_RE.match(ln):
            depth -= 1
            if depth == 0:
                return idx == len(lines) - 1
            if depth < 0:
                return False
        elif depth <= 0:
            return False
    return False


def _is_entire_other_chunk_inline_tests(chunk_text: str) -> bool:
    """Prove EVERY top-level item in a C/C++/Go/JS mixed-file splice/anchor belongs to test code (`R3`)."""
    clean = _mask_brace_lang_comments_and_literals(chunk_text, is_rust=False)
    if clean is None:
        return False
    if _is_single_preproc_test_guarded_block(clean):
        return True
    n = len(clean)
    pos = 0
    saw_item = False
    while pos < n:
        while pos < n and clean[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = _OTHER_TOP_TEST_ITEM_RE.match(clean[pos:])
        if m is None:
            return False
        paren_idx = pos + m.end() - 1
        after_paren = _advance_balanced_delim(clean, paren_idx, "(", ")")
        if after_paren is None:
            return False
        scan = after_paren
        while scan < n and clean[scan].isspace():
            scan += 1
        if scan < n and clean[scan] == "{":
            after_body = _advance_balanced_delim(clean, scan, "{", "}")
            if after_body is None:
                return False
            scan = after_body
            while scan < n and clean[scan] in (" ", "\t"):
                scan += 1
            if scan < n and clean[scan] == ")":
                # JS `describe("...", () => { ... });` closing paren
                return False
        elif scan < n and clean[scan] == ";":
            scan += 1
        else:
            # Handle `func TestX(...) ReturnType { ... }` or `describe("...", function() { ... })`
            # Wait: for `describe(...)`, `after_paren` already closed `describe(...)`!
            if clean[pos:].startswith(("describe", "it", "test")):
                pos = scan
                saw_item = True
                continue
            return False
        while scan < n and clean[scan] in (" ", "\t", ";"):
            scan += 1
        pos = scan
        saw_item = True
    return saw_item


def _is_authorized_inline_test_chunk(relpath: str, chunk_text: str) -> bool:
    """Verify that a mixed-file splice target/payload or `region_exact` anchor contains ONLY inline test code (`R3`)."""
    if not chunk_text.strip():
        return False
    lower_p = relpath.lower()
    if lower_p.endswith(".py"):
        # Must parse as top-level Python module statements (rejects indented product function body lines like `return a + b`)
        first_code_line = next(
            (
                ln
                for ln in chunk_text.splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ),
            "",
        )
        if not first_code_line or first_code_line[0] in (" ", "\t"):
            return False
        try:
            mod = ast.parse(chunk_text)
        except SyntaxError:
            return False
        if not mod.body:
            return False
        saw_test_def = False
        for stmt in mod.body:
            if isinstance(stmt, ast.Import):
                continue
            if isinstance(stmt, ast.ImportFrom):
                if any(alias.name == "*" for alias in stmt.names):
                    return False
                continue
            if isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and _is_valid_python_inline_test_fn_def(stmt):
                saw_test_def = True
                continue
            if isinstance(
                stmt, ast.ClassDef
            ) and _is_valid_python_inline_test_class_def(stmt):
                saw_test_def = True
                continue
            return False
        return saw_test_def
    if lower_p.endswith(".rs"):
        return _is_entire_rust_chunk_inline_tests(chunk_text)
    return _is_entire_other_chunk_inline_tests(chunk_text)


def _extract_python_top_pure_imports(
    mod: ast.Module,
) -> dict[str, tuple[str, str, int, str]]:
    """Map module-level names bound SOLELY by a single pure `import` / `from ... import` to their canonical target."""
    import_specs: dict[str, list[tuple[str, str, int, str]]] = {}
    other_assigned: set[str] = set()
    for stmt in mod.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                spec_target = alias.name if alias.asname is not None else bound
                import_specs.setdefault(bound, []).append(
                    ("import", spec_target, 0, spec_target)
                )
        elif isinstance(stmt, ast.ImportFrom):
            mod_n = stmt.module or ""
            lvl = int(stmt.level or 0)
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                import_specs.setdefault(bound, []).append(
                    ("from", mod_n, lvl, alias.name)
                )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            other_assigned.add(stmt.name)
        else:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and isinstance(
                    sub.ctx, (ast.Store, ast.Del)
                ):
                    other_assigned.add(sub.id)
    pure: dict[str, tuple[str, str, int, str]] = {}
    for name, specs in import_specs.items():
        if name not in other_assigned and len(set(specs)) == 1:
            pure[name] = specs[0]
    return pure


def _collect_symtable_nested_globals(
    st: symtable.SymbolTable,
) -> tuple[set[str], set[str]]:
    referenced_globals: set[str] = set()
    declared_globals: set[str] = set()
    for child in st.get_children():
        for sym in child.get_symbols():
            sname = sym.get_name()
            if sym.is_declared_global():
                declared_globals.add(sname)
            if sym.is_global() and sym.is_referenced():
                referenced_globals.add(sname)
        c_ref, c_decl = _collect_symtable_nested_globals(child)
        referenced_globals.update(c_ref)
        declared_globals.update(c_decl)
    return referenced_globals, declared_globals


_PEP263_COOKIE_RE = re.compile(rb"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)")


def detect_python_source_encoding(
    raw: bytes, *, allow_undeclared_latin1: bool = True
) -> tuple[bool, str, str, bool]:
    """Detect Python source encoding & decode cleanly (`(ok, text, body_codec_name, has_utf8_bom)`) (`R3a`, `R3b`)."""
    if b"\x00" in raw:
        return False, "", "", False
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    try:
        enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        decoded = raw.decode(enc)
        canon_name = codecs.lookup(enc).name
        body_enc = "utf-8" if canon_name == "utf-8-sig" else canon_name
        return True, decoded, body_enc, has_bom
    except (SyntaxError, LookupError, UnicodeDecodeError):
        if not allow_undeclared_latin1:
            return False, "", "", has_bom
        body = raw[3:] if has_bom else raw
        if any(_PEP263_COOKIE_RE.match(ln) for ln in body.splitlines()[:2]):
            return False, "", "", has_bom
        return True, body.decode("latin-1"), codecs.lookup("latin-1").name, has_bom


def decode_python_source_strict(raw: bytes) -> tuple[bool, str]:
    """Strictly decode Python bytes via PEP 263 / UTF-8 / UTF-8-BOM without `errors='replace'` or undeclared fallback (`R3b`)."""
    ok, txt, _, _ = detect_python_source_encoding(raw, allow_undeclared_latin1=False)
    return ok, txt


def decode_python_source_bytes(raw: bytes) -> tuple[bool, str]:
    """Decode Python source bytes honoring UTF-8 BOM, PEP 263 `# -*- coding: ... -*-`, and raw 8-bit comments (`R3`, `B4`)."""
    ok, txt, _, _ = detect_python_source_encoding(raw, allow_undeclared_latin1=True)
    return ok, txt


def _encode_text_for_target_codec(text: str, body_enc: str) -> tuple[bool, bytes]:
    """Encode `text` in `body_enc` without mid-file BOM (`U+FEFF`) and verify exact round-trip decoding (`R3a`)."""
    if "\ufeff" in text:
        return False, b""
    try:
        encoded = text.encode(body_enc)
        if encoded.decode(body_enc) != text:
            return False, b""
        return True, encoded
    except (LookupError, UnicodeEncodeError, UnicodeDecodeError):
        return False, b""


def _inspect_python_dunder_all(
    mod: ast.Module,
) -> tuple[bool, set[str], bool]:
    """Return `(has_dunder_all_stmt, static_exported_names, has_dynamic_dunder_all)` (`B1`)."""
    has_stmt = False
    is_dynamic = False
    exported: set[str] = set()
    for stmt in mod.body:
        val: ast.expr | None = None
        matched_all = False
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
            or (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "__all__"
            )
            or (
                isinstance(stmt, ast.AugAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "__all__"
            )
        ):
            matched_all = True
            val = stmt.value
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "__all__"
        ):
            matched_all = True
            attr = stmt.value.func.attr
            args = stmt.value.args
            if (
                attr == "append"
                and len(args) == 1
                and isinstance(args[0], ast.Constant)
                and isinstance(args[0].value, str)
            ):
                exported.add(args[0].value)
                has_stmt = True
                continue
            if attr == "extend" and len(args) == 1:
                val = args[0]
            else:
                has_stmt = True
                is_dynamic = True
                continue
        if matched_all:
            has_stmt = True
            if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
                for elt in val.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        exported.add(elt.value)
                    else:
                        is_dynamic = True
            elif val is not None:
                is_dynamic = True
    return has_stmt, exported, is_dynamic


def _extract_python_dunder_all_names(source_text: str) -> set[str]:
    """Extract string literal names exported via `__all__` (`B1`)."""
    try:
        mod = ast.parse(source_text)
    except SyntaxError:
        return set()
    _, exported, _ = _inspect_python_dunder_all(mod)
    return exported


def _compute_python_star_export_names(
    relpath: str,
    workspace_tree: dict[str, bytes],
    *,
    strict_encoding: bool = False,
) -> set[str]:
    """B1: Resolve `from <target> import *` candidates — static `__all__` first, else non-underscore top-level bindings."""
    raw = workspace_tree.get(relpath)
    if raw is None:
        return set()
    ok_t, t_txt, _, _ = detect_python_source_encoding(
        raw, allow_undeclared_latin1=not strict_encoding
    )
    if not ok_t:
        return set()
    try:
        t_mod = ast.parse(t_txt)
        t_st = symtable.symtable(t_txt, relpath, "exec")
    except (SyntaxError, ValueError):
        return set()
    top_bound = {
        s.get_name() for s in t_st.get_symbols() if s.is_assigned() or s.is_imported()
    }
    has_all, static_all, is_dyn = _inspect_python_dunder_all(t_mod)
    if has_all and not is_dyn:
        return set(static_all)
    if is_dyn:
        return top_bound
    return {nm for nm in top_bound if not nm.startswith("_")}


def _flatten_ast_attr_chain(node: ast.expr) -> tuple[str, ...] | None:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return tuple(parts)
    return None


def _extract_externally_imported_symbols(
    target_relpath: str,
    workspace_tree: dict[str, bytes] | None,
    *,
    strict_encoding: bool = False,
    _visited: frozenset[str] = frozenset(),
) -> set[str]:
    """Find symbols imported, star-re-exported, or accessed via module aliases from `target_relpath` (`B1`)."""
    if (
        workspace_tree is None
        or len(workspace_tree) == 0
        or not target_relpath.lower().endswith(".py")
        or target_relpath in _visited
    ):
        return set()
    no_ext = target_relpath[:-3].strip("/")
    parts = [p for p in no_ext.split("/") if p]
    if not parts:
        return set()
    stem = parts[-1]
    effective_parts = parts[:-1] if (stem == "__init__" and len(parts) > 1) else parts
    if not effective_parts:
        return set()
    eff_stem = effective_parts[-1]
    candidate_mods = {".".join(effective_parts)}
    candidate_parents: set[str] = set()
    if len(effective_parts) > 1:
        candidate_parents.add(".".join(effective_parts[:-1]))
    if effective_parts[0] in {"src", "lib", "python"} and len(effective_parts) > 1:
        stripped_parts = effective_parts[1:]
        candidate_mods.add(".".join(stripped_parts))
        if len(stripped_parts) > 1:
            candidate_parents.add(".".join(stripped_parts[:-1]))
        else:
            candidate_parents.add("")

    imported: set[str] = set()
    for other_p, raw_b in workspace_tree.items():
        if other_p == target_relpath or not other_p.lower().endswith(".py"):
            continue
        other_is_test = is_exclusive_verifier_test_path(other_p)
        ok_o, o_txt, _, _ = detect_python_source_encoding(
            raw_b, allow_undeclared_latin1=not strict_encoding
        )
        if not ok_o:
            continue
        try:
            o_mod = ast.parse(o_txt)
        except SyntaxError:
            continue

        module_aliases: set[str] = set()
        prefix_chains: set[tuple[str, ...]] = set()
        for node in ast.walk(o_mod):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in candidate_mods:
                        if alias.asname is not None:
                            module_aliases.add(alias.asname)
                        elif "." not in alias.name:
                            module_aliases.add(alias.name)
                        else:
                            prefix_chains.add(tuple(alias.name.split(".")))
            elif isinstance(node, ast.ImportFrom):
                mod_n = node.module or ""
                matches_mod = mod_n in candidate_mods or (
                    node.level > 0
                    and (mod_n == eff_stem or mod_n.endswith(f".{eff_stem}"))
                )
                if matches_mod:
                    for alias in node.names:
                        if alias.name == "*":
                            star_cands = _compute_python_star_export_names(
                                target_relpath,
                                workspace_tree,
                                strict_encoding=strict_encoding,
                            )
                            other_loads = {
                                sub.id
                                for sub in ast.walk(o_mod)
                                if isinstance(sub, ast.Name)
                                and isinstance(sub.ctx, ast.Load)
                            }
                            if other_is_test:
                                imported.update(
                                    nm
                                    for nm in (star_cands & other_loads)
                                    if not nm.startswith("_")
                                )
                            else:
                                o_has_all, o_static_all, o_dyn_all = (
                                    _inspect_python_dunder_all(o_mod)
                                )
                                if not o_has_all or o_dyn_all:
                                    imported.update(star_cands)
                                else:
                                    imported.update(star_cands & o_static_all)
                                    imported.update(star_cands & other_loads)
                                    trans_imp = _extract_externally_imported_symbols(
                                        other_p,
                                        workspace_tree,
                                        strict_encoding=strict_encoding,
                                        _visited=_visited | {target_relpath},
                                    )
                                    imported.update(star_cands & trans_imp)
                            continue
                        if other_is_test and alias.name.startswith("_"):
                            continue
                        imported.add(alias.name)
                matches_parent = mod_n in candidate_parents or (
                    node.level > 0
                    and (
                        mod_n == ""
                        or any(
                            p
                            and (
                                mod_n == p.split(".")[-1]
                                or mod_n.endswith(f".{p.split('.')[-1]}")
                            )
                            for p in candidate_parents
                        )
                    )
                )
                if matches_parent:
                    for alias in node.names:
                        if alias.name == eff_stem:
                            module_aliases.add(alias.asname or alias.name)

        if module_aliases or prefix_chains:
            for node in ast.walk(o_mod):
                member: str | None = None
                if isinstance(node, ast.Attribute):
                    if (
                        isinstance(node.value, ast.Name)
                        and node.value.id in module_aliases
                    ):
                        member = node.attr
                    elif prefix_chains:
                        ch = _flatten_ast_attr_chain(node)
                        if ch is not None:
                            for pfx in prefix_chains:
                                if len(ch) == len(pfx) + 1 and ch[:-1] == pfx:
                                    member = ch[-1]
                                    break
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    arg0 = node.args[0]
                    if (isinstance(arg0, ast.Name) and arg0.id in module_aliases) or (
                        _flatten_ast_attr_chain(arg0) in prefix_chains
                    ):
                        member = node.args[1].value
                if (
                    member is not None
                    and member != ""
                    and not (other_is_test and member.startswith("_"))
                ):
                    imported.add(member)
    return imported


def _is_pure_python_comment_slot_text(relpath: str, reg_txt: str) -> bool:
    if not relpath.lower().endswith(".py") or not reg_txt.endswith("\n"):
        return False
    lines = reg_txt.splitlines()
    if len(lines) < 2:
        return False
    comment_count = 0
    for ln in lines:
        if not ln.strip():
            continue
        if not ln.startswith("#"):
            return False
        if _PEP263_COOKIE_RE.match(ln.encode("utf-8", errors="ignore")):
            return False
        comment_count += 1
    return comment_count >= 2


def _stmt_start_line_with_decorators(stmt: ast.stmt) -> int:
    decs = getattr(stmt, "decorator_list", ())
    return min([stmt.lineno, *(d.lineno for d in decs)])


def _verify_python_comment_slot_tokens_at_col0(
    source_text: str, reg_txt: str
) -> tuple[bool, int, int]:
    """Verify `reg_txt` exists uniquely at col 0 as real top-level lexer `#` comments (not inside strings or parens)."""
    if source_text.count(reg_txt) != 1:
        return False, 0, 0
    idx = source_text.index(reg_txt)
    if idx > 0 and source_text[idx - 1] != "\n":
        return False, 0, 0
    start_line = source_text.count("\n", 0, idx) + 1
    end_line = start_line + len(reg_txt.splitlines()) - 1
    paren_depth = 0
    saw_comment = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source_text).readline):
            ttype = tok.type
            tstr = tok.string
            s_line, s_col = tok.start
            e_line, _ = tok.end
            if ttype == tokenize.ENDMARKER:
                continue
            if e_line >= start_line and s_line <= end_line:
                if ttype == tokenize.COMMENT:
                    if s_col != 0 or paren_depth != 0:
                        return False, 0, 0
                    saw_comment += 1
                elif ttype in {tokenize.NL, tokenize.ENCODING}:
                    if paren_depth != 0:
                        return False, 0, 0
                else:
                    return False, 0, 0
            if ttype == tokenize.OP:
                if tstr in ("(", "[", "{"):
                    paren_depth += 1
                elif tstr in (")", "]", "}"):
                    paren_depth = max(0, paren_depth - 1)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return False, 0, 0
    return (saw_comment >= 2), start_line, end_line


def _verify_python_comment_slot_untampered_in_submission(
    source_text: str, reg_txt: str
) -> bool:
    """B2: Check whether protected `#` comment bytes remain uniquely intact outside strings/indented blocks (ignoring decorator placement)."""
    ok_tok, start_line, end_line = _verify_python_comment_slot_tokens_at_col0(
        source_text, reg_txt
    )
    if not ok_tok:
        return False
    try:
        mod = ast.parse(source_text)
    except SyntaxError:
        return True
    for stmt in mod.body:
        st_end = getattr(stmt, "end_lineno", None) or stmt.lineno
        if stmt.lineno <= end_line and st_end >= start_line:
            return False
    return True


def _verify_python_toplevel_comment_slot_in_source(
    source_text: str, reg_txt: str
) -> bool:
    """M1/B2: Prove via `ast.parse` (including decorators!) + `tokenize` that `reg_txt` is at true module top-level."""
    ok_tok, start_line, end_line = _verify_python_comment_slot_tokens_at_col0(
        source_text, reg_txt
    )
    if not ok_tok:
        return False
    try:
        mod = ast.parse(source_text)
    except SyntaxError:
        return False
    for stmt in mod.body:
        st_start = _stmt_start_line_with_decorators(stmt)
        st_end = getattr(stmt, "end_lineno", None) or stmt.lineno
        if st_start <= end_line and st_end >= start_line:
            return False
    return True


def _verify_python_product_ast_conserved_across_splice(
    orig_raw: bytes,
    assembled_b: bytes,
    preserved_intervals: Sequence[tuple[int, int, int, int]],
    inserted_byte_spans: Sequence[tuple[int, bytes, str]],
    body_enc: str,
) -> bool:
    """B2: Verify every non-test product statement and decorator ownership is AST-identical before vs after splicing."""
    try:
        orig_full_txt = (
            orig_raw[3:].decode(body_enc)
            if orig_raw.startswith(b"\xef\xbb\xbf")
            else orig_raw.decode(body_enc)
        )
        ast.parse(orig_full_txt)
    except (UnicodeDecodeError, SyntaxError, ValueError):
        # Submission already had a syntax/encoding error before splicing; let real pytest collection attribute it (`m1`).
        return True
    try:
        orig_prod_b = b"".join(
            orig_raw[orig_s:orig_e] for orig_s, orig_e, _, _ in preserved_intervals
        )
        orig_prod_txt = (
            orig_prod_b[3:].decode(body_enc)
            if orig_prod_b.startswith(b"\xef\xbb\xbf")
            else orig_prod_b.decode(body_enc)
        )
        orig_prod_mod = ast.parse(orig_prod_txt)
        after_txt = (
            assembled_b[3:].decode(body_enc)
            if assembled_b.startswith(b"\xef\xbb\xbf")
            else assembled_b.decode(body_enc)
        )
        after_mod = ast.parse(after_txt)
    except (UnicodeDecodeError, SyntaxError, ValueError):
        return False

    ins_ranges: list[tuple[int, int]] = []
    for ins_start, pay_b, _ in inserted_byte_spans:
        if pay_b:
            s_ln = assembled_b[:ins_start].count(b"\n") + 1
            e_ln = s_ln + max(0, pay_b.rstrip(b"\n").count(b"\n"))
            ins_ranges.append((s_ln, e_ln))

    after_prod_stmts: list[ast.stmt] = []
    for stmt in after_mod.body:
        st_start = _stmt_start_line_with_decorators(stmt)
        st_end = getattr(stmt, "end_lineno", None) or stmt.lineno
        if any(st_start >= s_ln and st_end <= e_ln for s_ln, e_ln in ins_ranges):
            continue
        if any(st_start <= e_ln and st_end >= s_ln for s_ln, e_ln in ins_ranges):
            return False
        after_prod_stmts.append(stmt)
    after_prod_mod = ast.Module(body=after_prod_stmts, type_ignores=[])
    return ast.dump(after_prod_mod, include_attributes=False) == ast.dump(
        orig_prod_mod, include_attributes=False
    )


class _MemoizedOverlayReader:
    def __init__(self, inner: Callable[[str], bytes]) -> None:
        self._inner = inner
        self._cache: dict[str, bytes] = {}

    def __call__(self, ref: str) -> bytes:
        if ref not in self._cache:
            self._cache[ref] = self._inner(ref)
        return self._cache[ref]


def _memoize_payload_reader(
    payload_reader: Callable[[str], bytes] | None,
) -> Callable[[str], bytes] | None:
    """m1: Guarantee each `payload_ref` is resolved at most ONCE across static validation and overlay assembly."""
    if payload_reader is None or isinstance(payload_reader, _MemoizedOverlayReader):
        return payload_reader
    return _MemoizedOverlayReader(payload_reader)


def _analyze_python_splice_product_shadowing(
    relpath: str,
    base_bytes: bytes,
    blank_regions: Sequence[str],
    payload_texts: Sequence[str],
    *,
    strict_encoding: bool = False,
    workspace_tree: dict[str, bytes] | None = None,
) -> tuple[Literal["ok", "decode_error", "syntax_error", "shadowed"], list[str]]:
    """Analyze mixed Python file non-test bindings vs splice payloads, failing closed when unanalyzable (`R3`, `B1`)."""
    if not relpath.lower().endswith(".py") or (not payload_texts and not blank_regions):
        return "ok", []
    ok_dec, base_text, _, _ = detect_python_source_encoding(
        base_bytes, allow_undeclared_latin1=not strict_encoding
    )
    if not ok_dec:
        return "decode_error", ["<undecodable_python_source>"]
    exported_all = _extract_python_dunder_all_names(base_text)
    externally_imported = _extract_externally_imported_symbols(
        relpath, workspace_tree, strict_encoding=strict_encoding
    )
    prod_only_text = base_text
    blank_bound_names: set[str] = set()
    for reg in blank_regions:
        if reg and not _is_pure_python_comment_slot_text(relpath, reg):
            try:
                reg_st = symtable.symtable(reg, relpath, "exec")
                for rsym in reg_st.get_symbols():
                    if rsym.is_assigned() or rsym.is_imported():
                        blank_bound_names.add(rsym.get_name())
            except (SyntaxError, ValueError):
                return "syntax_error", ["<blank_region_syntax_error>"]
        if reg and reg in prod_only_text:
            newline_pad = "\n" * max(1, reg.count("\n"))
            prod_only_text = prod_only_text.replace(reg, f"pass{newline_pad}", 1)
    try:
        prod_mod = ast.parse(prod_only_text)
        prod_st = symtable.symtable(prod_only_text, relpath, "exec")
    except (SyntaxError, ValueError):
        return "syntax_error", ["<unanalyzable_python_syntax>"]

    prod_top_loads: set[str] = set()
    for top_stmt in prod_mod.body:
        if (
            isinstance(top_stmt, ast.If)
            and isinstance(top_stmt.test, ast.Compare)
            and isinstance(top_stmt.test.left, ast.Name)
            and top_stmt.test.left.id == "__name__"
        ):
            continue
        for sub in ast.walk(top_stmt):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                prod_top_loads.add(sub.id)
    prod_bound = {
        sym.get_name()
        for sym in prod_st.get_symbols()
        if sym.is_assigned() or sym.is_imported()
    }
    prod_ref_globals, prod_decl_globals = _collect_symtable_nested_globals(prod_st)
    api_claimed_names = (
        exported_all | externally_imported | prod_top_loads | prod_ref_globals
    )
    protected_names = prod_bound | prod_decl_globals | api_claimed_names
    prod_pure_imports = _extract_python_top_pure_imports(prod_mod)

    collisions: set[str] = set(blank_bound_names & api_claimed_names)
    for pay_txt in payload_texts:
        try:
            pay_mod = ast.parse(pay_txt)
            pay_st = symtable.symtable(pay_txt, relpath, "exec")
        except (SyntaxError, ValueError):
            return "syntax_error", ["<payload_syntax_error>"]
        pay_pure_imports = _extract_python_top_pure_imports(pay_mod)
        pay_top_bound = {
            sym.get_name()
            for sym in pay_st.get_symbols()
            if sym.is_assigned() or sym.is_imported()
        }
        _, pay_decl_globals = _collect_symtable_nested_globals(pay_st)
        for decl_g in pay_decl_globals:
            if decl_g in protected_names:
                collisions.add(decl_g)
        for b_name in pay_top_bound:
            if b_name not in protected_names:
                continue
            if (
                b_name in prod_pure_imports
                and b_name in pay_pure_imports
                and prod_pure_imports[b_name] == pay_pure_imports[b_name]
            ):
                continue
            collisions.add(b_name)
    if collisions:
        return "shadowed", sorted(collisions)
    return "ok", []


def _validate_python_file_put_payload(
    relpath: str, op: dict[str, Any], raw: bytes
) -> None:
    """B2: Strictly decode committed `.py` `file_put` bytes and require exact round-trip match with `payload_inline`."""
    if not relpath.lower().endswith(".py"):
        return
    ok_dec, decoded_txt = decode_python_source_strict(raw)
    if not ok_dec:
        raise OverlayPlanCorruptError(
            f"file_put Python payload on {relpath!r} cannot be strictly decoded under its declared/UTF-8 encoding",
            code="incompatible_overlay_file_put_encoding",
        )
    if op.get("payload_inline") is not None:
        inline_s = str(op["payload_inline"])
        expected_s = inline_s.removeprefix("\ufeff")
        if decoded_txt != expected_s:
            raise OverlayPlanCorruptError(
                f"file_put inline Python payload on {relpath!r} decodes differently under its declared encoding cookie",
                code="incompatible_overlay_file_put_encoding",
            )


def _generated_cargo_fixture(
    op: dict[str, Any],
    ops: list[Any],
    tree: dict[str, bytes] | None,
) -> bool:
    """Require the frozen generator, its original inputs and the paired Rust cases on both sides."""
    path = str(op.get("path", ""))
    if (
        tree is None
        or op.get("op") != "file_put"
        or op.get("mode") != "100644"
        or not re.fullmatch(r"third_party/[\w-]+/[a-z_]\w*\.txt", path)
    ):
        return False
    stem = PurePosixPath(path).stem
    suite = f"tests/suite/{stem}.rs"
    script = tree.get("build.rs", b"")
    generator = script.partition(
        b'#[cfg(feature = "gen-tests")]\nfn generate_tests_from_spec() {'
    )[2].partition(b"\n}")[0]
    if (
        b"gen-tests = []" not in tree.get("Cargo.toml", b"")
        or b'"./' + path.encode() + b'"' not in generator
        or b'"./tests/suite/"' not in generator
        or script.count(path.encode()) != 1
        or any(
            PurePosixPath(path).name.encode() in source
            for p, source in tree.items()
            if p != "build.rs" and p.endswith(".rs")
        )
    ):
        return False
    matches = [x for x in ops if isinstance(x, dict) and x.get("path") == suite]
    if len(matches) != 1 or matches[0].get("op") != "file_put":
        return False
    for item in (op, matches[0]):
        old = tree.get(item["path"])
        pre = item.get("precondition")
        if (
            old is None
            or not old
            or not isinstance(pre, dict)
            or pre.get("expected_old_sha256") != sha256_bytes(old)
            or not isinstance(item.get("payload_inline"), str)
            or item.get("payload_ref") is not None
        ):
            return False
    fence = b"\x60" * 32
    for spec, code in (
        (tree[path], tree[suite]),
        (op["payload_inline"].encode(), matches[0]["payload_inline"].encode()),
    ):
        if (
            not code.startswith(b"// This file is auto-generated by the build script\n")
            or b"\0" in spec
        ):
            return False
        examples = spec.split(fence + b" example\n")[1:]
        if not examples or code.count(b"#[test]") != len(examples):
            return False
        for idx, example in enumerate(examples, 1):
            body, end, _ = example.partition(fence)
            raw, separator, expected = body.partition(b"\n.\n")
            heading = f"#[test]\nfn {stem}_test_{idx}() {{\n".encode()
            literals = (
                b'    let original = r##"'
                + raw
                + b'\n"##;\n    let expected = r##"'
                + expected
                + b'"##;'
            )
            if (
                not end
                or not separator
                or b'"##' in body
                or heading + literals not in code
            ):
                return False
    return True


def validate_overlay_plan_static_permissions(
    overlay_plan: dict[str, Any] | None,
    *,
    payload_reader: Callable[[str], bytes] | None = None,
    exclusive_verifier_path_fn: Callable[[str], bool] = is_exclusive_verifier_test_path,
    reference_tree: dict[str, bytes] | None = None,
    strict_python_encoding: bool = False,
) -> None:
    """Reject any `overlay_plan.v1` whose operations or anchors touch or shadow unauthorized product code (`R3`/`B4`)."""
    if overlay_plan is None:
        return
    if not isinstance(overlay_plan, dict) or not isinstance(
        overlay_plan.get("ops"), list
    ):
        raise OverlayPlanCorruptError(
            "overlay_plan must be a JSON object with an 'ops' list",
            code="malformed_overlay_ops",
        )

    payload_reader = _memoize_payload_reader(payload_reader)
    auth_regions_by_path: dict[str, list[str]] = {}
    auth_comment_slots_by_path: dict[str, list[str]] = {}
    for raw_anc in overlay_plan.get("protected_anchors") or ():
        if not isinstance(raw_anc, dict):
            raise OverlayPlanCorruptError(
                "Malformed protected_anchor entry", code="malformed_anchor"
            )
        anc_p = validate_safe_relpath(str(raw_anc.get("path") or ""), forbid_git=True)
        anc_kind = str(raw_anc.get("kind") or "")
        if anc_kind == "region_exact" and not exclusive_verifier_path_fn(anc_p):
            reg_txt = str(raw_anc.get("region_text") or "")
            if _is_authorized_inline_test_chunk(anc_p, reg_txt):
                auth_regions_by_path.setdefault(anc_p, []).append(reg_txt)
            elif _is_pure_python_comment_slot_text(anc_p, reg_txt):
                if reference_tree is not None and anc_p in reference_tree:
                    ok_slot_dec, slot_base_txt, _, _ = detect_python_source_encoding(
                        reference_tree[anc_p],
                        allow_undeclared_latin1=not strict_python_encoding,
                    )
                    if (
                        not ok_slot_dec
                        or not _verify_python_toplevel_comment_slot_in_source(
                            slot_base_txt, reg_txt
                        )
                    ):
                        raise OverlayPlanCorruptError(
                            f"Protected comment-slot region_exact anchor on {anc_p!r} is not a unique top-level comment boundary",
                            code="unauthorized_protected_anchor_on_product_code",
                        )
                auth_comment_slots_by_path.setdefault(anc_p, []).append(reg_txt)
            else:
                raise OverlayPlanCorruptError(
                    f"Protected region_exact anchor on non-exclusive path {anc_p!r} is not an inline test block",
                    code="unauthorized_protected_anchor_on_product_code",
                )

    consumed_regions_by_path: dict[str, set[int]] = {}
    consumed_slots_by_path: dict[str, set[int]] = {}
    splice_payloads_by_path: dict[str, list[str]] = {}
    splice_targets_by_path: dict[str, list[str]] = {}
    splice_anchor_texts_by_path: dict[str, list[str]] = {}
    for raw_op in overlay_plan["ops"]:
        if not isinstance(raw_op, dict):
            raise OverlayPlanCorruptError(
                "overlay_plan op must be an object", code="malformed_overlay_ops"
            )
        kind = str(raw_op.get("op") or "")
        raw_p = str(raw_op.get("path") or "")
        safe_p = validate_safe_relpath(raw_p, forbid_git=True)
        is_excl = exclusive_verifier_path_fn(safe_p)

        if (
            kind in {"file_put", "file_delete"}
            and not is_excl
            and not _generated_cargo_fixture(
                raw_op, overlay_plan["ops"], reference_tree
            )
        ):
            raise OverlayPlanCorruptError(
                f"Whole-file {kind} on non-exclusive product path {safe_p!r} is forbidden",
                code="unauthorized_overlay_whole_file_op",
            )
        if kind == "git_apply_3way" and not is_authorized_3way_overlay_path(
            safe_p, exclusive_verifier_path_fn=exclusive_verifier_path_fn
        ):
            raise OverlayPlanCorruptError(
                f"git_apply_3way on non-exclusive product source path {safe_p!r} is forbidden; mixed product files must use anchored_splice or rust_eof_mod_append",
                code="unauthorized_overlay_3way_on_product_source",
            )
        has_any_payload_src = (
            raw_op.get("payload_inline") is not None
            or raw_op.get("payload_ref") is not None
        )
        pay_b: bytes | None = None
        if kind == "file_delete":
            if has_any_payload_src:
                _resolve_overlay_payload(raw_op, payload_reader)
        elif has_any_payload_src:
            pay_b = _resolve_overlay_payload(raw_op, payload_reader)
        if kind == "file_put" and pay_b is not None:
            _validate_python_file_put_payload(safe_p, raw_op, pay_b)
        if not is_excl and kind in {"anchored_splice", "rust_eof_mod_append"}:
            if pay_b is None:
                pay_b = _resolve_overlay_payload(raw_op, payload_reader)
            if pay_b is not None:
                try:
                    pay_txt = pay_b.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise OverlayPlanCorruptError(
                        f"Non-UTF8 inline test splice payload on {safe_p!r}",
                        code="unauthorized_overlay_product_mutation_in_splice",
                    ) from exc
                if safe_p.lower().endswith(".py") and "\ufeff" in pay_txt:
                    raise OverlayPlanCorruptError(
                        f"Mid-file BOM (U+FEFF) forbidden in splice payload on {safe_p!r}",
                        code="incompatible_overlay_splice_encoding",
                    )
                if not _is_authorized_inline_test_chunk(safe_p, pay_txt):
                    raise OverlayPlanCorruptError(
                        f"{kind} payload on non-exclusive path {safe_p!r} mutates product code instead of inline tests",
                        code="unauthorized_overlay_product_mutation_in_splice",
                    )
                splice_payloads_by_path.setdefault(safe_p, []).append(pay_txt)
            if kind == "rust_eof_mod_append" and not safe_p.lower().endswith(".rs"):
                raise OverlayPlanCorruptError(
                    f"rust_eof_mod_append is forbidden on non-Rust path {safe_p!r}",
                    code="unauthorized_overlay_product_mutation_in_splice",
                )
            if kind == "anchored_splice":
                anc_obj = raw_op.get("anchor")
                if not isinstance(anc_obj, dict):
                    raise OverlayPlanCorruptError(
                        f"anchored_splice on {safe_p!r} missing anchor specification",
                        code="missing_splice_anchor",
                    )
                path_regions = auth_regions_by_path.get(safe_p) or []
                path_slots = auth_comment_slots_by_path.get(safe_p) or []
                if not path_regions and not path_slots:
                    raise OverlayPlanCorruptError(
                        f"anchored_splice on non-exclusive path {safe_p!r} lacks frozen region_exact inline-test authorization",
                        code="unauthorized_overlay_splice_region",
                    )
                used_idxs = consumed_regions_by_path.setdefault(safe_p, set())
                used_slot_idxs = consumed_slots_by_path.setdefault(safe_p, set())
                act = str(anc_obj.get("action") or "")
                b_ctx_chk = str(anc_obj.get("before_context") or "")
                a_ctx_chk = str(anc_obj.get("after_context") or "")
                splice_anchor_texts_by_path.setdefault(safe_p, []).extend(
                    [b_ctx_chk, a_ctx_chk]
                )
                matched_idx: int | None = None
                matched_slot_idx: int | None = None
                if act == "replace_between":
                    t_txt = str(anc_obj.get("target_text") or "")
                    if not _is_authorized_inline_test_chunk(safe_p, t_txt):
                        raise OverlayPlanCorruptError(
                            f"anchored_splice target_text on {safe_p!r} targets product code instead of inline tests",
                            code="unauthorized_overlay_product_mutation_in_splice",
                        )
                    splice_targets_by_path.setdefault(safe_p, []).append(t_txt)
                    splice_anchor_texts_by_path[safe_p].append(t_txt)
                    for r_idx, reg_t in enumerate(path_regions):
                        if r_idx not in used_idxs and reg_t == t_txt:
                            matched_idx = r_idx
                            break
                elif act == "insert_between":
                    b_txt = str(anc_obj.get("before_context") or "")
                    a_txt = str(anc_obj.get("after_context") or "")
                    for r_idx, reg_t in enumerate(path_regions):
                        if r_idx not in used_idxs and (
                            b_txt == reg_t or a_txt == reg_t
                        ):
                            matched_idx = r_idx
                            break
                    if (
                        matched_idx is None
                        and b_txt.endswith("\n")
                        and a_txt.endswith("\n")
                        and any(ln.startswith("#") for ln in b_txt.splitlines())
                        and any(ln.startswith("#") for ln in a_txt.splitlines())
                    ):
                        combined_slot = b_txt + a_txt
                        for s_idx, slot_t in enumerate(path_slots):
                            if s_idx not in used_slot_idxs and slot_t == combined_slot:
                                matched_slot_idx = s_idx
                                break
                if matched_idx is None and matched_slot_idx is None:
                    raise OverlayPlanCorruptError(
                        f"anchored_splice on {safe_p!r} is not bound to an unconsumed authorized region_exact inline-test anchor",
                        code="unauthorized_overlay_splice_region",
                    )
                if matched_idx is not None:
                    used_idxs.add(matched_idx)
                if matched_slot_idx is not None:
                    used_slot_idxs.add(matched_slot_idx)

    if reference_tree is not None:
        for sp_path, pay_list in sorted(splice_payloads_by_path.items()):
            if not sp_path.lower().endswith(".py") or sp_path not in reference_tree:
                continue
            ok_ref_enc, _, ref_body_enc, _ = detect_python_source_encoding(
                reference_tree[sp_path],
                allow_undeclared_latin1=not strict_python_encoding,
            )
            if not ok_ref_enc:
                raise OverlayPlanCorruptError(
                    f"anchored_splice target Python file {sp_path!r} has undecodable Python source",
                    code="unauthorized_overlay_product_rebinding",
                )
            for piece in (
                *(auth_regions_by_path.get(sp_path) or ()),
                *(auth_comment_slots_by_path.get(sp_path) or ()),
                *(splice_anchor_texts_by_path.get(sp_path) or ()),
                *pay_list,
            ):
                ok_piece, _ = _encode_text_for_target_codec(piece, ref_body_enc)
                if not ok_piece:
                    raise OverlayPlanCorruptError(
                        f"anchored_splice anchor/payload on {sp_path!r} cannot losslessly encode in declared Python encoding {ref_body_enc!r} or contains mid-file BOM",
                        code="incompatible_overlay_splice_encoding",
                    )
            blank_regs = list(
                dict.fromkeys(
                    [
                        *(auth_regions_by_path.get(sp_path) or ()),
                        *(splice_targets_by_path.get(sp_path) or ()),
                    ]
                )
            )
            st_code, shadowed = _analyze_python_splice_product_shadowing(
                sp_path,
                reference_tree[sp_path],
                blank_regs,
                pay_list,
                strict_encoding=strict_python_encoding,
                workspace_tree=reference_tree,
            )
            if st_code != "ok":
                raise OverlayPlanCorruptError(
                    f"anchored_splice payload on mixed Python file {sp_path!r} failed product-binding check ({st_code}: {shadowed})",
                    code="unauthorized_overlay_product_rebinding",
                )


def strip_comments_for_protected_region_check(text: str) -> str:
    """Strip block/line comments so commented-out duplicates cannot spoof `region_exact` uniqueness."""
    no_block = re.sub(r"/\*[\s\S]*?\*/", "", text)
    kept: list[str] = []
    for ln in no_block.splitlines(keepends=True):
        s = ln.lstrip()
        if s.startswith("//"):
            continue
        if s.startswith("#") and not s.startswith(
            ("#ifdef", "#ifndef", "#endif", "#else", "#elif", "#[", "#![")
        ):
            continue
        kept.append(ln)
    return "".join(kept)


def apply_unified_patch_to_tree(
    base_tree: dict[str, bytes],
    diff_text: str,
    *,
    base_modes: dict[str, str] | None = None,
) -> tuple[bool, dict[str, bytes], str]:
    """Apply a unified diff to an in-memory file map inside an isolated temporary directory."""
    ok, files, _modes, reason = apply_unified_patch_to_tree_with_modes(
        base_tree, diff_text, base_modes=base_modes
    )
    return ok, files, reason


def apply_unified_patch_to_tree_with_modes(
    base_tree: dict[str, bytes],
    diff_text: str,
    *,
    base_modes: dict[str, str] | None = None,
) -> tuple[bool, dict[str, bytes], dict[str, str], str]:
    """Apply a unified diff while preserving `100644 / 100755 / 120000` modes and symlinks."""
    init_modes = {k: (base_modes or {}).get(k, "100644") for k in base_tree}
    if not diff_text or not diff_text.strip():
        return True, dict(base_tree), init_modes, "empty_patch"
    clean_env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LC_ALL": "C",
        "HOME": "/dev/null",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    with tempfile.TemporaryDirectory(prefix="swe_hb_patch_") as tmp:
        tdir = Path(tmp)
        ws = tdir / "ws"
        ws.mkdir()
        for rel, content in sorted(base_tree.items()):
            safe = validate_safe_relpath(rel, forbid_git=True)
            fp = ws / safe
            fp.parent.mkdir(parents=True, exist_ok=True)
            m = init_modes.get(rel, "100644")
            if m == "120000":
                os.symlink(content.decode("utf-8", errors="surrogateescape"), fp)
            else:
                fp.write_bytes(content)
                os.chmod(fp, 0o755 if m == "100755" else 0o644)
        patch_file = tdir / "delta.patch"
        raw_patch = diff_text if diff_text.endswith("\n") else (diff_text + "\n")
        patch_file.write_bytes(raw_patch.encode("utf-8"))

        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(patch_file)],
            cwd=ws,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return (
                False,
                {},
                {},
                f"git_apply_failed:{proc.stderr.strip() or proc.stdout.strip()}",
            )

        out: dict[str, bytes] = {}
        out_modes: dict[str, str] = {}
        for folder, dirs, fnames in os.walk(ws, followlinks=False):
            parent = Path(folder)
            for d in list(dirs):
                dp = parent / d
                if dp.is_symlink():
                    rel_d = validate_safe_relpath(
                        dp.relative_to(ws).as_posix(), forbid_git=True
                    )
                    out[rel_d] = os.readlink(dp).encode(
                        "utf-8", errors="surrogateescape"
                    )
                    out_modes[rel_d] = "120000"
                    dirs.remove(d)
            for fn in sorted(fnames):
                p = parent / fn
                rel_p = validate_safe_relpath(
                    p.relative_to(ws).as_posix(), forbid_git=True
                )
                if p.is_symlink():
                    out[rel_p] = os.readlink(p).encode(
                        "utf-8", errors="surrogateescape"
                    )
                    out_modes[rel_p] = "120000"
                elif p.is_file():
                    out[rel_p] = p.read_bytes()
                    out_modes[rel_p] = (
                        "100755" if (p.lstat().st_mode & 0o111) else "100644"
                    )
        return True, out, out_modes, "ok"


def three_way_merge_trees(
    *,
    base_tree: dict[str, bytes],
    ours_tree: dict[str, bytes],
    theirs_tree: dict[str, bytes],
) -> tuple[bool, dict[str, bytes], str]:
    ok, merged_files, _merged_modes, reason = three_way_merge_trees_with_modes(
        base_tree=base_tree,
        ours_tree=ours_tree,
        theirs_tree=theirs_tree,
    )
    return ok, merged_files, reason


def three_way_merge_trees_with_modes(
    *,
    base_tree: dict[str, bytes],
    ours_tree: dict[str, bytes],
    theirs_tree: dict[str, bytes],
    base_modes: dict[str, str] | None = None,
    ours_modes: dict[str, str] | None = None,
    theirs_modes: dict[str, str] | None = None,
) -> tuple[bool, dict[str, bytes], dict[str, str], str]:
    """3-way merge file trees while preserving `100644 / 100755 / 120000` modes and symlinks (`B11`)."""
    clean_env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LC_ALL": "C",
        "HOME": "/dev/null",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    b_m_map = base_modes or {}
    o_m_map = ours_modes or {}
    t_m_map = theirs_modes or {}

    merged: dict[str, bytes] = {}
    merged_modes: dict[str, str] = {}
    all_paths = sorted(set(base_tree) | set(ours_tree) | set(theirs_tree))
    with tempfile.TemporaryDirectory(prefix="swe_hb_3way_") as tmp:
        tdir = Path(tmp)
        for path in all_paths:
            validate_safe_relpath(path, forbid_git=True)
            b_val = base_tree.get(path)
            o_val = ours_tree.get(path)
            t_val = theirs_tree.get(path)
            bm = b_m_map.get(path, "100644") if b_val is not None else None
            om = o_m_map.get(path, bm or "100644") if o_val is not None else None
            tm = t_m_map.get(path, bm or "100644") if t_val is not None else None

            if o_val == t_val and om == tm:
                if o_val is not None and om is not None:
                    merged[path] = o_val
                    merged_modes[path] = om
                continue
            if b_val == t_val and bm == tm:
                if o_val is not None and om is not None:
                    merged[path] = o_val
                    merged_modes[path] = om
                continue
            if b_val == o_val and bm == om:
                if t_val is not None and tm is not None:
                    merged[path] = t_val
                    merged_modes[path] = tm
                continue

            if b_val is None or o_val is None or t_val is None:
                return False, {}, {}, f"merge_conflict:{path}"

            # Mode 3-way resolution; symlinks cannot undergo line-based `git merge-file`
            assert bm is not None and om is not None and tm is not None
            if om == tm or bm == tm:
                resolved_mode = om
            elif bm == om:
                resolved_mode = tm
            else:
                return False, {}, {}, f"mode_merge_conflict:{path}"

            if "120000" in {bm, om, tm}:
                if o_val != t_val:
                    return False, {}, {}, f"symlink_merge_conflict:{path}"
                merged[path] = o_val
                merged_modes[path] = resolved_mode
                continue

            if b"\x00" in b_val or b"\x00" in o_val or b"\x00" in t_val:
                return False, {}, {}, f"binary_merge_conflict:{path}"
            f_o, f_b, f_t = tdir / "ours", tdir / "base", tdir / "theirs"
            f_o.write_bytes(o_val)
            f_b.write_bytes(b_val)
            f_t.write_bytes(t_val)
            proc = subprocess.run(
                ["git", "merge-file", "-p", str(f_o), str(f_b), str(f_t)],
                cwd=tdir,
                env=clean_env,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                return False, {}, {}, f"merge_conflict:{path}"
            merged[path] = proc.stdout
            merged_modes[path] = resolved_mode

    try:
        validate_tree_structure_and_symlinks(merged, merged_modes)
    except FreezeIntegrityError as exc:
        return False, {}, {}, f"merged_tree_invalid:{exc.code}"
    return True, merged, merged_modes, "ok"


def _resolve_overlay_payload(
    op: dict[str, Any],
    payload_reader: Callable[[str], bytes] | None,
) -> bytes | None:
    kind = str(op.get("op") or "")
    if kind not in _VALID_OVERLAY_OPS:
        raise OverlayPlanCorruptError(
            f"Unsupported overlay op: {kind!r}", code="unsupported_overlay_op"
        )
    has_inline = op.get("payload_inline") is not None
    has_ref = op.get("payload_ref") is not None
    if kind == "file_delete":
        if has_inline or has_ref:
            raise OverlayPlanCorruptError(
                f"file_delete op {op.get('op_id')!r} must not carry payload",
                code="unexpected_overlay_payload",
            )
        return None
    if has_inline == has_ref:
        raise OverlayPlanCorruptError(
            f"Overlay op {op.get('op_id')!r} ({kind}) must declare exactly one of payload_inline or payload_ref",
            code="invalid_overlay_payload_source",
        )
    if has_inline:
        raw = str(op["payload_inline"]).encode("utf-8")
    else:
        if payload_reader is None:
            raise OverlayPlanCorruptError(
                f"payload_ref on {op.get('op_id')!r} requires payload_reader",
                code="missing_overlay_payload",
            )
        raw = payload_reader(str(op["payload_ref"]))
    expected_p_sha = op.get("payload_sha256")
    if expected_p_sha is not None:
        if not isinstance(expected_p_sha, str) or not _HEX64_RE.fullmatch(
            expected_p_sha
        ):
            raise OverlayPlanCorruptError(
                f"Malformed payload_sha256 on {op.get('op_id')!r}",
                code="overlay_payload_corrupt",
            )
        if sha256_bytes(raw) != expected_p_sha:
            raise OverlayPlanCorruptError(
                f"Overlay payload SHA-256 mismatch on {op.get('op_id')!r}",
                code="overlay_payload_corrupt",
            )
    return raw


def assemble_verifier_overlay(
    submitted_files: dict[str, bytes],
    overlay_plan: dict[str, Any],
    *,
    submitted_modes: dict[str, str] | None = None,
    payload_reader: Callable[[str], bytes] | None = None,
    exclusive_verifier_path_fn: Callable[[str], bool] = is_exclusive_verifier_test_path,
    reference_tree: dict[str, bytes] | None = None,
) -> OverlayAssemblyResult:
    """Pre-validate and transactionally apply `overlay_plan.v1` onto a clean copy of `submitted_files` (`B4`)."""
    if overlay_plan.get("overlay_version", 1) != 1:
        raise OverlayPlanCorruptError(
            f"Unsupported overlay_version: {overlay_plan.get('overlay_version')}",
            code="bad_overlay_version",
        )
    plan_copy_id = overlay_plan.get("copy_id")
    if plan_copy_id is not None and (
        not isinstance(plan_copy_id, str) or not plan_copy_id.strip()
    ):
        raise OverlayPlanCorruptError(
            "Empty overlay_plan.copy_id", code="invalid_overlay_copy_id"
        )

    working: dict[str, bytes] = {}
    working_modes: dict[str, str] = {}
    for k, v in submitted_files.items():
        norm = validate_safe_relpath(k, forbid_git=True)
        if norm in working:
            raise FreezeIntegrityError(
                f"Duplicate path {norm!r}", code="duplicate_relpath"
            )
        m_val = (
            (submitted_modes or {}).get(k)
            or (submitted_modes or {}).get(norm)
            or "100644"
        )
        if m_val not in {"100644", "100755", "120000"}:
            raise FreezeIntegrityError(
                f"Invalid submitted mode {m_val!r}", code="invalid_file_mode"
            )
        working[norm] = v
        working_modes[norm] = m_val

    # Pre-validate incoming submitted tree structure & symlink graph before overlay assembly
    validate_tree_structure_and_symlinks(working, working_modes)
    snapshot_before = dict(working)
    snapshot_modes_before = dict(working_modes)

    # 1. Pre-check protected anchors & static mixed-file splice authorization BEFORE touching any file (`B4`, `R3`)
    seen_anchor_ids: set[str] = set()
    for anchor in overlay_plan.get("protected_anchors") or []:
        if not isinstance(anchor, dict):
            raise OverlayPlanCorruptError(
                "Malformed protected_anchor entry", code="malformed_anchor"
            )
        aid = anchor.get("anchor_id")
        if aid is not None:
            aid_s = str(aid).strip()
            if not aid_s or aid_s in seen_anchor_ids:
                raise OverlayPlanCorruptError(
                    f"Empty or duplicate protected anchor_id {aid!r}",
                    code="duplicate_anchor_id",
                )
            seen_anchor_ids.add(aid_s)
        path = validate_safe_relpath(str(anchor["path"]), forbid_git=True)
        kind = str(anchor["kind"])
        if kind not in {"forbidden_path", "whole_file", "region_exact"}:
            raise OverlayPlanCorruptError(
                f"Unknown protected anchor kind: {kind!r}", code="unknown_anchor_kind"
            )

    for anchor in overlay_plan.get("protected_anchors") or []:
        path = validate_safe_relpath(str(anchor["path"]), forbid_git=True)
        kind = str(anchor["kind"])
        if kind == "forbidden_path":
            if path in working:
                return OverlayAssemblyResult(
                    "tampered", f"forbidden_path_present:{path}", {}, {}
                )
        elif kind == "whole_file":
            if path not in working or working_modes.get(path) == "120000":
                return OverlayAssemblyResult(
                    "tampered", f"protected_file_deleted:{path}", {}, {}
                )
            actual_sha = hashlib.sha256(working[path]).hexdigest()
            if (
                anchor.get("expected_sha256")
                and actual_sha != anchor["expected_sha256"]
            ):
                return OverlayAssemblyResult(
                    "tampered", f"protected_file_modified:{path}", {}, {}
                )
        elif kind == "region_exact":
            if (
                path not in working
                or working_modes.get(path) == "120000"
                or not anchor.get("region_text")
            ):
                return OverlayAssemblyResult(
                    "tampered", f"protected_region_file_deleted:{path}", {}, {}
                )
            if path.lower().endswith(".py"):
                ok_reg_dec, txt, _, _ = detect_python_source_encoding(
                    working[path], allow_undeclared_latin1=(reference_tree is None)
                )
                if not ok_reg_dec:
                    # m1: Do NOT classify an invalid agent encoding header as `verifier_tampered` when the protected
                    # region's raw bytes remain uniquely intact! Check anchor conservation using reference/byte-1:1 codec.
                    fallback_enc = "latin-1"
                    if reference_tree is not None and path in reference_tree:
                        ok_ref_r, _, ref_enc_r, _ = detect_python_source_encoding(
                            reference_tree[path], allow_undeclared_latin1=False
                        )
                        if ok_ref_r:
                            fallback_enc = ref_enc_r
                    try:
                        txt = working[path].decode(fallback_enc)
                    except UnicodeDecodeError:
                        txt = working[path].decode("latin-1")
            else:
                txt = working[path].decode("utf-8", errors="replace")
            reg_expected_s = str(anchor["region_text"])
            if _is_pure_python_comment_slot_text(path, reg_expected_s):
                if not _verify_python_comment_slot_untampered_in_submission(
                    txt, reg_expected_s
                ):
                    return OverlayAssemblyResult(
                        "tampered", f"protected_inline_region_modified:{path}", {}, {}
                    )
            else:
                uncommented = strip_comments_for_protected_region_check(txt)
                # Match the builder's two independent checks. Preserve every
                # original byte of the region (including its own comments),
                # and require a unique uncommented occurrence in the file.
                expected = strip_comments_for_protected_region_check(reg_expected_s)
                if (
                    not expected.strip()
                    or txt.count(reg_expected_s) != 1
                    or uncommented.count(expected) != 1
                ):
                    return OverlayAssemblyResult(
                        "tampered", f"protected_inline_region_modified:{path}", {}, {}
                    )

    # 2. Pre-validate all operations: unique op_id, copy_id/unit, payload, exclusivity, and symlink ancestors (`B4`)
    if "ops" not in overlay_plan or not isinstance(overlay_plan.get("ops"), list):
        raise OverlayPlanCorruptError(
            "overlay_plan.v1 requires an 'ops' list",
            code="missing_overlay_ops_list",
        )
    raw_ops = list(overlay_plan["ops"])
    seen_op_ids: set[str] = set()
    seen_orders: set[int] = set()
    for raw_op in raw_ops:
        if not isinstance(raw_op, dict):
            raise OverlayPlanCorruptError(
                "Malformed overlay op entry", code="malformed_overlay_op"
            )
        raw_op_id = raw_op.get("op_id")
        if not isinstance(raw_op_id, str) or not raw_op_id.strip():
            raise OverlayPlanCorruptError(
                "Overlay op missing non-empty op_id", code="missing_overlay_op_id"
            )
        if raw_op_id in seen_op_ids:
            raise OverlayPlanCorruptError(
                f"Duplicate op_id {raw_op_id!r} in overlay_plan",
                code="duplicate_overlay_op_id",
            )
        seen_op_ids.add(raw_op_id)
        if (
            plan_copy_id is not None
            and raw_op.get("copy_id") is not None
            and str(raw_op["copy_id"]) != plan_copy_id
        ):
            raise OverlayPlanCorruptError(
                f"Overlay op {raw_op_id!r} copy_id {raw_op.get('copy_id')!r} != plan copy_id {plan_copy_id!r}",
                code="mismatched_overlay_copy_id",
            )
        if "unit" in raw_op and (
            not isinstance(raw_op["unit"], str) or not raw_op["unit"].strip()
        ):
            raise OverlayPlanCorruptError(
                f"Overlay op {raw_op_id!r} has empty unit", code="invalid_overlay_unit"
            )
        ord_val = raw_op.get("order")
        if not isinstance(ord_val, int) or isinstance(ord_val, bool) or ord_val < 0:
            raise OverlayPlanCorruptError(
                f"Overlay op {raw_op_id!r} has invalid order {ord_val!r}",
                code="invalid_overlay_order",
            )
        if ord_val in seen_orders:
            raise OverlayPlanCorruptError(
                f"Duplicate overlay op order {ord_val} in overlay_plan",
                code="duplicate_overlay_order",
            )
        seen_orders.add(ord_val)

    payload_reader = _memoize_payload_reader(payload_reader)
    ops = sorted(raw_ops, key=lambda o: (int(o["order"]), str(o["op_id"])))
    whole_paths: set[str] = set()
    touched_paths: set[str] = set()
    resolved_payloads: dict[str, bytes | None] = {}

    for op in ops:
        op_id = str(op["op_id"])
        path = validate_safe_relpath(str(op["path"]), forbid_git=True)
        kind = str(op["op"])
        resolved_payloads[op_id] = _resolve_overlay_payload(op, payload_reader)
        op_mode_chk = str(op.get("mode") or "100644")
        if op_mode_chk not in {"100644", "100755"}:
            raise OverlayPlanCorruptError(
                f"Unsupported overlay mode {op_mode_chk!r} on {op_id!r}",
                code="invalid_overlay_mode",
            )

        if kind in {"file_put", "file_delete"}:
            if path in touched_paths:
                raise OverlayPlanCorruptError(
                    f"Overlapping overlay operations on {path!r}",
                    code="overlapping_overlay_ops",
                )
            whole_paths.add(path)
        elif path in whole_paths:
            raise OverlayPlanCorruptError(
                f"Splice op overlaps whole-file op on {path!r}",
                code="overlapping_overlay_ops",
            )
        touched_paths.add(path)

        pre = op.get("precondition")
        if not isinstance(pre, dict):
            raise OverlayPlanCorruptError(
                f"Overlay op {op_id!r} missing precondition",
                code="missing_overlay_precondition",
            )
        must_not_exist = bool(pre.get("must_not_exist"))
        exp_old_sha = pre.get("expected_old_sha256")
        if exp_old_sha is not None:
            if not isinstance(exp_old_sha, str) or not _HEX64_RE.fullmatch(exp_old_sha):
                raise OverlayPlanCorruptError(
                    f"Overlay op {op_id!r} has malformed expected_old_sha256",
                    code="invalid_overlay_precondition_sha",
                )
            if must_not_exist:
                raise OverlayPlanCorruptError(
                    f"Overlay op {op_id!r} sets both must_not_exist and expected_old_sha256",
                    code="contradictory_overlay_precondition",
                )

        # B4: Whole-file `file_put` / `file_delete` simultaneously require BOTH frozen exclusive verifier
        # ownership (`exclusive_verifier_path_fn(path)` or explicit `op.get("exclusive_verifier_owned") is True`
        # on non-product harness files) AND a valid precondition (`must_not_exist=True` or `expected_old_sha256`)!
        if kind == "file_put":
            if not must_not_exist and exp_old_sha is None:
                raise OverlayPlanCorruptError(
                    f"Unconstrained file_put on {path!r} requires must_not_exist=True or expected_old_sha256",
                    code="unconstrained_overlay_file_put",
                )
            if not exclusive_verifier_path_fn(path) and not _generated_cargo_fixture(
                op, ops, reference_tree
            ):
                raise OverlayPlanCorruptError(
                    f"Whole-file file_put on non-exclusive product path {path!r} is forbidden",
                    code="unauthorized_overlay_whole_file_op",
                )
        if kind == "file_delete":
            if must_not_exist:
                raise OverlayPlanCorruptError(
                    f"file_delete op {op_id!r} cannot specify must_not_exist=True",
                    code="invalid_file_delete_precondition",
                )
            if exp_old_sha is None:
                raise OverlayPlanCorruptError(
                    f"Unconstrained file_delete on {path!r} requires expected_old_sha256",
                    code="unconstrained_overlay_file_delete",
                )
            if not exclusive_verifier_path_fn(path):
                raise OverlayPlanCorruptError(
                    f"Whole-file file_delete on non-exclusive product path {path!r} is forbidden",
                    code="unauthorized_overlay_whole_file_op",
                )

        # B4: Refuse writing through any ancestor that exists as a file or symlink in `working`!
        p_parts = PurePosixPath(path).parts
        working_cf_map = {k.casefold(): k for k in working}
        for idx in range(1, len(p_parts)):
            anc_prefix = PurePosixPath(*p_parts[:idx]).as_posix()
            existing_anc = working_cf_map.get(anc_prefix.casefold())
            if existing_anc is not None:
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"ancestor_is_file_or_symlink:{existing_anc}->{path}",
                    {},
                    {},
                )

        if must_not_exist and path in working:
            return OverlayAssemblyResult(
                "inconclusive_overlay_conflict",
                f"must_not_exist_conflict:{path}",
                {},
                {},
            )
        if (
            path in working
            and working_modes.get(path) == "120000"
            and kind != "file_delete"
        ):
            return OverlayAssemblyResult(
                "inconclusive_overlay_conflict",
                f"target_is_symlink:{path}",
                {},
                {},
            )
        if exp_old_sha is not None:
            if path not in working:
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"missing_target_for_op:{path}",
                    {},
                    {},
                )
            if working_modes.get(path) == "120000":
                return OverlayAssemblyResult(
                    "tampered", f"precondition_type_mismatch_symlink:{path}", {}, {}
                )
            if hashlib.sha256(working[path]).hexdigest() != exp_old_sha:
                return OverlayAssemblyResult(
                    "tampered", f"precondition_sha_mismatch:{path}", {}, {}
                )

    # Enforce mixed-file inline-test splice role, frozen `region_exact` authorization, and non-test symbol conservation (`R3`)
    validate_overlay_plan_static_permissions(
        overlay_plan,
        payload_reader=payload_reader,
        exclusive_verifier_path_fn=exclusive_verifier_path_fn,
        reference_tree=(
            reference_tree if reference_tree is not None else snapshot_before
        ),
    )

    # 3. Transactionally apply operations onto `working` copy while preserving raw non-anchor bytes & modes (`B4`, `R3a`, `m1`)
    splice_ops_by_path: dict[
        str, list[tuple[int, int, int, int, bytes, str, str, bool, bool]]
    ] = {}
    spliced_ranges_by_path: dict[str, list[tuple[int, int]]] = {}
    other_ops: list[dict[str, Any]] = []
    for op in ops:
        kind = str(op["op"])
        path = validate_safe_relpath(str(op["path"]), forbid_git=True)
        op_id = str(op["op_id"])
        payload = resolved_payloads[op_id]
        if kind == "anchored_splice":
            if payload is None or not isinstance(op.get("anchor"), dict):
                raise OverlayPlanCorruptError(
                    f"anchored_splice op {op_id!r} missing anchor/payload",
                    code="missing_splice_anchor",
                )
            if path not in snapshot_before:
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"missing_splice_file:{path}",
                    {},
                    {},
                )
            orig_raw = snapshot_before[path]
            anc = op["anchor"]
            b_ctx_str = str(anc["before_context"])
            a_ctx_str = str(anc["after_context"])
            t_ctx_str = str(anc.get("target_text") or "")
            if path.lower().endswith(".py"):
                try:
                    pay_txt_u = payload.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise OverlayPlanCorruptError(
                        f"Non-UTF8 canonical splice payload on {path!r}",
                        code="overlay_payload_corrupt",
                    ) from exc
                if any(
                    "\ufeff" in s for s in (b_ctx_str, a_ctx_str, t_ctx_str, pay_txt_u)
                ):
                    raise OverlayPlanCorruptError(
                        f"Mid-file BOM (U+FEFF) forbidden in splice anchor/payload on {path!r}",
                        code="incompatible_overlay_splice_encoding",
                    )
                ok_sub_enc, _, sub_body_enc, sub_has_bom = (
                    detect_python_source_encoding(
                        orig_raw, allow_undeclared_latin1=(reference_tree is None)
                    )
                )
                sub_enc_valid = ok_sub_enc
                if not ok_sub_enc:
                    # m1: When frozen `reference_tree` was valid and agent introduced a broken Python encoding header/bytes
                    # (which Python's tokenizer rejects at import/compile time before executing any statement), splice using
                    # `reference_tree`'s body encoding so real execution evidence (`collection_error_in_product_eval`) decides!
                    if reference_tree is not None and path in reference_tree:
                        ok_ref_fb, _, ref_fb_enc, _ = detect_python_source_encoding(
                            reference_tree[path], allow_undeclared_latin1=False
                        )
                        if not ok_ref_fb:
                            return OverlayAssemblyResult(
                                "inconclusive_overlay_conflict",
                                f"undecodable_python_submission_for_splice:{path}",
                                {},
                                {},
                            )
                        sub_body_enc = ref_fb_enc
                        sub_has_bom = orig_raw.startswith(b"\xef\xbb\xbf")
                    else:
                        return OverlayAssemblyResult(
                            "inconclusive_overlay_conflict",
                            f"undecodable_python_submission_for_splice:{path}",
                            {},
                            {},
                        )
                ok_b, before_b = _encode_text_for_target_codec(b_ctx_str, sub_body_enc)
                ok_a, after_b = _encode_text_for_target_codec(a_ctx_str, sub_body_enc)
                ok_t, target_b = _encode_text_for_target_codec(t_ctx_str, sub_body_enc)
                ok_p, encoded_pay_b = _encode_text_for_target_codec(
                    pay_txt_u, sub_body_enc
                )
                if not (ok_b and ok_a and ok_t and ok_p):
                    return OverlayAssemblyResult(
                        "inconclusive_overlay_conflict",
                        f"incompatible_submission_encoding_for_splice:{path}:{sub_body_enc}",
                        {},
                        {},
                    )
            else:
                sub_body_enc = "utf-8"
                sub_has_bom = orig_raw.startswith(b"\xef\xbb\xbf")
                sub_enc_valid = True
                before_b = b_ctx_str.encode("utf-8")
                after_b = a_ctx_str.encode("utf-8")
                target_b = t_ctx_str.encode("utf-8")
                encoded_pay_b = payload
                pay_txt_u = payload.decode("utf-8", errors="replace")

            if anc["action"] == "insert_between":
                needle_b = before_b + after_b
            else:
                needle_b = before_b + target_b + after_b
            if orig_raw.count(needle_b) != 1:
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"non_unique_anchor:{path}",
                    {},
                    {},
                )
            s_idx = orig_raw.index(needle_b)
            e_idx = s_idx + len(needle_b)
            write_s = s_idx + len(before_b)
            write_e = e_idx - len(after_b)
            splice_ops_by_path.setdefault(path, []).append(
                (
                    s_idx,
                    e_idx,
                    write_s,
                    write_e,
                    encoded_pay_b,
                    pay_txt_u,
                    sub_body_enc,
                    sub_has_bom,
                    sub_enc_valid,
                )
            )
        else:
            other_ops.append(op)

    # Apply raw-byte non-overlapping interval splices per mixed file and verify 100% product-byte & semantic conservation (`B4`, `R3`, `R3a`, `m1`)
    for sp_path, spans in sorted(splice_ops_by_path.items()):
        orig_raw = snapshot_before[sp_path]
        orig_mode = snapshot_modes_before.get(sp_path, "100644")
        sorted_spans = sorted(spans, key=lambda item: (item[0], item[1]))
        sp_body_enc = sorted_spans[0][6]
        sp_has_bom = sorted_spans[0][7]
        sp_enc_valid = sorted_spans[0][8]
        prev_match_end = 0
        prev_write_end = 0
        out_chunks: list[bytes] = []
        preserved_intervals: list[tuple[int, int, int, int]] = []
        inserted_byte_spans: list[tuple[int, bytes, str]] = []
        matched_target_texts: list[str] = []
        payload_texts: list[str] = []
        out_cursor = 0
        for (
            s_idx,
            e_idx,
            write_s,
            write_e,
            pay_b,
            pay_txt_item,
            item_enc,
            _item_bom,
            _item_enc_valid,
        ) in sorted_spans:
            if s_idx < prev_match_end or write_s < prev_write_end:
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"overlapping_splice_anchors:{sp_path}",
                    {},
                    {},
                )
            prod_gap = orig_raw[prev_write_end:write_s]
            out_chunks.append(prod_gap)
            preserved_intervals.append(
                (prev_write_end, write_s, out_cursor, out_cursor + len(prod_gap))
            )
            out_cursor += len(prod_gap)
            inserted_byte_spans.append((out_cursor, pay_b, pay_txt_item))
            if sp_path.lower().endswith(".py"):
                matched_target_texts.append(orig_raw[write_s:write_e].decode(item_enc))
            else:
                matched_target_texts.append(
                    orig_raw[write_s:write_e].decode("utf-8", errors="replace")
                )
            payload_texts.append(pay_txt_item)
            out_chunks.append(pay_b)
            out_cursor += len(pay_b)
            prev_match_end = e_idx
            prev_write_end = write_e
        tail = orig_raw[prev_write_end:]
        out_chunks.append(tail)
        preserved_intervals.append(
            (prev_write_end, len(orig_raw), out_cursor, out_cursor + len(tail))
        )
        assembled_b = b"".join(out_chunks)
        for orig_s, orig_e, new_s, new_e in preserved_intervals:
            if assembled_b[new_s:new_e] != orig_raw[orig_s:orig_e]:
                raise OverlayPlanCorruptError(
                    f"Mixed-file raw byte conservation violated on {sp_path!r}",
                    code="overlay_mixed_region_conservation_violated",
                )
        # R3a: BOM is allowed at most once at byte 0 when originally present; verify post-assembly Python decode & literal conservation!
        if b"\xef\xbb\xbf" in assembled_b[1:] or (
            assembled_b.startswith(b"\xef\xbb\xbf") and not sp_has_bom
        ):
            return OverlayAssemblyResult(
                "inconclusive_overlay_conflict",
                f"unexpected_bom_in_spliced_output:{sp_path}",
                {},
                {},
            )
        if sp_path.lower().endswith(".py"):
            if sp_enc_valid:
                ok_after, _after_txt, after_body_enc, after_has_bom = (
                    detect_python_source_encoding(
                        assembled_b, allow_undeclared_latin1=(reference_tree is None)
                    )
                )
                if (
                    not ok_after
                    or after_body_enc != sp_body_enc
                    or after_has_bom != sp_has_bom
                ):
                    return OverlayAssemblyResult(
                        "inconclusive_overlay_conflict",
                        f"post_splice_encoding_drift:{sp_path}",
                        {},
                        {},
                    )
            for ins_start, pay_b, exp_pay_txt in inserted_byte_spans:
                try:
                    if (
                        assembled_b[ins_start : ins_start + len(pay_b)].decode(
                            sp_body_enc
                        )
                        != exp_pay_txt
                    ):
                        return OverlayAssemblyResult(
                            "inconclusive_overlay_conflict",
                            f"post_splice_semantic_mismatch:{sp_path}",
                            {},
                            {},
                        )
                except UnicodeDecodeError:
                    return OverlayAssemblyResult(
                        "inconclusive_overlay_conflict",
                        f"post_splice_decode_error:{sp_path}",
                        {},
                        {},
                    )
            if sp_enc_valid and not _verify_python_product_ast_conserved_across_splice(
                orig_raw,
                assembled_b,
                preserved_intervals,
                inserted_byte_spans,
                sp_body_enc,
            ):
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"splice_altered_product_ast_or_decorators:{sp_path}",
                    {},
                    {},
                )
        if (
            reference_tree is not None
            and sp_path.lower().endswith(".py")
            and orig_raw != reference_tree.get(sp_path)
        ):
            sub_st, agent_collisions = _analyze_python_splice_product_shadowing(
                sp_path,
                orig_raw,
                matched_target_texts,
                payload_texts,
            )
            if sub_st == "shadowed":
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"splice_symbol_collision_with_submission:{sp_path}:{agent_collisions[0]}",
                    {},
                    {},
                )
        for ins_start, pay_b, _exp_pay_txt in inserted_byte_spans:
            if pay_b:
                s_ln = assembled_b[:ins_start].count(b"\n") + 1
                e_ln = s_ln + max(0, pay_b.rstrip(b"\n").count(b"\n"))
                spliced_ranges_by_path.setdefault(sp_path, []).append((s_ln, e_ln))
        working[sp_path] = assembled_b
        working_modes[sp_path] = orig_mode

    for op in other_ops:
        op_id = str(op["op_id"])
        kind = str(op["op"])
        path = validate_safe_relpath(str(op["path"]), forbid_git=True)
        payload = resolved_payloads[op_id]
        op_mode = str(op.get("mode") or working_modes.get(path, "100644"))
        if op_mode not in {"100644", "100755"}:
            raise OverlayPlanCorruptError(
                f"Unsupported overlay mode {op_mode!r}", code="invalid_overlay_mode"
            )

        if kind == "file_put":
            if payload is None:
                raise OverlayPlanCorruptError(
                    f"file_put {op_id!r} missing payload",
                    code="missing_overlay_payload",
                )
            working[path] = payload
            working_modes[path] = op_mode
        elif kind == "file_delete":
            working.pop(path, None)
            working_modes.pop(path, None)
        elif kind == "rust_eof_mod_append":
            if payload is None:
                raise OverlayPlanCorruptError(
                    f"rust_eof_mod_append {op_id!r} missing payload",
                    code="missing_overlay_payload",
                )
            if path not in working:
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"missing_rust_file:{path}",
                    {},
                    {},
                )
            existing_b = working[path]
            orig_len = len(existing_b)
            mod_m = re.search(rb"\bmod\s+(tb_eval_[A-Za-z0-9_]+)\b", payload)
            if mod_m and re.search(
                rb"\bmod\s+" + re.escape(mod_m.group(1)) + rb"\b", existing_b
            ):
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"duplicate_rust_mod:{path}",
                    {},
                    {},
                )
            sep_b = b"" if existing_b.endswith(b"\n") else b"\n"
            new_b = existing_b + sep_b + payload
            if new_b[:orig_len] != existing_b:
                raise OverlayPlanCorruptError(
                    f"Rust EOF append mutated prefix bytes on {path!r}",
                    code="overlay_mixed_region_conservation_violated",
                )
            if payload:
                app_offset = orig_len + len(sep_b)
                s_ln_rs = new_b[:app_offset].count(b"\n") + 1
                e_ln_rs = s_ln_rs + max(0, payload.rstrip(b"\n").count(b"\n"))
                spliced_ranges_by_path.setdefault(path, []).append((s_ln_rs, e_ln_rs))
            working[path] = new_b
            working_modes[path] = snapshot_modes_before.get(path, "100644")
        elif kind == "git_apply_3way":
            if not is_authorized_3way_overlay_path(
                path, exclusive_verifier_path_fn=exclusive_verifier_path_fn
            ):
                raise OverlayPlanCorruptError(
                    f"git_apply_3way is forbidden on non-exclusive product source path {path!r}; mixed files must use anchored_splice or rust_eof_mod_append",
                    code="unauthorized_overlay_3way_on_product_source",
                )
            if payload is None:
                raise OverlayPlanCorruptError(
                    f"git_apply_3way {op_id!r} missing payload",
                    code="missing_overlay_payload",
                )
            pre = op["precondition"]
            base_sha = pre.get("base_blob_sha256")
            if not base_sha or not _HEX64_RE.fullmatch(str(base_sha)):
                raise OverlayPlanCorruptError(
                    f"git_apply_3way op {op_id!r} missing 64-hex base_blob_sha256",
                    code="missing_3way_base_sha",
                )
            for raw_ln in payload.decode("utf-8", errors="replace").splitlines():
                if raw_ln.startswith("+++ ") and raw_ln != "+++ /dev/null":
                    hdr_p = raw_ln[4:].removeprefix("b/").strip()
                    if hdr_p != path:
                        raise OverlayPlanCorruptError(
                            f"git_apply_3way attempted cross-path write ({hdr_p!r} != {path!r})",
                            code="overlay_3way_cross_path_write",
                        )
            ours_b = working.get(path, b"")
            if pre.get("base_blob_inline") is not None:
                base_b = str(pre["base_blob_inline"]).encode("utf-8")
                if sha256_bytes(base_b) != base_sha:
                    raise OverlayPlanCorruptError(
                        f"git_apply_3way base_blob_inline SHA mismatch on {path}",
                        code="invalid_3way_base_blob",
                    )
            else:
                if path not in working or sha256_bytes(ours_b) != base_sha:
                    return OverlayAssemblyResult(
                        "inconclusive_overlay_conflict",
                        f"git_apply_3way_base_mismatch:{path}",
                        {},
                        {},
                    )
                base_b = ours_b

            ok_p, theirs_map, _ = apply_unified_patch_to_tree(
                {path: base_b}, payload.decode("utf-8")
            )
            if not ok_p or (set(theirs_map) - {path}):
                return OverlayAssemblyResult(
                    "inconclusive_overlay_conflict",
                    f"git_apply_3way_failed:{path}",
                    {},
                    {},
                )
            if path not in theirs_map:
                if ours_b != base_b:
                    return OverlayAssemblyResult(
                        "inconclusive_overlay_conflict",
                        f"git_apply_3way_delete_conflict:{path}",
                        {},
                        {},
                    )
                working.pop(path, None)
                working_modes.pop(path, None)
            elif ours_b == base_b:
                working[path] = theirs_map[path]
                working_modes[path] = op_mode
            else:
                if path not in working:
                    return OverlayAssemblyResult(
                        "inconclusive_overlay_conflict",
                        f"git_apply_3way_missing_ours:{path}",
                        {},
                        {},
                    )
                ok_3w, merged_3w, _ = three_way_merge_trees(
                    base_tree={path: base_b},
                    ours_tree={path: ours_b},
                    theirs_tree={path: theirs_map[path]},
                )
                if not ok_3w or path not in merged_3w:
                    return OverlayAssemblyResult(
                        "inconclusive_overlay_conflict",
                        f"git_apply_3way_conflict:{path}",
                        {},
                        {},
                    )
                working[path] = merged_3w[path]
                working_modes[path] = op_mode

    # 4. Post-assembly conservation & full path/mode/symlink graph verification (`B4`)
    for untouch_p, orig_bytes in snapshot_before.items():
        if untouch_p not in touched_paths and (
            working.get(untouch_p) != orig_bytes
            or working_modes.get(untouch_p) != snapshot_modes_before.get(untouch_p)
        ):
            raise OverlayPlanCorruptError(
                f"Overlay assembly mutated untouched path {untouch_p!r}",
                code="overlay_untouched_conservation_violated",
            )

    try:
        validate_tree_structure_and_symlinks(working, working_modes)
    except FreezeIntegrityError as exc:
        return OverlayAssemblyResult(
            "inconclusive_overlay_conflict",
            f"post_overlay_tree_invalid:{exc.code}",
            {},
            {},
        )

    return OverlayAssemblyResult(
        "applied",
        "ok",
        working,
        working_modes,
        spliced_line_ranges={
            k: tuple(v) for k, v in sorted(spliced_ranges_by_path.items())
        },
    )
