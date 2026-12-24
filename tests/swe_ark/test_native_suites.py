"""Execution and replay invariants for complete native suites and nested pytest IDs."""

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from harbor.swe_harbor.contracts import TestInstanceOutcome
from harbor.swe_harbor.native import NATIVE_COMMANDS, parse_report
from harbor.swe_harbor.overlay import assemble_verifier_overlay
from harbor.swe_harbor.verifier import (
    _PYTEST_PROBE_PLUGIN_PY,
    TrustedConfigError,
    _finalize_parsed_instances,
    compute_python_test_module_digests,
    resolve_test_parser,
)

GO = "go_test_json"
RUST = "cargo_test_output"


def go_log(*actions):
    return "\n".join(
        json.dumps({"Package": "acme", "Action": action, "Test": test})
        for action, test in actions
    )


def cargo_log(count=1):
    return f"running {count} test\ntest empty ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n"


def read_suite(parser, log, rc=0, *, change=None, source=None):
    name = source or ("core.go" if parser == GO else "src/lib.rs")
    signature = sha256(b"module").hexdigest()
    doc = {
        "identity": {
            "attempt_id": "a",
            "run_generation": "1",
            "plan_sha256": "p",
            "group_id": "g",
            "step_idx": "0",
            "repo_alias": "primary",
            "step_nonce": "nonce",
        },
        "parser": parser,
        "argv": list(NATIVE_COMMANDS[parser]),
        "files": {name: signature},
        "rc": rc,
        "stdout": log,
        "stderr": "",
    }
    doc.update(change or {})
    return parse_report(
        json.dumps(doc).encode(),
        parser=parser,
        suite={name: b"module"},
        attempt="a",
        generation=1,
        plan="p",
        group="g",
        index=0,
        alias="primary",
        nonce="nonce",
        rc=rc,
    )


@pytest.mark.parametrize("parser", [GO, RUST, "jest_json"])
def test_full_suite_is_required(parser):
    step = {
        "parser_kind": parser,
        "argv": list(NATIVE_COMMANDS[parser]),
        "cwd": "/workspace",
    }
    assert resolve_test_parser(step) == parser
    for extra in [
        {"argv": step["argv"][:-1]},
        {"cwd": "/workspace/examples"},
        {"parser": "pytest"},
        {"side": "alternate"},
    ]:
        with pytest.raises(TrustedConfigError):
            resolve_test_parser(step | extra)


def test_jest_location_metadata_is_allowed_but_test_filters_are_rejected():
    base = list(NATIVE_COMMANDS["jest_json"])
    step = {"parser_kind": "jest_json", "argv": [*base, "--testLocationInResults"]}
    assert resolve_test_parser(step) == "jest_json"
    for option in [
        "--testNamePattern=foo",
        "--outputFile=result.json",
        "--onlyChanged",
    ]:
        with pytest.raises(TrustedConfigError):
            resolve_test_parser(step | {"argv": [*base, option]})


def test_go_package_and_test_outcomes_match():
    log = go_log(
        ("start", None), ("run", "TestChange"), ("fail", "TestChange"), ("fail", None)
    )
    results, files = read_suite(GO, log, 1)
    assert results == {"acme::TestChange": "fail"} and "primary:core.go" in files
    for bad in [
        log.rsplit("\n", 1)[0],
        log + "\n" + log,
        go_log(("fail", "TestChange"), ("fail", None)),
        go_log(("run", "TestChange"), ("pass", "TestChange"), ("fail", None)),
        go_log(("build-fail", None)),
    ]:
        with pytest.raises(ValueError):
            read_suite(GO, bad, 1)


def test_rust_summary_and_source_proof_are_bound_to_the_run():
    results, files = read_suite(RUST, cargo_log())
    assert results == {"empty": "pass"} and "primary:src/lib.rs" in files
    for data in [
        {"identity": {}},
        {"argv": ["cargo", "test"]},
        {"files": {}},
        {"files": {"src/lib.rs": "0" * 64}},
        {"rc": 101},
        {"stdout": cargo_log(2)},
        {"stdout": cargo_log() * 2},
        {"stdout": "running 1 test\n"},
    ]:
        with pytest.raises(ValueError):
            read_suite(RUST, cargo_log(), change=data)
    with pytest.raises(ValueError):
        read_suite(RUST, cargo_log(), source="tests/test_only.rs")


def test_native_ids_do_not_gain_extra_aliases():
    keys: dict[str, list[TestInstanceOutcome]] = {
        "unit::a": ["pass"],
        "b": ["pass"],
        "unit::b": ["fail"],
    }
    assert _finalize_parsed_instances(keys, aliases=False) == (
        {"unit::a": "pass", "b": "pass", "unit::b": "fail"},
        (),
    )


def test_rust_inline_region_preserves_original_comments():
    body = "#[cfg(test)]\nmod tests {\n  // Original note\n  fn check() {}\n}"
    anchor = {
        "anchor_id": "old",
        "path": "src/lib.rs",
        "kind": "region_exact",
        "region_text": body,
    }

    def apply(text):
        return assemble_verifier_overlay(
            {"src/lib.rs": text.encode()}, {"ops": [], "protected_anchors": [anchor]}
        ).status

    assert apply("fn answer() {}\n" + body) == "applied"
    for changed in [
        body.replace("Original", "Changed"),
        body + "\n" + body,
        "/*" + body + "*/",
    ]:
        assert apply(changed) == "tampered"


def test_nested_parameterized_methods_have_exact_digests(monkeypatch, tmp_path):
    module = "tests/test_groups.py"
    source = """class TestOuter:
    class TestLeft:
        def test_value(self, n):
            assert n == 2
    class TestRight:
        def test_value(self, n):
            assert n == 3
"""
    root = tmp_path / "workspace"
    path = root / module
    path.parent.mkdir(parents=True)
    path.write_text(source)
    names = [
        f"{module}::TestOuter::{cls}::test_value" for cls in ("TestLeft", "TestRight")
    ]
    host, _ = compute_python_test_module_digests({module: source})
    assert {k for k in host if k.startswith(module + "::")} == set(names)
    assert "test_value" not in host
    assert host[names[0]] != host[names[1]]
    monkeypatch.setenv("SWE_HARBOR_GROUP_ROOT", str(tmp_path))
    ns = {}
    exec(_PYTEST_PROBE_PLUGIN_PY, ns)  # noqa: S102 - embedded trusted collector
    items = [SimpleNamespace(nodeid=n + "[with_param]", path=path) for n in names]
    ns["pytest_collection_modifyitems"](None, None, items)
    assert ns["_COLLECTED_DIGESTS"] == {
        n + "[with_param]": {
            field: host[n][field] for field in ("ast_sha256", "has_assertion")
        }
        for n in names
    }


@pytest.mark.parametrize("variant", [0, 1])
def test_commonjs_coverage_requires_manifest_history_and_source_digests(variant):
    from copy import deepcopy

    from harbor.swe_harbor.jest_cjs import JEST_CJS_COMMANDS, JEST_CJS_PROBE
    from harbor.swe_harbor.native import native_probe_for, supports_native_step

    argv = JEST_CJS_COMMANDS[variant]
    assert native_probe_for(argv) == JEST_CJS_PROBE
    assert supports_native_step({"argv": argv}, "jest_json")
    assert not supports_native_step({"argv": (*argv, "--onlyChanged")}, "jest_json")
    compile(JEST_CJS_PROBE, "commonjs", "exec")
    scripts = (
        {"test": "jest", "test-coverage": "jest --coverage"}
        if variant
        else {"test": "jest --coverage", "jest": "jest"}
    )
    package = {
        "name": "stylelint",
        "jest": {"preset": "jest-preset-stylelint"},
        "scripts": scripts,
    }
    manifest = json.dumps(package).encode()
    test = "lib/rules/rule/__tests__/index.js"
    src = "lib/rules/rule/index.js"
    files = {test: b"test", src: b"implementation"}
    path = "/tmp/workspace/" + test
    row = {
        "fullName": "rule one",
        "title": "one",
        "ancestorTitles": ["rule"],
        "status": "passed",
        "location": {"line": 1, "column": 9},
        "failureMessages": [],
    }
    result = {
        "testResults": [
            {"name": path, "status": "passed", "assertionResults": [row, row]}
        ],
        "wasInterrupted": False,
        "numRuntimeErrorTestSuites": 0,
        "success": True,
        "numPassedTests": 2,
        "numFailedTests": 0,
        "numPendingTests": 0,
        "numTodoTests": 0,
        "numTotalTests": 2,
        "numPassedTestSuites": 1,
        "numPendingTestSuites": 0,
        "numFailedTestSuites": 0,
        "numTotalTestSuites": 1,
    }
    trace = [*row.values(), 1, [], []]
    report = {
        "identity": {
            "attempt_id": "a",
            "run_generation": "1",
            "plan_sha256": "p",
            "group_id": "g",
            "step_idx": "0",
            "repo_alias": "primary",
            "step_nonce": "n",
        },
        "argv": list(argv),
        "workspace": "/tmp/workspace",
        "rc": 0,
        "parser": "jest_json",
        "files": {k: sha256(v).hexdigest() for k, v in files.items()},
        "history": [[path, [trace, deepcopy(trace)]]],
        "manifest": sha256(manifest).hexdigest(),
        "stdout": json.dumps(result),
        "stderr": "",
    }

    def parse(doc, pkg=manifest):
        return parse_report(
            json.dumps(doc).encode(),
            parser="jest_json",
            suite={**files, "package.json": pkg},
            attempt="a",
            generation=1,
            plan="p",
            group="g",
            index=0,
            alias="primary",
            nonce="n",
            rc=0,
            expected_argv=argv,
        )

    rows, loaded = parse(report)
    assert len(rows) == 2 and set(loaded) == {"primary:" + src}
    for corrupt in (
        lambda d: d["history"][0][1].pop(),
        lambda d: d["history"][0][1][1].__setitem__(6, 2),
        lambda d: d["history"][0][1][0].__setitem__(3, "failed"),
        lambda d: d["history"][0][1][0][7].append("retry"),
        lambda d: d["files"].pop(test),
        lambda d: d["files"].pop(src),
        lambda d: d.update(manifest="e" * 64),
    ):
        bad = deepcopy(report)
        corrupt(bad)
        with pytest.raises(ValueError):
            parse(bad)
    scripts["post" + argv[3]] = "echo extra"
    invalid = json.dumps(package).encode()
    with pytest.raises(ValueError):
        parse(dict(report, manifest=sha256(invalid).hexdigest()), invalid)


def test_jest_requires_exact_v8_sources_and_canonical_paths():
    from harbor.swe_harbor.native import _jest

    root = "/tmp/group/workspace"
    file = "src/name.test.ts"
    case = {
        "status": "passed",
        "fullName": "name handles input",
        "invocations": 1,
        "retryReasons": [],
    }
    suite = {"name": root + "/" + file, "assertionResults": [case], "status": "passed"}
    report = {
        "wasInterrupted": False,
        "numRuntimeErrorTestSuites": 0,
        "numTotalTestSuites": 1,
        "numPassedTests": 1,
        "numFailedTests": 0,
        "numPendingTests": 0,
        "numTodoTests": 0,
        "numTotalTests": 1,
        "testResults": [suite],
        "success": True,
    }
    files = {file: "a" * 64}
    assert _jest(json.dumps(report), root, files) == {
        "/workspace/src/name.test.ts::name handles input": "pass"
    }
    for changes in [
        {"numTotalTests": 2},
        {"success": False},
        {"wasInterrupted": True},
        {"testResults": [suite, suite]},
        {"testResults": [suite | {"name": "/workspace/" + file}]},
    ]:
        with pytest.raises(ValueError):
            _jest(json.dumps(report | changes), root, files)
    with pytest.raises(ValueError):
        _jest(json.dumps(report), root, {})
    # A worker may exit after its first V8 snapshot but before its final one.
    second = suite | {"name": root + "/src/other.test.ts"}
    pair = report | {
        "numTotalTestSuites": 2,
        "numTotalTests": 2,
        "numPassedTests": 2,
        "testResults": [suite, second],
    }
    with pytest.raises(ValueError, match="Unbound"):
        _jest(json.dumps(pair), root, files)
    complete = files | {"src/other.test.ts": "b" * 64}
    assert len(_jest(json.dumps(pair), root, complete)) == 2
    case["invocations"] = 2
    with pytest.raises(ValueError):
        _jest(json.dumps(report), root, files)


def test_runtime_module_path_parameters_keep_exact_identity(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    module = "tests/test_loader.py"
    path = root / module
    path.parent.mkdir(parents=True)
    path.write_text("def test_load(name):\n    assert name\n")
    monkeypatch.setenv("SWE_HARBOR_GROUP_ROOT", str(tmp_path))
    ns = {}
    exec(_PYTEST_PROBE_PLUGIN_PY, ns)  # noqa: S102
    full = f"{module}::test_load[{path}:Loader]"
    canonical = f"{module}::test_load[/workspace/{module}:Loader]"
    other = f"{module}::test_load[{root}/other.py]"
    items = [SimpleNamespace(nodeid=x, path=path) for x in (full, other)]
    ns["pytest_collection_modifyitems"](None, None, items)
    assert set(ns["_COLLECTED_DIGESTS"]) == {canonical, other}
    ns["pytest_runtest_logreport"](
        SimpleNamespace(nodeid=full, when="call", passed=True)
    )
    assert ns["_EVENTS"] == [{"id": canonical, "when": "call", "status": "pass"}]
    with pytest.raises(ValueError, match="Ambiguous"):
        ns["_test_id_map"]([*items, SimpleNamespace(nodeid=canonical, path=path)], root)


def test_typescript_worker_command_keeps_original_suite_and_source_probe():
    from harbor.swe_harbor.native import JEST_ESM_COMMAND, JEST_TS_WORKERS_COMMAND

    command = [
        "npm",
        "--silent",
        "test",
        "--",
        "--json",
        "--maxWorkers=2",
        "--testLocationInResults",
    ]
    assert tuple(command) == JEST_TS_WORKERS_COMMAND
    assert JEST_TS_WORKERS_COMMAND != JEST_ESM_COMMAND
    step = {"parser_kind": "jest_json", "argv": command}
    assert resolve_test_parser(step) == "jest_json"
    for invalid in (
        command + ["--onlyChanged"],
        command + ["--testNamePattern=one"],
        command + ["--outputFile=custom.json"],
        command[:-1],
        [*command[:-2], "--maxWorkers=20", command[-1]],
        [*command[:3], "--ignore-scripts", *command[3:-1]],
    ):
        with pytest.raises(TrustedConfigError):
            resolve_test_parser(dict(step, argv=invalid))


@pytest.mark.parametrize("serial", [False, True])
def test_esm_command_only_allows_full_offline_suite(serial):
    from harbor.swe_harbor.native import (
        JEST_ESM_COMMAND,
        JEST_ESM_SERIAL_COMMAND,
        NATIVE_PROBE,
    )

    compile(NATIVE_PROBE, "<native probe>", "exec")
    command = JEST_ESM_SERIAL_COMMAND if serial else JEST_ESM_COMMAND
    assert command[-2] == ("--runInBand" if serial else "--maxWorkers=2")
    step = {"parser_kind": "jest_json", "argv": list(command)}
    assert resolve_test_parser(step) == "jest_json"
    for flags in (
        ["--onlyChanged"],
        ["--testNamePattern=a"],
        ["--outputFile=foo"],
        ["--forceExit"],
    ):
        with pytest.raises(TrustedConfigError):
            resolve_test_parser(dict(step, argv=step["argv"] + flags))


def test_esm_repetitions_only_identify_successes_at_one_site():
    from harbor.swe_harbor.native import _jest_names

    case = {
        "fullName": "suite behavior",
        "ancestorTitles": ["suite"],
        "title": "behavior",
        "invocations": 1,
        "status": "passed",
        "retryReasons": [],
        "failureDetails": [],
        "failureMessages": [],
        "location": {"line": 2, "column": 8},
    }
    labels = _jest_names([case, case], esm=True)
    assert labels == ["suite behavior [Jest 2:8 1/2]", "suite behavior [Jest 2:8 2/2]"]
    for edit in [
        {"location": None},
        {"location": {"line": 2, "column": 5}},
        {"status": "failed"},
        {"invocations": 2},
        {"retryReasons": ["fail"]},
        {"title": "other"},
    ]:
        with pytest.raises(ValueError):
            _jest_names([case, case | edit], esm=True)
    with pytest.raises(ValueError):
        _jest_names([case, case, case | {"fullName": labels[0]}], esm=True)
    with pytest.raises(ValueError):
        _jest_names([case, case], esm=False)


def test_testcase_inheritance_is_bound_to_declared_method(monkeypatch, tmp_path):
    rel = "tests/test_geometry.py"
    src = """import unittest
class GeometryCase(unittest.TestCase):
    def test_example(self):
        self.assertEqual(1, 1)
class Inherited(GeometryCase):
    pass
class Overridden(GeometryCase):
    def test_example(self):
        self.assertEqual(1, 2)
class Other:
    def test_example(self):
        pass
"""
    path = tmp_path / "workspace" / rel
    path.parent.mkdir(parents=True)
    path.write_text(src)
    host, err = compute_python_test_module_digests({rel: src})
    assert not err
    names = [
        f"{rel}::{name}::test_example"
        for name in ("GeometryCase", "Inherited", "Overridden")
    ]
    assert {k for k in host if k.startswith(rel + "::")} == set(names)
    assert host[names[0]]["ast_sha256"] == host[names[1]]["ast_sha256"]
    assert host[names[2]]["ast_sha256"] != host[names[1]]["ast_sha256"]
    monkeypatch.setenv("SWE_HARBOR_GROUP_ROOT", str(tmp_path))
    ns = {}
    exec(_PYTEST_PROBE_PLUGIN_PY, ns)  # noqa: S102
    items = [SimpleNamespace(nodeid=n, path=path) for n in names]
    ns["pytest_collection_modifyitems"](None, None, items)
    assert {n: r["ast_sha256"] for n, r in ns["_COLLECTED_DIGESTS"].items()} == {
        n: host[n]["ast_sha256"] for n in names
    }


def test_esm_mixed_skips_cannot_change_counts_or_mask_failures():
    from harbor.swe_harbor.native import _jest

    root = "/tmp/group/workspace"
    f = "lib/__tests__/rules.mjs"
    case = {"status": "passed", "fullName": "one", "invocations": 1, "retryReasons": []}
    suite = {
        "name": root + "/" + f,
        "status": "focused",
        "assertionResults": [case, case | {"fullName": "two", "status": "pending"}],
    }
    report = {
        "wasInterrupted": False,
        "numRuntimeErrorTestSuites": 0,
        "numPassedTestSuites": 1,
        "numFailedTestSuites": 0,
        "numPendingTestSuites": 0,
        "numTotalTestSuites": 1,
        "numTotalTests": 2,
        "numPassedTests": 1,
        "numFailedTests": 0,
        "numPendingTests": 1,
        "numTodoTests": 0,
        "testResults": [suite],
        "success": True,
    }
    assert list(_jest(json.dumps(report), root, {f: "b" * 64}, esm=True).values()) == [
        "pass",
        "skip",
    ]
    for change in (
        {"numPendingTests": 0},
        {"numPassedTestSuites": 0},
        {"testResults": [suite | {"message": "error"}]},
    ):
        with pytest.raises(ValueError):
            _jest(json.dumps(report | change), root, {f: "b" * 64}, esm=True)
    case["status"] = "failed"
    with pytest.raises(ValueError):
        _jest(
            json.dumps(
                report | {"numFailedTests": 1, "numPassedTests": 0, "success": False}
            ),
            root,
            {f: "b" * 64},
            esm=True,
        )


def test_cargo_fixture_requires_frozen_generator_and_matching_rust_cases():
    from harbor.swe_harbor.overlay import (
        OverlayPlanCorruptError,
        validate_overlay_plan_static_permissions,
    )

    path = "third_party/Vendor/table.txt"
    rust = "tests/suite/table.rs"
    fence = "\x60" * 32
    text = f"{fence} example\nabc\n.\nabc\n{fence}\n"
    code = '// This file is auto-generated by the build script\n#[test]\nfn table_test_1() {\n    let original = r##"abc\n"##;\n    let expected = r##"abc\n"##;\n}\n'
    tree = {
        path: text.encode(),
        rust: code.encode(),
        "Cargo.toml": b"gen-tests = []\n",
        "build.rs": b'#[cfg(feature = "gen-tests")]\nfn generate_tests_from_spec() {\n "./third_party/Vendor/table.txt"; "./tests/suite/";\n}\n',
    }

    def op(p, s):
        return {
            "op": "file_put",
            "path": p,
            "mode": "100644",
            "payload_inline": s,
            "payload_sha256": sha256(s.encode()).hexdigest(),
            "precondition": {"expected_old_sha256": sha256(tree[p]).hexdigest()},
        }

    plan = {"ops": [op(path, text), op(rust, code)]}
    validate_overlay_plan_static_permissions(plan, reference_tree=tree)
    for candidate, base in [
        (plan, None),
        (plan, tree | {"build.rs": b""}),
        (plan, tree | {"src/lib.rs": b'include_str!("table.txt")'}),
        ({"ops": [op(path, text)]}, tree),
        ({"ops": [op(path, text.replace("abc", "xyz")), op(rust, code)]}, tree),
        ({"ops": [op(path, text) | {"op": "file_delete"}, op(rust, code)]}, tree),
    ]:
        with pytest.raises(OverlayPlanCorruptError):
            validate_overlay_plan_static_permissions(candidate, reference_tree=base)


def test_paired_esm_requires_both_node_tests_and_unmodified_sources():
    from harbor.swe_harbor.native import (
        _NODE_FILES,
        _PAIRED_SCRIPTS,
        JEST_PAIRED_COMMAND,
        NATIVE_PROBE,
        _check_node_suite,
    )

    compile(NATIVE_PROBE, "<paired probe>", "exec")
    step = {"parser_kind": "jest_json", "argv": list(JEST_PAIRED_COMMAND)}
    assert resolve_test_parser(step) == "jest_json"
    with pytest.raises(TrustedConfigError):
        resolve_test_parser({**step, "argv": [*JEST_PAIRED_COMMAND, "--onlyChanged"]})
    suite = dict.fromkeys(_NODE_FILES, b"test")
    suite[_NODE_FILES[-1]] = (
        b"const skip = process.env.STYLELINT_TEST_YARN_PNP !== 'true';"
    )
    suite["package.json"] = json.dumps({"scripts": _PAIRED_SCRIPTS}).encode()
    tap = (
        "TAP version 13\nok 1 - require(ESM) in CommonJS plugin\n"
        "ok 2 - CommonJS API and config\nok 3 - Yarn PnP integration # SKIP\n"
        "1..3\n# tests 2\n# suites 1\n# pass 2\n# fail 0\n# cancelled 0\n# skipped 0\n# todo 0\n"
    )
    evidence = {
        "rc": 0,
        "stdout": tap,
        "files": {p: sha256(suite[p]).hexdigest() for p in _NODE_FILES},
    }
    _check_node_suite(evidence, suite)
    for change in (
        {"rc": 1},
        {"rc": False},
        {"files": {}},
        {"stdout": ""},
        {"stdout": tap.replace("ok 2 -", "not ok 2 -")},
        {"stdout": tap.replace("# pass 2", "# pass 1")},
        {"stdout": tap.replace("# SKIP", "")},
        {"stdout": tap + "1..3\n"},
        {"stdout": tap + "not ok 4 - unknown\n"},
    ):
        with pytest.raises(ValueError):
            _check_node_suite({**evidence, **change}, suite)
    for changed in [
        {_NODE_FILES[0]: b"changed"},
        {"package.json": b"{}"},
        {
            "package.json": json.dumps(
                {"scripts": {**_PAIRED_SCRIPTS, "pretest-node": "exit 0"}}
            ).encode()
        },
    ]:
        with pytest.raises(ValueError):
            _check_node_suite(evidence, {**suite, **changed})
