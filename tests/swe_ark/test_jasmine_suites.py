"""Jasmine evidence must identify every invocation, including skipped specs."""

import json
from hashlib import sha256

import pytest

from harbor.swe_harbor.jasmine import JASMINE_COMMAND, JASMINE_PROBE
from harbor.swe_harbor.native import (
    JEST_TS_WORKERS_COMMAND,
    NATIVE_PROBE,
    native_probe_for,
    parse_report,
    supports_native_step,
)


def evidence():
    files = {"src/field.ts": b"field", "src/field.spec.tsx": b"spec"}
    suites = []
    traces = []
    for test, state, n in (("field", "passed", 2), ("deferred", "pending", 1)):
        filename = f"src/{test}.spec.tsx"
        files[filename] = b"spec"
        path = "/workspace/" + filename
        trace: list[list[object]] = [["begin", n]]
        rows = []
        for i in range(n):
            loc = {"line": i + 4, "column": 3}
            identity = [f"spec{i}", test, test, loc]
            trace.append(["start", *identity])
            trace.append(
                ["end", *identity, "disabled" if state == "pending" else state, 0]
            )
            rows.append(
                {
                    "fullName": test,
                    "title": test,
                    "status": state,
                    "location": loc,
                    "ancestorTitles": [],
                    "failureMessages": [],
                }
            )
        traces.append([path, trace])
        suites.append({"name": path, "status": "passed", "assertionResults": rows})
    report = {
        "testResults": suites,
        "wasInterrupted": False,
        "numRuntimeErrorTestSuites": 0,
        "numTotalTestSuites": 2,
        "numPassedTestSuites": 1,
        "numPendingTestSuites": 1,
        "numFailedTestSuites": 0,
        "numPassedTests": 2,
        "numPendingTests": 1,
        "numTodoTests": 0,
        "numFailedTests": 0,
        "numTotalTests": 3,
        "success": True,
    }
    doc = {
        "identity": {
            "attempt_id": "a",
            "run_generation": "1",
            "plan_sha256": "p",
            "group_id": "g",
            "step_idx": "0",
            "repo_alias": "primary",
            "step_nonce": "n",
        },
        "parser": "jest_json",
        "argv": list(JASMINE_COMMAND),
        "stderr": "",
        "rc": 0,
        "jasmine": traces,
        "workspace": "/workspace",
        "files": {p: sha256(data).hexdigest() for p, data in files.items()},
    }
    return files, doc, report


def replay(files, doc, report, argv=JASMINE_COMMAND):
    doc["stdout"] = json.dumps(report)
    return parse_report(
        json.dumps(doc).encode(),
        parser="jest_json",
        suite=files,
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


def test_legacy_jasmine_requires_a_distinct_full_command():
    compile(JASMINE_PROBE, "<jasmine>", "exec")
    assert native_probe_for(JASMINE_COMMAND) == JASMINE_PROBE
    assert native_probe_for(JEST_TS_WORKERS_COMMAND) == NATIVE_PROBE
    assert supports_native_step({"argv": list(JASMINE_COMMAND)}, "jest_json")
    assert not supports_native_step({"argv": [*JASMINE_COMMAND, "field"]}, "jest_json")
    checks, loaded = replay(*evidence())
    assert checks == {
        "/workspace/src/field.spec.tsx::field [Jasmine spec0 4:3]": "pass",
        "/workspace/src/field.spec.tsx::field [Jasmine spec1 5:3]": "pass",
        "/workspace/src/deferred.spec.tsx::deferred": "skip",
    }
    assert set(loaded) == {"primary:src/field.ts"}


@pytest.mark.parametrize(
    "change",
    [
        "no_trace",
        "missing_end",
        "extra_start",
        "wrong_end",
        "duplicate_id",
        "wrong_status",
        "invocations",
        "retries",
        "force_exit",
        "missing_suite",
        "duplicate_suite",
        "tamper",
        "pending_count",
        "wrong_command",
        "no_product",
        "moved_site",
        "failed_count",
    ],
)
def test_jasmine_rejects_unbound_results(change):
    files, doc, report = evidence()
    trace = doc["jasmine"][0][1]
    row = report["testResults"][0]["assertionResults"][0]
    argv = JASMINE_COMMAND
    if change == "no_trace":
        del doc["jasmine"]
    elif change == "missing_end":
        trace.pop()
    elif change == "extra_start":
        trace.append(trace[1])
    elif change == "wrong_end":
        trace[2][1] = "spec1"
    elif change == "duplicate_id":
        trace[3][1] = trace[4][1] = "spec0"
    elif change == "wrong_status":
        trace[2][5] = "disabled"
    elif change == "invocations":
        row["invocations"] = 2
    elif change == "retries":
        row["retryReasons"] = ["failed"]
    elif change == "force_exit":
        doc["stderr"] = "A worker process has been force exited."
    elif change == "missing_suite":
        doc["jasmine"].pop()
    elif change == "duplicate_suite":
        doc["jasmine"].append(doc["jasmine"][0])
    elif change == "tamper":
        files["src/field.spec.tsx"] = b"changed"
    elif change == "pending_count":
        report["numPendingTestSuites"] = 0
    elif change == "wrong_command":
        argv = JEST_TS_WORKERS_COMMAND
        doc["argv"] = list(argv)
    elif change == "no_product":
        del doc["files"]["src/field.ts"]
    elif change == "moved_site":
        row["location"] = {"line": 8, "column": 3}
    elif change == "failed_count":
        trace[2][6] = 1
    with pytest.raises(ValueError):
        replay(files, doc, report, argv)
