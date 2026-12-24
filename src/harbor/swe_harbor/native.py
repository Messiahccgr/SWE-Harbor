"""Run and replay complete, offline Go, Rust and TypeScript product suites in Harbor groups."""

from __future__ import annotations

import json
import re
from collections import Counter
from hashlib import sha256
from typing import Any

from harbor.swe_harbor.contracts import TestInstanceOutcome
from harbor.swe_harbor.jasmine import (
    JASMINE_COMMAND,
    JASMINE_PROBE,
    jasmine_names,
    traces_by_suite,
)
from harbor.swe_harbor.jest_cjs import JEST_CJS_COMMANDS, JEST_CJS_PROBE, reconcile_cjs

NATIVE_COMMANDS = {
    "go_test_json": ("go", "test", "-json", "-count=1", "./..."),
    "cargo_test_output": ("cargo", "test", "--frozen", "--no-fail-fast"),
    "jest_json": ("npm", "--silent", "test", "--", "--json", "--runInBand"),
}
# Preserve the TypeScript source probe for the exact two-worker full suite.
JEST_TS_WORKERS_COMMAND = (
    "npm",
    "--silent",
    "test",
    "--",
    "--json",
    "--maxWorkers=2",
    "--testLocationInResults",
)
JEST_ESM_COMMAND = (
    "npm",
    "--silent",
    "test",
    "--ignore-scripts",
    "--",
    "--json",
    "--maxWorkers=2",
    "--testLocationInResults",
)
JEST_ESM_SERIAL_COMMAND = (
    *JEST_ESM_COMMAND[:-2],
    "--runInBand",
    "--testLocationInResults",
)
# The test-jest entry has a mandatory companion Node test command. Only
# recognize this exact pair, both when executing and when replaying evidence.
JEST_PAIRED_COMMAND = (
    "npm",
    "--silent",
    "run",
    "test-jest",
    "--",
    "--testLocationInResults",
    "--json",
    "--runInBand",
)
_NODE_FILES = (
    "lib/__tests__/require.test.cjs",
    "system-tests/005/commonjs.test.cjs",
    "system-tests/006/yarn-pnp.test.mjs",
)
_PAIRED_SCRIPTS = {
    "test": "npm-run-all --sequential test-jest test-node",
    "test-jest": "node --experimental-vm-modules node_modules/jest/bin/jest.js",
    "test-node": "node --test " + " ".join(_NODE_FILES),
}


def _allowed_argv(parser: str, argv: tuple[str, ...]) -> bool:
    command = NATIVE_COMMANDS.get(parser)
    if command is None:
        return False
    return argv == command or (
        parser == "jest_json"
        and argv
        in (
            (*command, "--testLocationInResults"),
            JEST_TS_WORKERS_COMMAND,
            JASMINE_COMMAND,
            JEST_ESM_COMMAND,
            JEST_ESM_SERIAL_COMMAND,
            JEST_PAIRED_COMMAND,
            *JEST_CJS_COMMANDS,
        )
    )


def supports_native_step(step: dict[str, Any], parser: str) -> bool:
    """Only the full workspace command has a source probe."""
    return bool(
        _allowed_argv(parser, tuple(step.get("argv") or ()))
        and step.get("cwd", "/workspace") == "/workspace"
        and not bool(step.get("event_file"))
        and step.get("side", "primary") == "primary"
        and not bool(step.get("required_local_binary"))
    )


def _check_node_suite(evidence: Any, suite: dict[str, bytes]) -> None:
    """Require both CommonJS checks and the repository's explicit, opt-in Yarn skip."""
    if (
        not isinstance(evidence, dict)
        or type(evidence.get("rc")) is not int
        or evidence["rc"] != 0
    ):
        raise ValueError("Missing paired Node test result")
    manifest = json.loads(suite.get("package.json", b"{}"))
    scripts = manifest.get("scripts") if isinstance(manifest, dict) else None
    if (
        not isinstance(scripts, dict)
        or any(scripts.get(k) != v for k, v in _PAIRED_SCRIPTS.items())
        or any(
            hook + script in scripts
            for hook in ("pre", "post")
            for script in ("test-node", "test-jest")
        )
        or any(p not in suite for p in _NODE_FILES)
        or b"process.env.STYLELINT_TEST_YARN_PNP !== 'true'"
        not in suite[_NODE_FILES[-1]]
        or evidence.get("files")
        != {p: sha256(suite[p]).hexdigest() for p in _NODE_FILES}
    ):
        raise ValueError("Paired Node source mismatch")
    tap = evidence.get("stdout")
    if not isinstance(tap, str) or len(tap.encode()) > 1024 * 1024:
        raise ValueError("Missing Node TAP evidence")
    lines = tap.splitlines()
    expected = [
        "ok 1 - require(ESM) in CommonJS plugin",
        "ok 2 - CommonJS API and config",
        "ok 3 - Yarn PnP integration # SKIP",
    ]
    totals = [
        "1..3",
        "# tests 2",
        "# suites 1",
        "# pass 2",
        "# fail 0",
        "# cancelled 0",
        "# skipped 0",
        "# todo 0",
    ]
    if (
        not lines
        or lines[0] != "TAP version 13"
        or [x for x in lines if x.startswith(("ok ", "not ok ", "Bail out!"))]
        != expected
        or [
            x
            for x in lines
            if re.match(
                r"^(?:1\.\.|# (?:tests|suites|pass|fail|cancelled|skipped|todo) )", x
            )
        ]
        != totals
    ):
        raise ValueError("Incomplete paired Node TAP evidence")


# Executed by the trusted verifier in the isolated group. No report generators,
# helpers, or paths are read from a submitted checkout. Keep raw framework output
# for independent parsing on the host and on each replay.
NATIVE_PROBE = (
    r"""
import hashlib,json,os,subprocess,sys
from pathlib import Path
env=os.environ
parser=sys.argv[1]
argv=sys.argv[2:]
root=Path.cwd().resolve()
assert root==Path(env['SWE_HARBOR_WORKSPACE_DIR']).resolve()
path=Path(env['SWE_HARBOR_REPORT_PATH'])
assert not path.exists() and not path.is_symlink()
identity={k:env['SWE_HARBOR_'+k.upper()] for k in (
    'attempt_id','run_generation','plan_sha256','group_id','step_idx','repo_alias','step_nonce')}
child={k:v for k,v in env.items() if not k.startswith(('SWE_HARBOR_', '_SWE_HB_'))}
go=parser=='go_test_json'
jest=parser=='jest_json'
paired=jest and tuple(argv)==__PAIRED_COMMAND__
serial_esm=jest and tuple(argv)==__SERIAL_ESM_COMMAND__
esm=jest and ('--ignore-scripts' in argv or paired)
suffixes=('.mjs','.cjs') if esm else ('.go' if go else '.ts' if jest else '.rs',)
def checksum(p):
    assert p.is_file() and p.resolve()==p
    return hashlib.sha256(p.read_bytes()).hexdigest()
before={p:checksum(p) for suffix in suffixes for p in root.rglob('*'+suffix) if p.is_file() and not p.is_symlink()}
command=argv
if jest:
    from urllib.parse import urlsplit, unquote
    # Keep the standard Jest invocation. The verifier owns the result path.
    scripts=json.loads((root/'package.json').read_bytes())['scripts']
    if paired:
        required_scripts=__PAIRED_SCRIPTS__
        if (any(scripts.get(k)!=v for k,v in required_scripts.items())
                or any(h+s in scripts for h in ('pre','post') for s in ('test-jest','test-node'))):
            raise ValueError("Unrecognized paired test entry points")
        node_child=dict(child,npm_config_offline='true')
    elif scripts['test']!=('node --experimental-vm-modules node_modules/jest/bin/jest.js' if esm else 'jest'):
        raise ValueError("Unrecognized Jest entry point")
    output=path.with_suffix('.jest.json')
    coverage=path.with_suffix('.v8')
    assert not output.exists() and not output.is_symlink()
    coverage.mkdir()
    child.update(npm_config_offline='true')
    # Single-process ESM Jest keeps all VM contexts alive with full V8
    # coverage. Hash the actual VM input below for every compiled module.
    if not (paired or serial_esm):
        child['NODE_V8_COVERAGE']=str(coverage)
    else:
        child.pop('NODE_V8_COVERAGE',None)
    if esm:
        # VM modules can outlive each test and worker shutdown can skip the V8 exit dump.
        # Record only digests of the exact untransformed inputs accepted by Node's VM.
        hook=coverage/'esm.cjs'
        hook.write_text(r'''
const vm = require('node:vm');
const {appendFileSync} = require('node:fs');
const {createHash} = require('node:crypto');
const start = '({"Object.<anonymous>":function(module,exports,require,__dirname,__filename,jest){';
const end = '\n}});';
const seen = new Set();
function record(name, code) {
    const digest = createHash('sha256').update(code).digest('hex');
    const row = JSON.stringify([name, digest]);
    if (seen.has(row)) return;
    appendFileSync(__filename + '.' + process.pid + '.ndjson', row + '\n');
    seen.add(row);
}
for (const key of ['SourceTextModule', 'Script']) {
    if (!vm[key]) continue;
    vm[key] = new Proxy(vm[key], {
        construct(target, args, ctor) {
            const compiled = Reflect.construct(target, args, ctor);
            const code = args[0];
            if (key === 'SourceTextModule' && compiled.identifier?.endsWith('.mjs')) {
                record(compiled.identifier, code);
            } else if (key === 'Script' && args[1]?.filename?.endsWith('.cjs')
                       && code.startsWith(start) && code.endsWith(end)) {
                record(args[1].filename, code.slice(start.length, -end.length));
            }
            return compiled;
        }
    });
}
''')
        child['NODE_OPTIONS']=child.get('NODE_OPTIONS','')+' --require='+str(hook)
    elif '--maxWorkers=2' in argv:
        # Jest can terminate workers before Node writes the exit coverage dump.
        # Snapshot only worker counters. The parser still requires every suite.
        hook=coverage/'flush.cjs'
        hook.write_text(r'''
if (process.env.JEST_WORKER_ID) {
    const {takeCoverage} = require('node:v8');
    setInterval(takeCoverage, 3500).unref();
}
''')
        child['NODE_OPTIONS']=child.get('NODE_OPTIONS','')+' --require='+str(hook)
    command=[*argv,'--outputFile='+str(output)]
elif go:
    child.update(GOPROXY='off',GOSUMDB='off',GOTOOLCHAIN='local')
    # Use the same toolchain, module and build flags as the actual test.
    raw=subprocess.check_output(['go','list','-json=Dir,ImportPath,GoFiles,CgoFiles','./...'],env=child).decode()
    decoder=json.JSONDecoder()
    packages={}
    while raw.strip():
        raw=raw.lstrip()
        info,pos=decoder.raw_decode(raw)
        raw=raw[pos:]
        d=Path(info['Dir'])
        assert d.resolve()==d and d.is_relative_to(root)
        packages[info['ImportPath']]=[d/filename for key in ('GoFiles','CgoFiles') for filename in info.get(key,[])]
else:
    child['CARGO_NET_OFFLINE']='true'
    target=Path(child['CARGO_TARGET_DIR'])
    assert target.resolve().is_relative_to(Path(env['SWE_HARBOR_GROUP_ROOT']).resolve())
    prior={p: p.stat().st_mtime_ns for p in target.glob('debug/deps/*.d')}
run=subprocess.run(command,env=child,capture_output=True)
if len(run.stdout)>16*1024*1024 or len(run.stderr)>16*1024*1024:
    sys.exit(125)
out=run.stdout.decode('utf8')
err=run.stderr.decode('utf8')
if jest:
    assert output.is_file() and output.resolve()==output and output.stat().st_size<=16*1024*1024
    out=output.read_text()
    sources=set()
    for trace in coverage.glob('*.json'):
        assert trace.is_file() and trace.resolve()==trace and trace.stat().st_size<=64*1024*1024
        for script in json.loads(trace.read_bytes())['result']:
            uri=urlsplit(script['url'])
            if uri.scheme!='file' or uri.netloc or not uri.path.endswith(suffixes):
                continue
            p=Path(unquote(uri.path))
            if p in before and any(r['count']>0 for f in script['functions'] for r in f['ranges']):
                sources.add(p)
    if esm:
        for log in coverage.glob('esm.cjs.*.ndjson'):
            assert log.is_file() and log.resolve()==log and log.stat().st_size<=16*1024*1024
            for row in log.read_text().splitlines():
                url,digest=json.loads(row)
                uri=urlsplit(url)
                if uri.scheme not in ('','file') or uri.netloc or uri.fragment or uri.query:
                    continue
                p=Path(unquote(uri.path))
                if p in before and p.is_absolute():
                    assert before[p]==digest
                    sources.add(p)
elif go:
    events=[json.loads(row) for row in out.splitlines() if row.strip()]
    ran={e['Package'] for e in events if e.get('Test') and e['Action']=='run'}
    sources={file for pkg in ran for file in packages[pkg]}
else:
    # rustc dep-info files bind the compiler's inputs to this group. A clean
    # target directory is used, with no prior build of the workspace itself.
    sources=set()
    for d in target.glob('debug/deps/*.d'):
        if d.is_symlink() or d.resolve()!=d or d.stat().st_mtime_ns==prior.get(d):
            continue
        raw=d.read_text()
        for line in raw.splitlines():
            if line.endswith('.rs:'):
                p=Path(line[:-1])
                p=p if p.is_absolute() else root/p
                if p in before:
                    sources.add(p)
assert sources and all(p in before and before[p]==checksum(p) for p in sources)
doc=dict(identity=identity,argv=argv,parser=parser,rc=run.returncode,stdout=out,stderr=err,
         files={p.relative_to(root).as_posix():before[p] for p in sorted(sources)})
if jest:
    doc['workspace']=str(root)
if paired:
    expected=__NODE_FILES__
    if any(before.get(root/p)!=checksum(root/p) for p in expected):
        raise ValueError("Node suite changed before execution")
    node=subprocess.run(['npm','--silent','run','test-node'],env=node_child,capture_output=True)
    if (node.returncode!=0 or len(node.stdout)>1024*1024 or len(node.stderr)>1024*1024
            or any(before[root/p]!=checksum(root/p) for p in expected)):
        raise ValueError("Paired Node suite failed")
    doc['node_suite']=dict(rc=node.returncode,stdout=node.stdout.decode('utf8'),stderr=node.stderr.decode('utf8'),
                           files={p:before[root/p] for p in expected})
with path.open('x',encoding='utf8') as f:
    json.dump(doc,f,sort_keys=True,separators=(',',':'))
print('Native suite completed',parser,run.returncode,len(sources))
sys.exit(run.returncode)
""".replace("__PAIRED_COMMAND__", repr(JEST_PAIRED_COMMAND))
    .replace("__SERIAL_ESM_COMMAND__", repr(JEST_ESM_SERIAL_COMMAND))
    .replace("__NODE_FILES__", repr(_NODE_FILES))
    .replace("__PAIRED_SCRIPTS__", repr(_PAIRED_SCRIPTS))
)


def _go(output: str) -> dict[str, TestInstanceOutcome]:
    events: dict[str, TestInstanceOutcome] = {}
    started: set[str] = set()
    packages = {}
    for line in output.splitlines():
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or not isinstance(package := row.get("Package"), str)
            or not package
        ):
            raise ValueError("Go event lacks a package")
        name = row.get("Test")
        action = row.get("Action")
        if action in {"build-fail", "build-output"}:
            raise ValueError("Go build error")
        if not name:
            if action in {"pass", "skip", "fail"}:
                if package in packages:
                    raise ValueError("Duplicate Go package result")
                packages[package] = action
            continue
        if not isinstance(name, str):
            raise TypeError("Invalid Go test name")
        key = package + "::" + name
        if action == "run":
            if key in started:
                raise ValueError("Repeated Go test")
            started.add(key)
        elif action in {"pass", "skip", "fail"}:
            if key in events or key not in started:
                raise ValueError("Unexpected Go test result")
            events[key] = action
    failed = {k.partition("::")[0] for k, s in events.items() if s == "fail"}
    if (
        events.keys() != started
        or failed != {k for k, s in packages.items() if s == "fail"}
        or any(k.partition("::")[0] not in packages for k in events)
    ):
        raise ValueError("Incomplete Go suite")
    return events


def _rust(output: str) -> dict[str, TestInstanceOutcome]:
    results: dict[str, TestInstanceOutcome] = {}
    counts: Counter[str] = Counter()
    total = None
    for line in output.splitlines():
        if start := re.fullmatch(r"running (\d+) tests?", line):
            if total is not None:
                raise ValueError("Missing Cargo summary")
            total = int(start[1])
        elif case := re.fullmatch(
            r"test (.+?) \.\.\. (ok|FAILED|ignored)(?:, .*)?", line
        ):
            if total is None or case[1] in results:
                raise ValueError("Unexpected Rust test result")
            state: TestInstanceOutcome = (
                "pass"
                if case[2] == "ok"
                else ("fail" if case[2] == "FAILED" else "skip")
            )
            results[case[1]] = state
            counts[state] += 1
        elif summary := re.match(
            r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; 0 measured; 0 filtered out;",
            line,
        ):
            if (
                sum(counts.values()) != total
                or [counts[k] for k in ("pass", "fail", "skip")]
                != [int(n) for n in summary.groups()[1:]]
                or (summary[1] == "FAILED") != bool(counts["fail"])
            ):
                raise ValueError("Inconsistent Cargo summary")
            total = None
            counts.clear()
    if total is not None:
        raise ValueError("Incomplete Cargo suite")
    return results


def _jest_names(rows: list[dict[str, Any]], *, esm: bool) -> list[str]:
    """Match the builder's ordinal IDs only for clean repetitions at one declaration."""
    if not all(
        isinstance(row, dict) and isinstance(row.get("fullName"), str) for row in rows
    ):
        raise ValueError("Missing Jest test name")
    names: list[str] = [row["fullName"] for row in rows]
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        groups.setdefault(name, []).append(i)
    for name, indexes in groups.items():
        if len(indexes) == 1:
            continue
        first = rows[indexes[0]]
        loc = first.get("location")
        ancestors = first.get("ancestorTitles")
        title = first.get("title")
        if not (
            esm
            and isinstance(loc, dict)
            and all(type(loc.get(x)) is int and loc[x] > 0 for x in ("line", "column"))
            and isinstance(ancestors, list)
            and isinstance(title, str)
            and all(isinstance(s, str) for s in ancestors)
            and name == " ".join([*ancestors, title])
            and all(
                rows[i].get("location") == loc
                and rows[i].get("ancestorTitles") == ancestors
                and rows[i].get("title") == title
                and rows[i].get("status") == "passed"
                and type(rows[i].get("invocations")) is int
                and rows[i]["invocations"] == 1
                and rows[i].get("retryReasons")
                == rows[i].get("failureDetails")
                == rows[i].get("failureMessages")
                == []
                for i in indexes
            )
        ):
            raise ValueError("Ambiguous Jest repetition")
        for ordinal, i in enumerate(indexes, 1):
            label = (
                f"{name} [Jest {loc['line']}:{loc['column']} {ordinal}/{len(indexes)}]"
            )
            if label in groups:
                raise ValueError("Conflicting Jest identity")
            names[i] = label
    return names


# Some Go readers fall back to filepath.Clean(url) after an offline HTTP
# request. Recreate only the checksum-bound copies from the build recipe in
# the verifier's disposable checkout. Never accept paths from the submission.
GO_JSON_FALLBACKS = "SWE_ARK_GO_JSON_FALLBACKS"
_STAGE_GO_JSON = r"""
import re
def stage_go_json():
    records=json.loads(child.pop('SWE_ARK_GO_JSON_FALLBACKS'))
    if not go or not isinstance(records,list) or not 1<=len(records)<=32:
        raise ValueError('Invalid Go JSON fallback manifest')
    pending={}
    for item in records:
        if not isinstance(item,dict) or set(item)!={'source','url','sha256'}:
            raise ValueError('Invalid Go JSON fallback entry')
        source,url=item['source'],item['url']
        if (not re.fullmatch(r'[\w-]+/testdata/[\w-]+\.json',source)
                or not re.fullmatch(r'https://[\w-]+(?:\.[\w-]+)+(?:/[\w-]+)*/[\w-]+\.json',url)):
            raise ValueError('Invalid Go JSON fallback path')
        p=root/source
        ns=root/source.split('/')[0]/'https:'
        out=ns/url.removeprefix('https://')
        if (p.resolve()!=p or not p.is_file() or p.stat().st_nlink!=1
                or p.stat().st_mode&0o111 or p.stat().st_size>1024*1024
                or ns.exists() or ns.is_symlink() or out in pending):
            raise ValueError('Unsafe Go JSON fallback')
        data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=item['sha256']:
            raise ValueError('Go JSON fixture has changed')
        json.loads(data)
        pending[out]=data
    for out,data in pending.items():
        out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('xb') as stream:
            stream.write(data)
        out.chmod(0o444)
stage_go_json()
"""


def _workflow_probe() -> str:
    # Go respects a logical PWD even when collecting package paths. Keep
    # discovery on the physical checkout, then verify the project-name alias
    # before using it in the test process. Keep other probes byte-identical.
    discovery = "    child.update(GOPROXY='off',GOSUMDB='off',GOTOOLCHAIN='local')"
    launch = "run=subprocess.run(command,env=child,capture_output=True)"
    if NATIVE_PROBE.count(discovery) != 1 or NATIVE_PROBE.count(launch) != 1:
        raise RuntimeError("Go probe changed")
    verify = """
if go:
    group=Path(env['SWE_HARBOR_GROUP_ROOT'])
    assert group.is_absolute() and group.resolve()==group and root==group/'workspace'
    tmp=group/'tmp'
    assert tmp.resolve()==tmp
    logical=tmp/'sdk-go'
    assert logical.is_symlink() and Path(os.readlink(logical))==root
    assert logical.resolve(strict=True)==root and logical.samefile(root)
    pem=tmp/'workflow-test.pem'
    assert pem.is_file() and pem.resolve()==pem and child['SSL_CERT_FILE']==str(pem)
    child['PWD']=str(logical)
"""
    return NATIVE_PROBE.replace(
        discovery, discovery + "\n    child['PWD']=str(root)"
    ).replace(launch, verify + launch)


def native_probe_for(
    argv: tuple[str, ...], *, env: dict[str, str] | None = None
) -> str:
    if env is not None and GO_JSON_FALLBACKS in env:
        if argv != NATIVE_COMMANDS["go_test_json"] or "SSL_CERT_FILE" in env:
            raise ValueError("Incompatible Go JSON fallback plan")
        marker = "command=argv\n"
        if NATIVE_PROBE.count(marker) != 1:
            raise RuntimeError("Go probe changed")
        return NATIVE_PROBE.replace(marker, _STAGE_GO_JSON + marker)
    if (
        argv == NATIVE_COMMANDS["go_test_json"]
        and env is not None
        and env.get("PWD") == "/tmp/sdk-go"
        and env.get("SSL_CERT_FILE") == "/tmp/workflow-test.pem"
    ):
        return _workflow_probe()
    if argv in JEST_CJS_COMMANDS:
        return JEST_CJS_PROBE
    return JASMINE_PROBE if argv == JASMINE_COMMAND else NATIVE_PROBE


def _jest(
    output: str,
    workspace: str,
    files: dict[str, str],
    *,
    esm: bool = False,
    cjs: bool = False,
    jasmine: dict[str, list[Any]] | None = None,
) -> dict[str, TestInstanceOutcome]:
    """Preserve absolute task IDs while checking real suite paths and V8 source attribution."""
    data = json.loads(output)
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("testResults"), list)
        or not isinstance(workspace, str)
        or not workspace.startswith("/")
        or not workspace.endswith("/workspace")
        or ".." in workspace.split("/")
        or data.get("wasInterrupted") is not False
        or data.get("numRuntimeErrorTestSuites") != 0
    ):
        raise ValueError("Invalid Jest run")
    suites: set[str] = set()
    results: dict[str, TestInstanceOutcome] = {}
    counts: Counter[str] = Counter()
    failed_suites = 0
    pending_suites = 0
    for report in data["testResults"]:
        if not isinstance(report, dict) or not isinstance(report.get("name"), str):
            raise TypeError("Missing Jest suite")
        path = report["name"]
        file = path.removeprefix(workspace + "/")
        if (
            file == path
            or file not in files
            or any(x in {"", ".", ".."} for x in file.split("/"))
            or not (
                (
                    file.endswith((".test.mjs", ".test.cjs"))
                    or ("/__tests__/" in file and file.endswith((".mjs", ".cjs")))
                )
                if esm
                else file.endswith(".test.js")
                or ("/__tests__/" in file and file.endswith(".js"))
                if cjs
                else file.endswith((".spec.ts", ".spec.tsx"))
                if jasmine is not None
                else file.endswith(".test.ts")
            )
            or file in suites
            or not isinstance(report.get("assertionResults"), list)
            or not report["assertionResults"]
        ):
            raise ValueError("Unbound or repeated Jest suite")
        suites.add(file)
        failed = False
        rows = report["assertionResults"]
        names = (
            jasmine_names(rows, jasmine.get(path, []))
            if jasmine is not None
            else _jest_names(rows, esm=esm or cjs)
        )
        for row, name in zip(rows, names, strict=True):
            status = row.get("status")
            if (
                not isinstance(name, str)
                or not name.strip()
                or (jasmine is None and type(row.get("invocations")) is not int)
                or (jasmine is None and row.get("invocations") != 1)
                or row.get("retryReasons")
            ):
                raise ValueError("Invalid Jest invocation")
            key = f"/workspace/{file}::{name}"
            if key in results or status not in ("passed", "failed", "pending", "todo"):
                raise ValueError("Ambiguous Jest test result")
            counts[status] += 1
            failed |= status == "failed"
            results[key] = (
                "pass"
                if status == "passed"
                else "fail"
                if status == "failed"
                else "skip"
            )
        failed_suites += int(failed)
        if (cjs or jasmine is not None) and all(
            row["status"] == "pending" for row in rows
        ):
            pending_suites += 1
        # Jest also uses "focused" for mixed suites containing explicit skips.
        # Those checks remain skipped and must reconcile with both global counts.
        mixed = (
            (esm or cjs or jasmine is not None)
            and report.get("status") == "focused"
            and {row["status"] for row in rows} == {"passed", "pending"}
            and not report.get("message")
        )
        if not mixed and report.get("status") != ("failed" if failed else "passed"):
            raise ValueError("Inconsistent Jest suite outcome")
    if jasmine is not None and set(jasmine) != {
        workspace + "/" + file for file in suites
    }:
        raise ValueError("Jasmine suite mismatch")
    if (esm or cjs or jasmine is not None) and (
        data.get("numFailedTestSuites") != failed_suites
        or data.get("numPendingTestSuites") != pending_suites
        or data.get("numPassedTestSuites")
        != len(suites) - failed_suites - pending_suites
    ):
        raise ValueError("Inconsistent Jest suite totals")
    if (
        data.get("numTotalTests") != len(results)
        or data.get("numTotalTestSuites") != len(suites)
        or any(
            data.get("num" + k.title() + "Tests") != counts[k]
            for k in ("passed", "pending", "todo", "failed")
        )
        or data.get("success") is not (counts["failed"] == 0)
    ):
        raise ValueError("Incomplete Jest suite")
    return results


def parse_report(
    raw: bytes,
    *,
    parser: str,
    suite: dict[str, bytes],
    attempt: str,
    generation: int,
    plan: str,
    group: str,
    index: int,
    alias: str,
    nonce: str | None,
    rc: int,
    expected_argv: tuple[str, ...] | None = None,
) -> tuple[dict[str, TestInstanceOutcome], dict[str, str]]:
    """Check local source bytes, attempt, execution group, exit status and events together."""
    if len(raw) > 40 * 1024 * 1024:
        raise ValueError("Native report too large")
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(
        identity := data.get("identity"), dict
    ):
        raise TypeError("Malformed native report")
    seen_nonce = identity.get("step_nonce")
    if expected_argv is None:
        expected_argv = NATIVE_COMMANDS.get(parser, ())
    if (
        alias != "primary"
        or not isinstance(seen_nonce, str)
        or not seen_nonce
        or identity
        != {
            "attempt_id": attempt,
            "run_generation": str(generation),
            "plan_sha256": plan,
            "group_id": group,
            "step_idx": str(index),
            "repo_alias": alias,
            "step_nonce": nonce if nonce is not None else seen_nonce,
        }
        or parser not in NATIVE_COMMANDS
        or data.get("parser") != parser
        or not _allowed_argv(parser, expected_argv)
        or data.get("argv") != list(expected_argv)
        or data.get("rc") != rc
        or type(data.get("rc")) is not int
        or not isinstance(data.get("stdout"), str)
        or not isinstance(data.get("stderr"), str)
    ):
        raise ValueError("Wrong native report identity")
    go = parser == "go_test_json"
    jest = parser == "jest_json"
    esm = jest and expected_argv in (
        JEST_ESM_COMMAND,
        JEST_ESM_SERIAL_COMMAND,
        JEST_PAIRED_COMMAND,
    )
    cjs = jest and expected_argv in JEST_CJS_COMMANDS
    if cjs:
        data["stdout"] = reconcile_cjs(data, suite)
    elif "history" in data or "manifest" in data:
        raise ValueError("Unexpected CommonJS invocation history")
    jasmine = None
    if jest and expected_argv == JASMINE_COMMAND:
        if re.search(
            r"force exited|did not exit|cannot log after tests|^\s*(?:\(node:\d+\)\s*)?unhandled(?:promise)?rejection(?:warning|error)?\b",
            data["stderr"],
            re.IGNORECASE | re.MULTILINE,
        ):
            raise ValueError("Incomplete Jasmine worker shutdown")
        jasmine = traces_by_suite(data.get("jasmine"))
    elif "jasmine" in data:
        raise ValueError("Unexpected Jasmine trace")
    if jest and expected_argv == JEST_PAIRED_COMMAND:
        _check_node_suite(data.get("node_suite"), suite)
    elif "node_suite" in data:
        raise ValueError("Unexpected Node suite")
    suffixes = (".cjs", ".mjs") if esm else (".go" if go else ".ts" if jest else ".rs",)
    if jasmine is not None:
        suffixes = (".ts", ".tsx")
    if cjs:
        suffixes = (".js",)
    files = data.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing compiler source evidence")
    loaded: dict[str, str] = {}
    for name, value in files.items():
        if (
            not isinstance(name, str)
            or not isinstance(value, str)
            or name not in suite
            or not name.endswith(suffixes)
            or sha256(suite[name]).hexdigest() != value
        ):
            raise ValueError("Native source mismatch")
        if jest:
            if (
                name.startswith("lib/" if esm or cjs else "src/")
                and not name.endswith(
                    (
                        ".test.ts",
                        ".spec.ts",
                        ".spec.tsx",
                        ".test.tsx",
                        ".d.ts",
                        ".test.mjs",
                        ".test.cjs",
                        ".spec.mjs",
                        ".spec.cjs",
                        ".test.js",
                        ".spec.js",
                    )
                )
                and not set(name.split("/"))
                & {"__mocks__", "__tests__", "fixtures", "tests"}
            ):
                loaded[alias + ":" + name] = value
        elif (go and not name.endswith("_test.go")) or (
            not go and not name.startswith(("tests/", "benches/", "examples/"))
        ):
            loaded[alias + ":" + name] = value
    if jest:
        results = _jest(
            data["stdout"],
            data.get("workspace", ""),
            files,
            esm=esm,
            cjs=cjs,
            jasmine=jasmine,
        )
    else:
        results = _go(data["stdout"]) if go else _rust(data["stdout"])
    expected = (1 if go or jest else 101) if "fail" in results.values() else 0
    if not loaded or not results or rc != expected:
        raise ValueError("Incomplete native evidence")
    return results, loaded
