"""Collect and bind per-spec execution evidence for Jest's Jasmine runner."""

from __future__ import annotations

from collections import Counter
from typing import Any

JASMINE_COMMAND = (
    "npm",
    "--silent",
    "run",
    "test",
    "--",
    "--json",
    "--runInBand",
    "--testLocationInResults",
)

# npm's test script enables Jest coverage. V8 counters independently bind
# files that were actually executed, including spec files and TSX modules.
JASMINE_PROBE = r"""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from urllib.parse import unquote,urlsplit
env=os.environ
parser,*argv=sys.argv[1:]
assert parser=='jest_json' and tuple(argv)==__COMMAND__
root=Path.cwd().resolve()
assert root==Path(env['SWE_HARBOR_WORKSPACE_DIR']).resolve()
path=Path(env['SWE_HARBOR_REPORT_PATH'])
assert not path.exists() and not path.is_symlink()
identity={k:env['SWE_HARBOR_'+k.upper()] for k in (
    'attempt_id','run_generation','plan_sha256','group_id','step_idx','repo_alias','step_nonce')}
child={k:v for k,v in env.items() if not k.startswith(('SWE_HARBOR_', '_SWE_HB_'))}
child['npm_config_offline']='true'
def checksum(p):
    assert p.is_file() and p.resolve()==p
    return hashlib.sha256(p.read_bytes()).hexdigest()
before={p:checksum(p) for suffix in ('.ts','.tsx') for p in root.rglob('*'+suffix)
        if p.is_file() and not p.is_symlink()}
scripts=json.loads((root/'package.json').read_bytes())['scripts']
assert scripts['test']=='jest --coverage' and not {'pretest','posttest'}.intersection(scripts)
work=path.with_suffix('.jasmine')
work.mkdir()
events=work/'events.ndjson'
observer=work/'observer.cjs'
output=work/'report.json'
observer.write_text(r'''
const fs = require('node:fs');
const filename = expect.getState().testPath;
const records = [];
function identity(s) {
 const frame=s.__callsite;
 return [s.id,s.fullName,s.description,frame?{line:frame.getLineNumber(),column:frame.getColumnNumber()}:null];
}
jasmine.getEnv().addReporter({
 jasmineStarted(v){records.push(['begin',v.totalSpecsDefined]);},
 specStarted(s){records.push(['start', ...identity(s)]);},
 specDone(s){records.push(['end',...identity(s),s.status,s.failedExpectations.length]);},
 jasmineDone(){
   fs.appendFileSync(__dirname+'/events.ndjson', JSON.stringify([filename,records])+'\n');
 }
});
''')
command=[*argv,'--outputFile='+str(output)]
def config(args):
    return json.loads(subprocess.check_output([*args,'--showConfig'],env=child))
initial=config(command)
assert initial['version'] in ('27.4.3','27.4.5','27.5.1')
project,=initial['configs']
assert project['testRunner']=='/opt/node_modules/jest-jasmine2/build/index.js'
assert project['setupFilesAfterEnv']==[str(root/'testing/jest-setuptestframework.js')]
project['setupFilesAfterEnv'].append(str(observer))
command.append('--setupFilesAfterEnv='+str(observer))
assert initial==config(command)
coverage=work/'v8'
coverage.mkdir()
child['NODE_V8_COVERAGE']=str(coverage)
run=subprocess.run(command,env=child,capture_output=True)
def read_report(p):
    assert p.is_file() and p.resolve()==p and p.stat().st_size<=16*1024*1024
    return p.read_text()
sources=set()
for trace in coverage.glob('*.json'):
    assert trace.is_file() and trace.resolve()==trace and trace.stat().st_size<=128*1024*1024
    for script in json.loads(trace.read_bytes())['result']:
        uri=urlsplit(script['url'])
        if uri.scheme!='file' or uri.netloc or uri.fragment or uri.query:
            continue
        p=Path(unquote(uri.path))
        if p in before and any(r["count"]>0 for f in script["functions"] for r in f["ranges"]):
            sources.add(p)
assert sources and all(before[p]==checksum(p) for p in sources)
doc=dict(identity=identity,argv=argv,parser=parser,rc=run.returncode,workspace=str(root),
         stdout=read_report(output),stderr=run.stderr.decode('utf8'),
         jasmine=[json.loads(line) for line in read_report(events).splitlines()],
         files={p.relative_to(root).as_posix():before[p] for p in sorted(sources)})
with path.open('x') as f:
    json.dump(doc,f,separators=(',',':'))
sys.exit(run.returncode)
""".replace("__COMMAND__", repr(JASMINE_COMMAND))


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Unbound Jasmine execution")


def traces_by_suite(raw: Any) -> dict[str, list[Any]]:
    _require(isinstance(raw, list) and bool(raw))
    traces = {}
    for entry in raw:
        _require(isinstance(entry, list) and len(entry) == 2)
        path, trace = entry
        _require(
            isinstance(path, str) and path not in traces and isinstance(trace, list)
        )
        traces[path] = trace
    return traces


def jasmine_names(rows: list[dict[str, Any]], trace: list[Any]) -> list[str]:
    """Bind every assertion to exactly one start and one end, in reported order."""
    _require(len(trace) == 1 + 2 * len(rows))
    _require(trace[0] == ["begin", len(rows)] and type(trace[0][1]) is int)
    _require(
        all(isinstance(r, dict) and isinstance(r.get("fullName"), str) for r in rows)
    )
    counts = Counter(r["fullName"] for r in rows)
    seen: set[str] = set()
    names: list[str] = []
    for index, row in enumerate(rows):
        start, end = trace[index * 2 + 1 : index * 2 + 3]
        _require(isinstance(start, list) and len(start) == 5)
        _require(isinstance(end, list) and len(end) == 7)
        spec, full, title, site = start[1:]
        _require(isinstance(spec, str) and spec not in seen)
        seen.add(spec)
        _require(start[0] == "start" and end[:5] == ["end", *start[1:]])
        _require(
            isinstance(full, str)
            and full == row["fullName"]
            and isinstance(title, str)
            and title == row.get("title")
        )
        _require(site == row.get("location"))
        _require(("pending" if end[5] == "disabled" else end[5]) == row.get("status"))
        _require(
            type(end[6]) is int and end[6] >= 0 and (end[6] > 0) == (end[5] == "failed")
        )
        _require(row.get("retryReasons", []) == [])
        if "invocations" in row:
            _require(type(row["invocations"]) is int and row["invocations"] == 1)
        if counts[full] == 1:
            names.append(full)
            continue
        _require(end[5] == "passed" and row.get("failureMessages") == [])
        _require(row.get("failureDetails", []) == [])
        _require(
            isinstance(site, dict)
            and all(
                type(site.get(k)) is int and site[k] > 0 for k in ("line", "column")
            )
        )
        parents = row.get("ancestorTitles")
        if not isinstance(parents, list) or not all(isinstance(x, str) for x in parents):
            raise ValueError("Invalid Jasmine test ancestry")
        _require(full == " ".join([*parents, title]))
        name = f"{full} [Jasmine {spec} {site['line']}:{site['column']}]"
        _require(name not in counts)
        names.append(name)
    _require(seen == {f"spec{i}" for i in range(len(rows))})
    _require(len(names) == len(set(names)))
    return names
