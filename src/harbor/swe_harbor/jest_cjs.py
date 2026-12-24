"""Run the CommonJS coverage suites and reconcile native Jest invocation records."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

_FLAGS = ("--json", "--maxWorkers=2", "--testLocationInResults")
JEST_CJS_COMMANDS = (
    ("npm", "--silent", "run", "jest", "--", "--coverage", *_FLAGS),
    ("npm", "--silent", "run", "test-coverage", "--", *_FLAGS),
)
_FIELDS = (
    "fullName",
    "title",
    "ancestorTitles",
    "status",
    "location",
    "failureMessages",
    "invocations",
    "retryReasons",
    "failureDetails",
)


def _entry(package: dict[str, Any], argv: tuple[str, ...]) -> bool:
    scripts = package.get("scripts", {})
    if argv not in JEST_CJS_COMMANDS:
        return False
    alias = argv[3]
    return bool(
        package.get("name") == "stylelint"
        and package.get("jest", {}).get("preset") == "jest-preset-stylelint"
        and "testResultsProcessor" not in package["jest"]
        and scripts.get("test") == ("jest --coverage" if alias == "jest" else "jest")
        and scripts.get(alias) == ("jest" if alias == "jest" else "jest --coverage")
        and not any(prefix + alias in scripts for prefix in ("pre", "post"))
    )


def reconcile_cjs(data: dict[str, Any], suite: dict[str, bytes]) -> str:
    """Reject retries, mismatched records, and ambiguous or incomplete CLI results."""
    manifest = suite["package.json"]
    if data.get("manifest") != sha256(manifest).hexdigest() or not _entry(
        json.loads(manifest), tuple(data["argv"])
    ):
        raise ValueError("Unknown CommonJS test command")
    result = json.loads(data["stdout"])
    records = data.get("history")
    if not isinstance(records, list) or not isinstance(result.get("testResults"), list):
        raise TypeError("Missing Jest history")
    history = dict(records)
    if len(history) != len(records) or len(history) != len(result["testResults"]):
        raise ValueError("Inconsistent Jest suite count")
    for report in result["testResults"]:
        observed = history.pop(report["name"], None)
        rows = report["assertionResults"]
        if not isinstance(observed, list) or not isinstance(rows, list):
            raise TypeError("Missing Jest suite")
        for row, values in zip(rows, observed, strict=True):
            if not isinstance(values, list):
                raise TypeError("Invalid Jest history record")
            trace = dict(zip(_FIELDS, values, strict=True))
            if (
                type(trace["invocations"]) is not int
                or trace["invocations"] != 1
                or trace["retryReasons"] != []
                or not isinstance(trace["failureDetails"], list)
                or not isinstance(trace["failureMessages"], list)
                or len(trace["failureDetails"]) != len(trace["failureMessages"])
                or (trace["status"] == "failed") != bool(trace["failureMessages"])
            ):
                raise ValueError("Incomplete CommonJS invocation")
            for key, value in trace.items():
                if key in _FIELDS[:6] or key in row:
                    if (
                        key not in row
                        or type(row[key]) is not type(value)
                        or row[key] != value
                    ):
                        raise ValueError("Conflicting Jest history")
                else:
                    row[key] = value
    if history:
        raise ValueError("Unmatched Jest history")
    return json.dumps(result, separators=(",", ":"))


# Preserve the original JSON and an independent ordered record of every
# invocation. V8 records the scripts actually executed by each worker.
JEST_CJS_PROBE = r"""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from urllib.parse import urlsplit,unquote
env=os.environ
parser=sys.argv[1]
argv=sys.argv[2:]
assert parser=='jest_json' and tuple(argv) in __COMMANDS__
root=Path.cwd().resolve()
assert root==Path(env['SWE_HARBOR_WORKSPACE_DIR']).resolve()
identity={k:env['SWE_HARBOR_'+k.upper()] for k in (
    'attempt_id','run_generation','plan_sha256','group_id','step_idx','repo_alias','step_nonce')}
path=Path(env['SWE_HARBOR_REPORT_PATH'])
assert not path.exists() and not path.is_symlink()
area=path.with_suffix('.cjs-trace')
area.mkdir(mode=0o700)
def checked(p,limit):
    assert p.is_file() and p.resolve()==p and p.stat().st_size<=limit*1024*1024
    return p.read_bytes()
def checksum(p):
    return hashlib.sha256(checked(p,64)).hexdigest()
manifest=root/'package.json'
initial=checksum(manifest)
package=json.loads(manifest.read_bytes())
scripts=package['scripts']
alias=argv[3]
assert package['name']=='stylelint' and package['jest']['preset']=='jest-preset-stylelint'
assert 'testResultsProcessor' not in package['jest']
assert scripts['test']==('jest --coverage' if alias=='jest' else 'jest')
assert scripts[alias]==('jest' if alias=='jest' else 'jest --coverage')
assert not any(p+alias in scripts for p in ('pre','post'))
before={p:checksum(p) for p in root.rglob('*.js') if p.is_file() and not p.is_symlink()}
coverage=area/'v8'
coverage.mkdir()
hook=area/'flush.cjs'
hook.write_text('''if (process.env.JEST_WORKER_ID) {
  const {takeCoverage} = require("node:v8");
  setInterval(takeCoverage, 3500).unref();
}
''')
monitor=area/'observer.cjs'
monitor.write_text(r'''
const fs = require('node:fs');
const keys = __FIELDS__;
module.exports = result => {
  const records = result.testResults.map(suite => [
    suite.testFilePath, suite.testResults.map(row => keys.map(key => row[key]))
  ]);
  fs.writeFileSync(__dirname+'/history.json', JSON.stringify(records), {flag:'wx'});
  return result;
};
''')
output=area/'standard.json'
child={k:v for k,v in env.items() if not k.startswith(('SWE_HARBOR_', '_SWE_HB_'))}
child.update(npm_config_offline='true',NODE_V8_COVERAGE=str(coverage))
child['NODE_OPTIONS']=child.get('NODE_OPTIONS','')+' --require='+str(hook)
run=subprocess.run([*argv,'--outputFile='+str(output),'--testResultsProcessor='+str(monitor)],
                   env=child,capture_output=True)
assert run.returncode in (0,1) and max(len(run.stderr),len(run.stdout))<=16*1024*1024
assert checksum(manifest)==initial
sources=set()
for trace in coverage.glob('*.json'):
    for script in json.loads(checked(trace,64))['result']:
        uri=urlsplit(script['url'])
        if uri.scheme!='file' or uri.netloc or not uri.path.endswith('.js'):
            continue
        p=Path(unquote(uri.path))
        if p in before and any(r['count']>0 for f in script['functions'] for r in f['ranges']):
            sources.add(p)
assert sources and all(before[p]==checksum(p) for p in sources)
doc=dict(identity=identity,argv=argv,parser=parser,rc=run.returncode,workspace=str(root),
         stdout=checked(output,16).decode(),stderr=run.stderr.decode(),manifest=initial,
         history=json.loads(checked(area/'history.json',16)),
         files={p.relative_to(root).as_posix():before[p] for p in sorted(sources)})
with path.open('x',encoding='utf8') as f:
    json.dump(doc,f,sort_keys=True,separators=(',',':'))
print('Native coverage suite completed',parser,run.returncode,len(sources))
sys.exit(run.returncode)
""".replace("__COMMANDS__", repr(JEST_CJS_COMMANDS)).replace(
    "__FIELDS__", json.dumps(_FIELDS)
)
