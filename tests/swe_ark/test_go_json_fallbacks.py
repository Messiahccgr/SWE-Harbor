import hashlib
import json
import subprocess
import sys

import pytest

from harbor.swe_harbor.native import (
    _STAGE_GO_JSON,
    GO_JSON_FALLBACKS,
    NATIVE_COMMANDS,
    NATIVE_PROBE,
    native_probe_for,
)

GO = NATIVE_COMMANDS["go_test_json"]


def _entries(root):
    records = []
    for name in ("functions", "retries"):
        source = f"parser/testdata/{name}.json"
        data = json.dumps({name: [1, 2]}).encode()
        f = root / source
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(data)
        records.append(
            {
                "source": source,
                "url": f"https://example.org/workflows/{name}.json",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return records


def _stage(root, records):
    env = {GO_JSON_FALLBACKS: json.dumps(records)}
    script = native_probe_for(GO, env=env)
    assert script.count(_STAGE_GO_JSON) == 1
    assert script.replace(_STAGE_GO_JSON, "") == NATIVE_PROBE
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from pathlib import Path\nimport sys,hashlib,json\n"
            "root=Path.cwd()\nchild=json.loads(sys.argv[1])\ngo=True\n"
            + _STAGE_GO_JSON
            + "\nassert child == {}",
            json.dumps(env),
        ],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
        timeout=10,
    )


def test_go_json_stages_pinned_bytes_once(tmp_path):
    records = _entries(tmp_path)
    proc = _stage(tmp_path, records)
    assert proc.returncode == 0, proc.stderr
    for record in records:
        replica = tmp_path / "parser" / record["url"]
        source = tmp_path / record["source"]
        assert replica.read_bytes() == source.read_bytes()
        assert replica.stat().st_mode & 0o777 == 0o444
        assert not replica.samefile(source)
    assert _stage(tmp_path, records).returncode != 0


@pytest.mark.parametrize(
    "problem",
    [
        "url",
        "path",
        "hash",
        "duplicate",
        "executable",
        "link",
        "parent",
        "invalid_json",
    ],
)
def test_go_json_rejects_unsafe_manifest_before_writing(tmp_path, problem):
    records = _entries(tmp_path)
    item = records[-1]
    f = tmp_path / item["source"]
    ns = tmp_path / "parser/https:"
    if problem == "url":
        item["url"] = "https://example.org/../inject.json"
    elif problem == "path":
        item["source"] = "../" + item["source"]
    elif problem == "hash":
        f.write_bytes(b"{}")
    elif problem == "duplicate":
        item["url"] = records[0]["url"]
    elif problem == "executable":
        f.chmod(0o755)
    elif problem == "link":
        f.symlink_to(f.rename(f.with_suffix(".orig")))
    elif problem == "parent":
        ns.symlink_to(tmp_path)
    elif problem == "invalid_json":
        f.write_bytes(b"invalid")
        item["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    assert _stage(tmp_path, records).returncode != 0
    assert not (ns / "example.org").exists()


def test_unrelated_probes_cannot_use_go_json():
    assert native_probe_for(GO, env={}) == NATIVE_PROBE
    env = {GO_JSON_FALLBACKS: "[]"}
    with pytest.raises(ValueError):
        native_probe_for(NATIVE_COMMANDS["cargo_test_output"], env=env)
    with pytest.raises(ValueError):
        native_probe_for(GO, env={**env, "SSL_CERT_FILE": "/tmp/other.pem"})
