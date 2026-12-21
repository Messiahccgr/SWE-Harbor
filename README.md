# SWE-Harbor

SWE-Harbor runs software engineering tasks in the order defined by a task graph. It uses [Harbor](https://github.com/harbor-framework/harbor) for agent trials and adds the `harbor swe-ark` command for bundle validation, Docker execution, grading and replay.

The default `anchor` mode gives each position a fresh container and its own starting code. For E2 graphs with a handoff plan, `--continuous` carries approved code changes into the next workspace.

## Install

Use Python 3.13, Git and [uv](https://docs.astral.sh/uv/). Run the CLI from this checkout to use the bundled evaluation code.

```bash
git clone https://github.com/Messiahccgr/SWE-Harbor.git
cd SWE-Harbor
uv sync --locked --no-dev
```

## Try the harness locally

The tests build a two-task calculator graph in a temporary directory. The following checks run without Docker, model credentials or benchmark data.

```bash
uv sync --locked --no-dev --group swe-test
.venv/bin/python -m pytest tests/swe_ark tests/unit/test_ark_statement_scope.py -m "not runtime" -q
```

## Run a benchmark

Obtain a ReleaseBundle v1, the publisher's trusted SHA-256 digest of `control/release.json` and the pinned Docker images separately. The public task, graph and position tables describe the benchmark. Execution also requires the bundle's workspaces, runtime plans and verifier inputs.

Set `BUNDLE` to the extracted release directory, `RELEASE_SHA256` to the supplied digest and `STATE` to a private results directory outside the bundle. Preload the images on a Linux Docker host.

```bash
umask 077
.venv/bin/harbor swe-ark validate-bundle "$BUNDLE" \
  --expected-sha256 "$RELEASE_SHA256" --json
.venv/bin/harbor swe-ark run-docker "$BUNDLE" \
  --expected-sha256 "$RELEASE_SHA256" --state-dir "$STATE" --run-id smoke
```

The smoke run uses `nop`, which leaves the workspace unchanged. Add `--agent-config PATH` to run your own agent and `--graph GRAPH_ID` to select a graph. Each position receives `1` for a verified pass, `0` for a proven failure or `null` for insufficient evidence. A completed run can include failed tasks.

See the [Docker guide](SWE_ARK.md) for image requirements, resume behavior, the Python API and Docker tests.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/harbor/swe_ark](src/harbor/swe_ark/) | CLI, bundle loader, graph orchestration, grading and metrics |
| [src/harbor/swe_harbor](src/harbor/swe_harbor/) | Protocol contracts, Docker isolation, overlays and trusted evidence storage |
| [src/harbor](src/harbor/) | Harbor agents, environments, trials and jobs |
| [tests/swe_ark](tests/swe_ark/) | Standalone regression tests with synthetic inputs |

This fork is based on Harbor v0.28.0 and distributed under the [Apache License 2.0](LICENSE). See [fork details](UPSTREAM_FORK.md), the [upstream README](UPSTREAM_README.md) and [Harbor citation](CITATION.cff).
