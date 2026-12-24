# Running SWE-Ark in Docker

Run these commands from this checkout of Harbor. The evaluation inputs are a Stage 2 ReleaseBundle, its independently trusted SHA-256 for `control/release.json`, and the prebuilt images referenced by the release. Keep the bundle immutable. Store results and agent configuration in private locations outside the bundle.

## Before a trial

Set `BUNDLE`, `RELEASE_SHA256` and `STATE` to the release directory, the 64-character digest from the publisher and a private state directory. A digest calculated from an untrusted download cannot establish its origin.

```bash
umask 077
.venv/bin/harbor swe-ark validate-bundle "$BUNDLE" \
  --expected-sha256 "$RELEASE_SHA256" --json
.venv/bin/harbor swe-ark run-docker "$BUNDLE" \
  --expected-sha256 "$RELEASE_SHA256" --state-dir "$STATE" --run-id smoke
```

The default agent is Harbor's offline `nop`. It submits the starting workspace unchanged. The runner follows each graph’s order and grades every position separately. In the default `anchor` mode, each position starts in a fresh container at its own baseline. Repeat `--graph GRAPH_ID` to select graphs. Each agent receives the current task, its approved materials and any required submission instructions.

Use `--continuous` only for E2 graphs with a handoff plan. Harbor transfers the approved product code into the next workspace. A missing plan or a merge conflict blocks the dependent steps. Other scenarios keep their own baselines.

Use `--agent-config PATH` only with an operator-approved Harbor `AgentConfig` JSON file. Harbor loads the agent adapter on the host, where it may use credentials or external services. Tools installed inside the task container run under the container's network policy.

## Running containerized coding agents (allowlist + offline bundle)

By default, both agent and verifier containers run with `--network none`. To run containerized CLI agents (such as `codex`, `claude-code`, or other Harbor `BaseInstalledAgent` adapters) without rebuilding task images or opening public internet access:

1. **Build Harbor's egress-control sidecar once locally** (uses Linux `nftables` + `gost` SNI/Host allowlisting):

```bash
docker build -t harbor-prebuilt:harbor-docker-egress-control-sidecar \
  src/harbor/environments/docker/harbor-docker-egress-control-sidecar
```

2. **Package an offline agent binary or directory** (injected read-only into `/opt/swe-agent` and symlinked to `/usr/local/bin` before the agent starts; its SHA-256 is bound into `answer_fingerprint`):

```bash
.venv/bin/harbor swe-ark pack-agent "$(command -v codex)" \
  --output-dir "$STATE/bundles/codex" --name codex
```

3. **Run the mandatory pre-evaluation network fence and bundle check** before starting a benchmark run. This verifies static allowlist rules (rejecting wildcards, code hosts like `github.com`, package registries, search engines, and metadata IPs), proves non-allowlisted traffic (`github.com:443`, `1.1.1.1:443`) is blocked inside the container, proves the allowlisted LLM endpoint is reachable, and verifies injected binaries execute as UID `65532`:

```bash
.venv/bin/harbor swe-ark check-network \
  --image "$IMAGE_REF" \
  --network-mode allowlist \
  --allow-host ark.cn-beijing.volces.com \
  --preflight-url https://ark.cn-beijing.volces.com/api/v3 \
  --agent-bundle "$STATE/bundles/codex"
```

4. **Run the release with the allowlist and offline bundle** (set `"skip_install": true` in your `AgentConfig` `kwargs` so the agent uses the injected binary instead of attempting online installation; the separate verifier container always stays strictly `--network none` with no agent bundle injected):

```bash
.venv/bin/harbor swe-ark run-docker "$BUNDLE" \
  --expected-sha256 "$RELEASE_SHA256" --state-dir "$STATE" --run-id live-codex \
  --agent-config "$STATE/codex-agent.json" \
  --agent-network-mode allowlist \
  --allow-host ark.cn-beijing.volces.com \
  --preflight-url https://ark.cn-beijing.volces.com/api/v3 \
  --agent-bundle "$STATE/bundles/codex"
```

When routing through a host-side LLM gateway via `--allow-host host.docker.internal`, also pass `--preflight-url http://host.docker.internal:<port>/...` and avoid exposing unrelated services on `0.0.0.0`.

> [!NOTE]
> - The upstream `harbor-docker-egress-control-sidecar` enforces TCP allowlisting via `nftables` + `gost` SNI/Host inspection; it permits DNS to the container's configured resolver and ICMP, and hostname rules (including `host.docker.internal`) are port-agnostic. Use an isolated gateway host or a dedicated hardened sidecar when strict DNS/port isolation is required.
> - Multi-file Python virtualenv bundles (`mini-swe-agent`, `aider`, `swe-agent`) automatically keep reserved helper binaries (`python3`, `pip`, `pytest`, etc.) isolated inside `/opt/swe-agent/bin` without overwriting `/usr/local/bin`. Agents that hardcode custom paths or require a named `/etc/passwd` user for UID `65532` (such as `openhands`) need image-level or adapter-specific support.

The JSON output includes `grades`, `summary` and full-denominator `accounting`. An exit code of zero means that every planned position received a decision. A failed submission can therefore be part of a successful run. The score is 1 for a verified pass, 0 for a proven failure and null when evidence is insufficient. Inspect the per-attempt reason for unstarted, blocked or indeterminate positions.

## Image and execution requirements

- Use a local Linux Docker daemon and preloaded images with a repository digest such as `example/repo@sha256:<64 hex digits>`. Confirm local availability with `docker image inspect "$IMAGE_REF"`. Tag-only references, Dockerfile builds, declared image volumes and host mounts are unsupported. The runner disables network access and image pulls.
- A pinned image with the label `io.swe-ark.loopback-host=demo.robustperception.io` gets a local alias for `127.0.0.1` in each new container. This supports offline suites that use a local Prometheus server. Include the server, its license and its configuration in the image. Have the runtime plan start the service and check a real scrape before running tests in each execution group.
- The offline workflow SDK suite uses `io.swe-ark.loopback-host=raw.githubusercontent.com` only together with the reviewed `io.swe-ark.workflow-fixture` source digest. Keep the container offline. Verify the executable and the two workflow documents against their digests, then check both HTTPS responses and a missing path in each group. The test plan uses `PWD=/tmp/sdk-go` and `SSL_CERT_FILE=/tmp/workflow-test.pem`, remapped to the group's private temporary directory. Create the project alias there with an absolute target equal to the group's workspace and copy only the temporary public certificate. The Go probe discovers sources in the physical checkout and checks directory identity before running the unchanged suite through that alias. Unknown hosts and inconsistent labels are rejected. Unlabelled images keep their default host configuration.
- For Go readers that open an unreachable URL as a local path, pass the verified recipe's `go_json_fallbacks` array as JSON in the Go test step's `SWE_ARK_GO_JSON_FALLBACKS` environment entry. The native probe checks the source, SHA-256 and empty destination namespace before copying each existing testdata document into the temporary checkout. The probe removes the entry from the test process environment. Use this only for the offline file fallback, separately from the HTTPS service.
- The image needs `/bin/sh`, `/bin/bash`, standard Linux utilities including `sleep infinity`, Python 3, Git, pytest and all task dependencies. Keep hidden tests, solutions and host credentials out of images. The agent and test commands use UID/GID 65532. Trusted staging and cleanup commands use the container administrator.
- The structured Docker runner supports pytest invocations, including `python3 -m pytest`, and the Stage 2 pytest + JUnit XML plan. A declared XML event file must be freshly produced and agree with the pytest report. A required local binary needs an executable mapping matching the staged or built file. Unknown parsers and test commands lacking a supported source probe are rejected before the agent runs.
- The agent container stops before transfer. Both the host and a separate verifier reconcile the wire copy with the frozen manifest. Each execution group then starts from a fresh image and receives its own assembled trees and read-only inputs. Test processes can read `SWE_HARBOR_WORKSPACE_DIR`, `SWE_HARBOR_COMPANIONS_DIR` and `SWE_HARBOR_INPUTS_DIR`.

### Go, Rust and TypeScript

For these parsers the plan must contain a single test command on the primary repository at `/workspace`. The verifier checks raw framework output against the command, exit code, attempt, plan, group, step and source bytes. It preserves complete test IDs when two tests share a short name.

| Parser | Complete test command | Source evidence |
|---|---|---|
| `go_test_json` | `go test -json -count=1 ./...` | Files selected by `go list` for tested packages |
| `cargo_test_output` | `cargo test --frozen --no-fail-fast` | Compiler dependency records for the build |
| `jest_json` | `npm --silent test -- --json --runInBand` | Local TypeScript modules loaded by V8 |

The default Jest plan uses a package test script of `jest` and may add `--testLocationInResults` for assertion locations. The verifier sets the output file. A filter that selects a subset of tests invalidates the plan.

The CommonJS coverage plan accepts two full-suite entry points. A package with `test` set to `jest --coverage` may run its plain `jest` alias with `--coverage`. A package with `test` set to `jest` may use a `test-coverage` alias set to `jest --coverage`. Both commands use `--json --maxWorkers=2 --testLocationInResults`. The verifier checks the manifest digest and matches each CLI result with its recorded invocation, including its location, status and failure details. Retries, missing history and mismatched reports invalidate the run. V8 records which source files ran. These checks do not measure branch coverage.

Some TypeScript projects ship product APIs under `src/testing/`. The verifier determines their role from the sealed primary workspace, witness patch and overlay plan. A qualifying source must already exist, change in the witness, and expose a named API through a stable export or a verified caller in both trees. The candidate cannot declare a file to be a product API. Test files, test overlays and protected anchors retain their protections. The modification guard and similarity calculation use the same set of approved sources.

Before accepting a graph, compare a no-op and a known solution at every position, regrade the solution from its evidence and run the graph in order. Keep the release bundle, its expected SHA-256 and the pinned image references together. A complete no-op run should report every planned position as judgeable with zero solved positions.

## Resume and regrade

Repeat the same command with the same state directory, run ID, mode, attempt and configuration to resume. Recovery checks the registered native trial and its frozen submission before trusting the graph state. A damaged registration or missing native result can block recovery. Preserve the evidence for inspection. Use `--attempt 2` for a new answer. Use a new run ID after changing the agent, budget or environment. The current runner uses v2 trial identifiers. Use a fresh state directory for runs created with this version. Keep earlier trial records with the runner that produced them.

`harbor swe-ark check-regrade` validates the immutable source trial before a regrade. It accepts `--expected-sha256` and otherwise checks the commitment in the source registration. The Python API exposes `TrustedControlStore.replay_attempt_decision` for replaying stored evidence and `SWEArkGraphOrchestrator.regrade_binding_trial_async` for running a new verifier trial on the same submission. Regrading does not invoke the agent again.

## Export and Python API

Production export is optional. The CLI runs a release directly. Exported tasks require the trusted SWE verifier and attempt registration.

```bash
.venv/bin/harbor swe-ark export-tasks "$BUNDLE" \
  --expected-sha256 "$RELEASE_SHA256" --require-production-images \
  --output-dir "$STATE/export" --json
```

```python
import os
from pathlib import Path

from harbor.models.trial.config import AgentConfig, EnvironmentConfig
from harbor.swe_ark import SWEArkGraphOrchestrator, load_release_bundle

release = load_release_bundle(
    Path(os.environ["BUNDLE"]),
    expected_release_sha256=os.environ["RELEASE_SHA256"],
)
engine = SWEArkGraphOrchestrator(
    release,
    environment_config=EnvironmentConfig(type="docker"),
    state_dir=Path(os.environ["STATE"]),
)
result = engine.evaluate(run_id="python-smoke", agent=AgentConfig(name="nop"))
```

Explicitly select Docker for repository evaluation. Omitting `environment_config` keeps the local environment for trusted synthetic fixtures. A trusted `AgentPort` callback can use `inp.exec_command(...)` to work in the remote `/workspace` directory. Host filesystem calls cannot access that container path. Docker refuses fixture grading callbacks.

## Regression tests

Set `SWE_ARK_DOCKER_IMAGE` to a local digest reference meeting the prerequisites above to include real Docker cases. These tests exercise normal, empty and wrong submissions, structured replay, regrade, native CLI resume, self-tests, binary loading, joint delivery and J3 cross-repository execution. The suite also includes synthetic routing checks for all 20 scenarios. A routing check alone does not establish production readiness for a real repository.

```bash
export SWE_ARK_DOCKER_IMAGE="$IMAGE_REF"
PYTHONPATH=src .venv/bin/python -m pytest tests/swe_ark -q -n 6
```
