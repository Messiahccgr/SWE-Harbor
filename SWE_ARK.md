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

The JSON output includes `grades`, `summary` and full-denominator `accounting`. An exit code of zero means that every planned position received a decision. A failed submission can therefore be part of a successful run. The score is 1 for a verified pass, 0 for a proven failure and null when evidence is insufficient. Inspect the per-attempt reason for unstarted, blocked or indeterminate positions.

## Image and execution requirements

- Use a local Linux Docker daemon and preloaded images with a repository digest such as `example/repo@sha256:<64 hex digits>`. Confirm local availability with `docker image inspect "$IMAGE_REF"`. Tag-only references, Dockerfile builds, declared image volumes and host mounts are unsupported. The runner disables network access and image pulls.
- The image needs `/bin/sh`, `/bin/bash`, standard Linux utilities including `sleep infinity`, Python 3, Git, pytest and all task dependencies. Keep hidden tests, solutions and host credentials out of images. The agent and test commands use UID/GID 65532. Trusted staging and cleanup commands use the container administrator.
- The structured Docker runner supports pytest invocations, including `python3 -m pytest`, and the Stage 2 pytest + JUnit XML plan. A declared XML event file must be freshly produced and agree with the pytest report. A required local binary needs an executable mapping matching the staged or built file. Unknown parsers and test commands lacking a supported source probe are rejected before the agent runs.
- The agent container stops before transfer. Both the host and a separate verifier reconcile the wire copy with the frozen manifest. Each execution group then starts from a fresh image and receives its own assembled trees and read-only inputs. Test processes can read `SWE_HARBOR_WORKSPACE_DIR`, `SWE_HARBOR_COMPANIONS_DIR` and `SWE_HARBOR_INPUTS_DIR`.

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

The standalone tests generate a small calculator graph. To include Docker tests, set `SWE_ARK_DOCKER_IMAGE` to a local image digest reference meeting the requirements above. The Docker cases exercise empty, correct and wrong submissions, replay, regrading, isolation, resume, self-tests and binary loading. They skip when the image variable is unset.

```bash
uv sync --locked --no-dev --group swe-test
export SWE_ARK_DOCKER_IMAGE="$IMAGE_REF"
.venv/bin/python -m pytest tests/swe_ark tests/unit/test_ark_statement_scope.py -q -n 4
```
