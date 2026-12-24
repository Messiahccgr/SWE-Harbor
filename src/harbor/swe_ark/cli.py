"""Typer CLI subcommand `harbor swe-ark` registered on upstream `harbor.cli.main:app`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from harbor.models.trial.config import AgentConfig, EnvironmentConfig
from harbor.swe_ark.bundle import load_release_bundle
from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.exporter import (
    export_release_bundle_dataset,
    lint_exported_harbor_task,
    validate_release_execution,
)
from harbor.swe_ark.orchestrator import (
    SWEArkGraphOrchestrator,
    run_swe_ark_regrade_preflight,
)
from harbor.swe_ark.trinity_backend import TrinitySWEArkBackend
from harbor.swe_harbor.agent_bundle import pack_agent_bundle
from harbor.swe_harbor.docker import run_docker_network_preflight
from harbor.swe_harbor.errors import SWEHarborError
from harbor.swe_harbor.network import DEFAULT_EGRESS_SIDECAR_IMAGE
from harbor.swe_harbor.registry import TrustedControlStore, TrustedProtocolRegistry

swe_ark_app = typer.Typer(
    name="swe-ark",
    no_args_is_help=True,
    help="Validate SWE-Ark releases, export tasks, run Docker trials and check regrades.",
)


@swe_ark_app.command("validate-bundle")
def validate_bundle_cmd(
    bundle_dir: Annotated[
        Path, typer.Argument(help="Path to ReleaseBundle v1 root directory.")
    ],
    expected_sha256: Annotated[
        str | None,
        typer.Option(
            "--expected-sha256", help="Optional pinned SHA-256 of control/release.json."
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit structured JSON output.")
    ] = False,
) -> None:
    """Verify external root commitment, asset digests, graph rules, and task specs of a ReleaseBundle v1."""
    try:
        loaded = load_release_bundle(
            bundle_dir, expected_release_sha256=expected_sha256
        )
        validate_release_execution(loaded, sorted(loaded.graphs), production=False)
    except SWEHarborError as exc:
        if as_json:
            print(
                json.dumps(
                    {"valid": False, "code": exc.code, "error": str(exc)},
                    sort_keys=True,
                )
            )
        else:
            typer.echo(f"INVALID ({exc.code}): {exc}", err=True)
        raise typer.Exit(code=1) from None

    payload = {
        "valid": True,
        "root_verified": loaded.root_verified,
        "release_id": loaded.manifest["release_id"],
        "release_sha256": loaded.release_sha256,
        "graphs": len(loaded.graphs),
        "bindings": len(loaded.bindings_by_id),
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True))
    else:
        typer.echo(
            f"VALID release_id={payload['release_id']} graphs={payload['graphs']} bindings={payload['bindings']}"
        )


@swe_ark_app.command("export-tasks")
def export_tasks_cmd(
    bundle_dir: Annotated[
        Path, typer.Argument(help="Path to ReleaseBundle v1 root directory.")
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir", "-o", help="Destination directory for Harbor tasks."
        ),
    ],
    lint: Annotated[
        bool,
        typer.Option(
            "--lint/--no-lint", help="Run Harbor built-in linter on exported tasks."
        ),
    ] = True,
    require_production_images: Annotated[
        bool,
        typer.Option(
            "--require-production-images/--allow-fixture-images",
            help="Require real @sha256:<64hex> container image digests for production export.",
        ),
    ] = False,
    expected_sha256: Annotated[
        str | None,
        typer.Option(
            "--expected-sha256",
            help="Trusted SHA-256 of control/release.json. Required for production exports.",
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit structured JSON output.")
    ] = False,
) -> None:
    """Export public-safe Harbor Task directories (`task.toml`, `instruction.md`, `environment/`, `tests/`)."""
    try:
        loaded = load_release_bundle(
            bundle_dir, expected_release_sha256=expected_sha256
        )
        exported = export_release_bundle_dataset(
            bundle=loaded,
            output_dir=output_dir,
            require_production_images=require_production_images,
        )
    except (BundleIntegrityError, SWEHarborError) as exc:
        if as_json:
            print(
                json.dumps(
                    {"ok": False, "code": exc.code, "error": str(exc)}, sort_keys=True
                )
            )
        else:
            typer.echo(f"EXPORT FAILED ({exc.code}): {exc}", err=True)
        raise typer.Exit(code=1) from None

    lint_errors: dict[str, list[str]] = {}
    if lint:
        for t_dir in exported:
            findings = lint_exported_harbor_task(t_dir, include_all_rules=True)
            if findings:
                lint_errors[t_dir.name] = [f"{f.rule}: {f.message}" for f in findings]

    ok = len(lint_errors) == 0
    payload = {
        "ok": ok,
        "exported_count": len(exported),
        "release_sha256": loaded.release_sha256,
        "root_verified": loaded.root_verified,
        "tasks": [p.name for p in exported],
        "lint_errors": lint_errors,
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True))
    elif not ok:
        typer.echo(f"LINT FAILED on exported tasks: {lint_errors}", err=True)
    else:
        typer.echo(
            f"Exported {len(exported)} lint-clean Harbor task(s) to {output_dir}"
        )

    if not ok:
        raise typer.Exit(code=1)


@swe_ark_app.command("check-regrade")
def check_regrade_cmd(
    bundle_dir: Annotated[
        Path, typer.Option("--bundle", help="Path to ReleaseBundle v1 root directory.")
    ],
    control_root: Annotated[
        Path,
        typer.Option(
            "--control-root", help="Path to TrustedControlStore root directory."
        ),
    ],
    source_attempt_id: Annotated[
        str, typer.Option("--attempt-id", help="Recorded source attempt_id.")
    ],
    source_trial_dir: Annotated[
        Path,
        typer.Option("--source-trial", help="Path to recorded Harbor trial directory."),
    ],
    expected_task_name: Annotated[
        str | None,
        typer.Option(
            "--task-name",
            help="Optional Harbor task name (swe-ark/<alias>) to cross-check against control-plane registration.",
        ),
    ] = None,
    expected_answer_fingerprint: Annotated[
        str | None,
        typer.Option(
            "--answer-fp",
            help="Optional answer_fingerprint to cross-check against backend-derived target fingerprint.",
        ),
    ] = None,
    target_grader_fingerprint: Annotated[
        str | None,
        typer.Option(
            "--grader-fp",
            help="Optional target grader_fingerprint to cross-check against backend-derived target fingerprint.",
        ),
    ] = None,
    target_task_dir: Annotated[
        Path | None,
        typer.Option(
            "--target-task-dir",
            help="Optional target Harbor task directory whose bytes/config/verifier image must match trusted backend.",
        ),
    ] = None,
    expected_sha256: Annotated[
        str | None,
        typer.Option(
            "--expected-sha256",
            help="Trusted SHA-256 of control/release.json. Defaults to the source registration commitment.",
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit structured JSON output.")
    ] = False,
) -> None:
    """Run mandatory pre-regrade source trial & dual-fingerprint guard (`evalcraft-design.md` §6.3, B9, R14)."""
    try:
        loaded = load_release_bundle(
            bundle_dir, expected_release_sha256=expected_sha256
        )
        backend = TrinitySWEArkBackend(loaded)
        reg = TrustedProtocolRegistry()
        reg.register(backend)
        store = TrustedControlStore(control_root=control_root, registry=reg)
        try:
            report, source, _, _, target_prepared, preflight_scope = (
                run_swe_ark_regrade_preflight(
                    bundle=loaded,
                    store=store,
                    source_attempt_id=source_attempt_id,
                    source_trial_dir=source_trial_dir,
                    target_task_dir=target_task_dir,
                    target_backend=backend,
                    expected_task_name=expected_task_name,
                    caller_expected_answer_fingerprint=expected_answer_fingerprint,
                    caller_target_grader_fingerprint=target_grader_fingerprint,
                )
            )
            if (
                not loaded.root_verified
                and source.bundle_root_sha256 != loaded.release_sha256
            ):
                raise BundleIntegrityError(
                    "No trusted release commitment for this trial",
                    code="missing_release_pin",
                )
        finally:
            store.close()
    except (BundleIntegrityError, SWEHarborError) as exc:
        if as_json:
            print(
                json.dumps(
                    {"regradable": False, "code": exc.code, "error": str(exc)},
                    sort_keys=True,
                )
            )
        else:
            typer.echo(f"REGRADE BLOCKED ({exc.code}): {exc}", err=True)
        raise typer.Exit(code=1) from None

    payload = {
        "regradable": True,
        "release_sha256": loaded.release_sha256,
        "pin_source": "external" if loaded.root_verified else "source_registration",
        "preflight_scope": preflight_scope,
        "target_task_dir_verified": target_task_dir is not None,
        "derived_verifier_image_ref": target_prepared.verifier_image_ref,
        "derived_answer_fingerprint": target_prepared.answer_fingerprint,
        "derived_grader_fingerprint": target_prepared.grader_fingerprint,
        "source_attempt_id": report.source_attempt_id,
        "source_trial_uuid": report.source_trial_uuid,
        "grader_changed": report.grader_changed,
        "source_tree_digest": report.source_tree_digest,
    }
    if as_json:
        print(json.dumps(payload, sort_keys=True))
    else:
        typer.echo(
            f"REGRADE OK attempt={report.source_attempt_id} grader_changed={report.grader_changed} scope={preflight_scope}"
        )


@swe_ark_app.command("run-docker")
def run_docker_cmd(
    bundle_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    expected_sha256: Annotated[
        str,
        typer.Option(
            "--expected-sha256", help="Trusted SHA-256 of control/release.json."
        ),
    ],
    state_dir: Annotated[
        Path,
        typer.Option(
            "--state-dir", file_okay=False, help="Private trial and recovery directory."
        ),
    ],
    run_id: Annotated[str, typer.Option("--run-id")],
    graph: Annotated[
        list[str] | None,
        typer.Option(
            "--graph",
            help="Repeat to select several graphs. Defaults to the entire release.",
        ),
    ] = None,
    agent_config: Annotated[
        Path | None,
        typer.Option(
            "--agent-config",
            exists=True,
            dir_okay=False,
            help="Trusted Harbor AgentConfig JSON. Defaults to the offline nop agent.",
        ),
    ] = None,
    continuous: Annotated[bool, typer.Option("--continuous/--anchor")] = False,
    attempt: Annotated[int, typer.Option("--attempt", min=1)] = 1,
    agent_network_mode: Annotated[
        Literal["no-network", "allowlist"],
        typer.Option(
            "--agent-network-mode",
            help="Agent container network mode ('no-network' default, or 'allowlist' for LLM API egress).",
        ),
    ] = "no-network",
    allow_host: Annotated[
        list[str] | None,
        typer.Option(
            "--allow-host",
            help="Repeat to allowlist exact LLM API/gateway hostnames or IPs for the agent container.",
        ),
    ] = None,
    preflight_url: Annotated[
        list[str] | None,
        typer.Option(
            "--preflight-url",
            help="Repeat to specify HTTP(S) URLs probed before agent start to verify allowlist reachability.",
        ),
    ] = None,
    agent_bundle: Annotated[
        Path | None,
        typer.Option(
            "--agent-bundle",
            exists=True,
            help="Host path to an offline agent executable or bundle directory injected into /opt/swe-agent.",
        ),
    ] = None,
    egress_sidecar_image: Annotated[
        str,
        typer.Option(
            "--egress-sidecar-image",
            help="Local Docker image for Harbor's egress-control sidecar (used in allowlist mode).",
        ),
    ] = DEFAULT_EGRESS_SIDECAR_IMAGE,
) -> None:
    """Run or resume an SWE-Ark graph with pinned images in separate offline containers."""
    try:
        release = load_release_bundle(
            bundle_dir, expected_release_sha256=expected_sha256
        )
        agent = (
            AgentConfig.model_validate_json(agent_config.read_bytes())
            if agent_config is not None
            else AgentConfig(name="nop")
        )
        # When an offline agent bundle is provided for an installed agent, default skip_install=True
        # unless explicitly configured so agents like mini-swe-agent don't attempt online installs.
        if (
            agent_bundle is not None
            and agent.name not in {"nop", "oracle"}
            and "skip_install" not in (agent.kwargs or {})
        ):
            agent = agent.model_copy(
                update={"kwargs": {**(agent.kwargs or {}), "skip_install": True}}
            )
        engine = SWEArkGraphOrchestrator(
            release,
            state_dir=state_dir,
            environment_config=EnvironmentConfig(type="docker"),
            agent_network_mode=agent_network_mode,
            agent_allowed_hosts=tuple(allow_host or ()),
            agent_preflight_urls=tuple(preflight_url or ()),
            agent_bundle_path=agent_bundle,
            egress_sidecar_image=egress_sidecar_image,
        )
        result = engine.evaluate(
            run_id=run_id,
            agent=agent,
            mode="continuous" if continuous else "anchor",
            graph_ids=graph,
            attempt=attempt,
        )
    except (SWEHarborError, OSError, ValueError, RuntimeError) as exc:
        typer.echo(
            json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "code": getattr(exc, "code", "docker_run_failed"),
                },
                ensure_ascii=False,
            ),
            err=True,
        )
        raise typer.Exit(code=1) from None
    counts = result.accounting
    complete = counts is not None and counts.judgeable_count == counts.planned_total
    typer.echo(
        json.dumps(
            {
                "ok": complete,
                "release_sha256": release.release_sha256,
                "attempt": attempt,
                "summary": result.summary.model_dump(mode="json"),
                "accounting": counts.model_dump(mode="json")
                if counts is not None
                else None,
                "grades": [grade.model_dump(mode="json") for grade in result.grades],
            },
            sort_keys=True,
        )
    )
    if not complete:
        raise typer.Exit(code=1)


@swe_ark_app.command("check-network")
def check_network_cmd(
    image: Annotated[
        str,
        typer.Option(
            "--image",
            help="Pinned local Docker task image (repo@sha256:<64hex>) used for live preflight.",
        ),
    ],
    network_mode: Annotated[
        Literal["no-network", "allowlist"],
        typer.Option(
            "--network-mode",
            help="Agent network mode to test ('allowlist' or 'no-network').",
        ),
    ] = "allowlist",
    allow_host: Annotated[
        list[str] | None,
        typer.Option(
            "--allow-host",
            help="Repeat to specify exact allowlisted LLM API/gateway hosts.",
        ),
    ] = None,
    preflight_url: Annotated[
        list[str] | None,
        typer.Option(
            "--preflight-url",
            help="Repeat to specify HTTP(S) URLs probed from inside the agent container.",
        ),
    ] = None,
    agent_bundle: Annotated[
        Path | None,
        typer.Option(
            "--agent-bundle",
            exists=True,
            help="Optional host path to an offline agent binary or bundle directory to test.",
        ),
    ] = None,
    egress_sidecar_image: Annotated[
        str,
        typer.Option(
            "--egress-sidecar-image",
            help="Local Docker image for Harbor's egress-control sidecar.",
        ),
    ] = DEFAULT_EGRESS_SIDECAR_IMAGE,
) -> None:
    """Run mandatory pre-evaluation network fence & offline agent bundle verification in Docker."""
    try:
        report = asyncio.run(
            run_docker_network_preflight(
                image_ref=image,
                network_mode=network_mode,
                allowed_hosts=tuple(allow_host or ()),
                preflight_urls=tuple(preflight_url or ()),
                agent_bundle_path=agent_bundle,
                egress_sidecar_image=egress_sidecar_image,
                raise_on_probe_failure=False,
            )
        )
    except (SWEHarborError, OSError, ValueError, RuntimeError) as exc:
        typer.echo(
            json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "code": getattr(exc, "code", "network_preflight_failed"),
                },
                sort_keys=True,
                ensure_ascii=False,
            ),
            err=True,
        )
        raise typer.Exit(code=1) from None
    typer.echo(json.dumps(report, sort_keys=True, ensure_ascii=False))
    if not report.get("ok"):
        raise typer.Exit(code=1)


@swe_ark_app.command("pack-agent")
def pack_agent_cmd(
    source: Annotated[
        Path,
        typer.Argument(
            exists=True,
            help="Host executable (e.g. /home/user/.local/bin/codex) or tool directory to package.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Destination directory for the portable offline agent bundle.",
        ),
    ],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Optional logical agent name for bundle metadata."),
    ] = None,
    version: Annotated[
        str | None,
        typer.Option("--version", help="Optional version tag for bundle metadata."),
    ] = None,
    entry_bin: Annotated[
        list[str] | None,
        typer.Option(
            "--entry-bin",
            help="Optional explicit executable name(s) under bin/ to expose in /usr/local/bin.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Replace an existing output directory."),
    ] = False,
) -> None:
    """Package a host agent binary or directory into a fingerprinted offline SWE-Harbor bundle."""
    try:
        manifest = pack_agent_bundle(
            source,
            output_dir,
            name=name,
            version=version,
            entry_bins=tuple(entry_bin or ()) or None,
            overwrite=overwrite,
        )
    except (SWEHarborError, OSError, ValueError) as exc:
        typer.echo(
            json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "code": getattr(exc, "code", "pack_agent_failed"),
                },
                sort_keys=True,
                ensure_ascii=False,
            ),
            err=True,
        )
        raise typer.Exit(code=1) from None
    typer.echo(json.dumps({"ok": True, **manifest}, sort_keys=True, ensure_ascii=False))
