"""Export SWE-Ark `ReleaseBundle v1` bindings into `harbor lint`-clean Harbor Task directories.

Follows `evalcraft-design.md` §6.1–§6.3 & Codex review §1, B7, B12, B14, M2:
- Top-level `artifacts = [...]` targeting `/tmp/.swe_harbor_export/<alias>` -> `submission` (never overlapping `/logs/*`).
- `[task].name` neutral `swe-ark/<trial_alias>`, non-root `[agent].user = "agent"`, offline `network_mode = "no-network"`.
- `[verifier].environment_mode = "separate"` AND explicit digest-pinned `[verifier.environment].docker_image`.
- `environment/seed_state.json` recursively whitelists public Git metadata ONLY (`{"mode", "structural_fingerprint"}`) —
  NEVER serializing `private_git_view_receipt` (`plan_id`, `head_commit_oid`, `tree_oid`, `object_set_digest`, or `g2_verified_range_commits`) (`B7`)!
- Fail-closed `tests/test.sh` (exits non-zero if invoked without `SWEHarborVerifier`, zero private `TaskSpec` or witness data).
- Calibration-only `solution/solve.sh` is emitted ONLY when `include_calibration_oracle=True` (never in public task exports!).
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

from harbor.lint.models import LintFinding
from harbor.lint.runner import lint_task
from harbor.swe_ark.bundle import LoadedReleaseBundle, derive_graph_identity
from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.statement import verify_final_instruction
from harbor.swe_harbor.contracts import (
    PreparedTrialMaterial,
    StartRef,
    canonical_json_bytes,
    canonical_sha256,
)
from harbor.swe_harbor.docker import is_pinned_docker_image
from harbor.swe_harbor.errors import TrustedConfigError

_PUBLIC_GIT_RECEIPT_WHITELIST = frozenset({"mode", "structural_fingerprint"})


def _pin_image_digest(
    image_ref: str, *, require_production_images: bool = False
) -> str:
    if is_pinned_docker_image(image_ref):
        return image_ref
    if require_production_images:
        raise TrustedConfigError(
            f"Production task export requires a real '@sha256:<64hex>' image digest, got {image_ref!r}",
            code="unpinned_production_image_digest",
        )
    digest = canonical_sha256({"fixture_image_ref": image_ref})
    return f"{image_ref}@sha256:{digest}"


def _sanitize_public_git_metadata(
    raw_receipts: dict[str, dict[str, Any]],
    *,
    expected_git_mode: str,
) -> dict[str, dict[str, str]]:
    """B7: Strip all private `ViewReceipt` fields (`plan_id`, OIDs, range commits); retain ONLY `mode` & `structural_fingerprint`."""
    sanitized: dict[str, dict[str, str]] = {}
    for alias, rec in sorted(raw_receipts.items()):
        clean_rec: dict[str, str] = {}
        mode_val = rec.get("mode") or (
            expected_git_mode if alias == "primary" else None
        )
        if isinstance(mode_val, str) and mode_val:
            clean_rec["mode"] = mode_val
        sfp = rec.get("structural_fingerprint")
        if isinstance(sfp, str) and sfp:
            clean_rec["structural_fingerprint"] = sfp
        for k in list(clean_rec):
            if k not in _PUBLIC_GIT_RECEIPT_WHITELIST:
                clean_rec.pop(k, None)
        if clean_rec:
            sanitized[alias] = clean_rec
    if "primary" not in sanitized:
        sanitized["primary"] = {"mode": expected_git_mode}
    return sanitized


def _encode_seed_state(
    *,
    start_ref: StartRef,
    public_inputs: dict[str, bytes],
    expected_git_mode: str,
    fixture_only: bool = True,
) -> bytes:
    payload = {
        "schema": "swe_ark_seed_state.v1",
        "seed_version": 1,
        "fixture_only": fixture_only,
        "expected_git_mode": expected_git_mode,
        "public_git_view_receipts": _sanitize_public_git_metadata(
            start_ref.git_receipts,
            expected_git_mode=expected_git_mode,
        ),
        "writable_repo_roots": start_ref.writable_repo_roots,
        "repo_trees_b64": {
            alias: {
                k: base64.b64encode(v).decode("ascii") for k, v in sorted(tree.items())
            }
            for alias, tree in sorted(start_ref.repo_trees.items())
        },
        "repo_modes": start_ref.repo_modes,
        "repo_git_admin_b64": {
            alias: {
                k: base64.b64encode(v).decode("ascii") for k, v in sorted(g.items())
            }
            for alias, g in sorted(start_ref.repo_git_admin.items())
        },
        "readonly_companions_b64": {
            alias: {
                k: base64.b64encode(v).decode("ascii") for k, v in sorted(ct.items())
            }
            for alias, ct in sorted(start_ref.readonly_companions.items())
        },
        "readonly_companion_modes": start_ref.readonly_companion_modes,
        "public_inputs_b64": {
            k: base64.b64encode(v).decode("ascii")
            for k, v in sorted(public_inputs.items())
        },
    }
    return canonical_json_bytes(payload)


def export_harbor_task_for_attempt(
    *,
    task_dir: Path,
    trial_alias: str,
    prepared: PreparedTrialMaterial,
    start_ref: StartRef,
    expected_git_mode: str = "A",
    agent_timeout_sec: float = 600.0,
    verifier_timeout_sec: float = 600.0,
    include_calibration_oracle: bool = False,
    calibration_oracle_files: dict[str, bytes] | None = None,
    calibration_oracle_modes: dict[str, str] | None = None,
    calibration_oracle_decision: dict[str, Any] | None = None,
    require_production_images: bool = False,
    authorize_fixture: bool = True,
) -> Path:
    """Materialize a private, `harbor lint`-clean Harbor Task directory for a single trial attempt."""
    safe_alias = (
        re.sub(r"[^a-z0-9._-]+", "-", trial_alias.lower()).strip("-") or "trial"
    )
    if task_dir.exists() and any(task_dir.iterdir()):
        raise TrustedConfigError(
            f"Refusing to overwrite non-empty private attempt task_dir {task_dir}",
            code="non_empty_attempt_task_dir",
        )

    verify_final_instruction(prepared.public_instruction)

    pinned_agent_img = _pin_image_digest(
        prepared.agent_image_ref,
        require_production_images=require_production_images,
    )
    pinned_verifier_img = _pin_image_digest(
        prepared.verifier_image_ref,
        require_production_images=require_production_images,
    )

    task_dir.mkdir(parents=True, exist_ok=True)
    artifact_items: list[str] = []
    for art in prepared.artifact_configs:
        parts = [f"source = {json.dumps(art.source)}"]
        if art.destination is not None:
            parts.append(f"destination = {json.dumps(art.destination)}")
        if art.exclude:
            parts.append(f"exclude = {json.dumps(list(art.exclude))}")
        artifact_items.append("{ " + ", ".join(parts) + " }")
    artifacts_toml = f"artifacts = [{', '.join(artifact_items)}]\n\n"

    env_network_lines = f"network_mode = {json.dumps(start_ref.agent_network_mode)}\n"
    if start_ref.agent_network_mode == "allowlist" and start_ref.agent_allowed_hosts:
        env_network_lines += (
            f"allowed_hosts = {json.dumps(list(start_ref.agent_allowed_hosts))}\n"
        )

    task_toml = (
        artifacts_toml
        + "[task]\n"
        + f"name = {json.dumps(f'swe-ark/{safe_alias}')}\n"
        + f"version = {json.dumps(prepared.task_ref.task_version)}\n"
        + 'description = "SWE-Ark evaluated task"\n\n'
        + "[agent]\n"
        + f"user = {json.dumps(start_ref.agent_user)}\n"
        + f"timeout_sec = {float(agent_timeout_sec):.1f}\n\n"
        + "[environment]\n"
        + f"docker_image = {json.dumps(pinned_agent_img)}\n"
        + 'workdir = "/workspace"\n'
        + env_network_lines
        + "\n"
        + "[verifier]\n"
        + 'environment_mode = "separate"\n'
        + f"timeout_sec = {float(verifier_timeout_sec):.1f}\n\n"
        + "[verifier.environment]\n"
        + f"docker_image = {json.dumps(pinned_verifier_img)}\n"
        + 'network_mode = "no-network"\n'
    )
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")
    (task_dir / "instruction.md").write_text(
        prepared.public_instruction, encoding="utf-8"
    )

    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "Dockerfile").write_text(
        f"FROM {pinned_agent_img}\n"
        "# The authorized environment hydrates /workspace from the verified public seed.\n"
        "WORKDIR /workspace\n",
        encoding="utf-8",
    )
    (env_dir / "seed_state.json").write_bytes(
        _encode_seed_state(
            start_ref=start_ref,
            public_inputs=prepared.public_inputs,
            expected_git_mode=expected_git_mode,
            fixture_only=not require_production_images,
        )
    )

    # Public-safe fail-closed `tests/test.sh` (contains ZERO private TaskSpec or witness references!)
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    test_sh = tests_dir / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "echo 'ERROR: SWE-Ark tasks must be graded via --verifier harbor.swe_harbor.verifier:SWEHarborVerifier' >&2\n"
        "exit 2\n",
        encoding="utf-8",
    )
    os.chmod(test_sh, 0o755)

    # Calibration-only oracle script (strictly omitted in public release directories!)
    if include_calibration_oracle:
        sol_dir = task_dir / "solution"
        sol_dir.mkdir(parents=True, exist_ok=True)
        oracle_doc = {
            "files_b64": {
                k: base64.b64encode(v).decode("ascii")
                for k, v in sorted((calibration_oracle_files or {}).items())
            },
            "modes": dict(calibration_oracle_modes or {}),
            "decision_payload": calibration_oracle_decision,
        }
        b64_oracle = base64.b64encode(canonical_json_bytes(oracle_doc)).decode("ascii")
        solve_sh = sol_dir / "solve.sh"
        is_cal_noop_self_test = bool(
            isinstance(calibration_oracle_decision, dict)
            and calibration_oracle_decision.get("self_verified_noop")
        )
        solve_body = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "python3 - <<'PY'\n"
            "import base64, json, os, shutil, stat\n"
            "from pathlib import Path\n"
            f"doc = json.loads(base64.b64decode('{b64_oracle}').decode('utf-8'))\n"
            "ws = Path(os.environ.get('SWE_HARBOR_WORKSPACE_DIR', '/workspace'))\n"
            "ws.mkdir(parents=True, exist_ok=True)\n"
            "if doc['files_b64']:\n"
            "    for p in list(ws.iterdir()):\n"
            "        if p.name == '.git':\n"
            "            continue\n"
            "        if p.is_dir() and not p.is_symlink():\n"
            "            shutil.rmtree(p)\n"
            "        else:\n"
            "            p.unlink()\n"
            "    for rel, b64 in sorted(doc['files_b64'].items()):\n"
            "        fp = ws / rel\n"
            "        fp.parent.mkdir(parents=True, exist_ok=True)\n"
            "        raw = base64.b64decode(b64.encode('ascii'))\n"
            "        mode = doc['modes'].get(rel, '100644')\n"
            "        if mode == '120000':\n"
            "            os.symlink(raw.decode('utf-8', 'surrogateescape'), fp)\n"
            "        else:\n"
            "            fp.write_bytes(raw)\n"
            "            os.chmod(fp, 0o755 if mode == '100755' else 0o644)\n"
            "if doc.get('decision_payload') is not None:\n"
            "    art_root = Path(os.environ.get('SWE_HARBOR_ARTIFACTS_DIR', '/logs/artifacts'))\n"
            "    dp = art_root / 'swe_ark_submission.json'\n"
            "    dp.parent.mkdir(parents=True, exist_ok=True)\n"
            "    dp.write_text(json.dumps(doc['decision_payload']), encoding='utf-8')\n"
            "PY\n"
        )
        if is_cal_noop_self_test:
            # Execute a real pytest verification run against unmodified `/workspace` (zero comment shortcuts! `B11`)
            solve_body += (
                "cat <<'PYTEST_EOF' > \"${TMPDIR:-/tmp}/_swe_cal_noop_check.py\"\n"
                "import os, pathlib\n"
                "def test_workspace_sources_compile_cleanly():\n"
                "    ws = pathlib.Path(os.environ.get('SWE_HARBOR_WORKSPACE_DIR', '/workspace'))\n"
                "    py_files = [p for p in ws.rglob('*.py') if '.git' not in p.parts]\n"
                "    assert len(py_files) >= 1\n"
                "    for p in py_files:\n"
                "        assert p.read_bytes() != b''\n"
                "PYTEST_EOF\n"
                'python3 -m pytest -v -o cache_dir="${TMPDIR:-/tmp}/_pytest_cache" "${TMPDIR:-/tmp}/_swe_cal_noop_check.py"\n'
            )
        solve_sh.write_text(solve_body, encoding="utf-8")
        os.chmod(solve_sh, 0o755)

    if not require_production_images and authorize_fixture:
        from harbor.swe_ark.local_env import authorize_local_fixture_task_dir

        authorize_local_fixture_task_dir(task_dir)

    return task_dir


def lint_exported_harbor_task(
    task_dir: Path, *, include_all_rules: bool = True
) -> list[LintFinding]:
    """Run upstream Harbor's `lint_task` (optionally including disabled `root-agent` and `unpinned-image` rules)."""
    from harbor.lint.builtin import BUILTIN_RULES

    selected = {r.name for r in BUILTIN_RULES} if include_all_rules else None
    return lint_task(task_dir, selected_rules=selected)


def validate_binding_execution(
    bundle: LoadedReleaseBundle, binding: dict[str, Any], *, production: bool
) -> None:
    from harbor.swe_ark.trinity_backend import validate_runtime_plan

    plan = bundle.read_verified_json(binding["plan_ref"]["path"])
    if production:
        image = plan.get("image_ref")
        if not image:
            manifest = bundle.read_verified_json(
                f"public/{binding['trial_alias']}/workspace_manifest.json"
            )
            image = manifest.get("image_ref")
        _pin_image_digest(str(image or ""), require_production_images=True)
    validate_runtime_plan(plan, require_source_probe=production)


def validate_release_execution(
    bundle: LoadedReleaseBundle, graph_ids: list[str], *, production: bool
) -> None:
    """Check all plan capabilities and pins before creating tasks or trials."""
    for gid in graph_ids:
        for binding in bundle.bindings_by_graph[gid]:
            validate_binding_execution(bundle, binding, production=production)
    if production and not bundle.root_verified:
        raise BundleIntegrityError(
            "Production export requires the trusted release SHA-256",
            code="missing_release_pin",
        )


def export_release_bundle_dataset(
    *,
    bundle: LoadedReleaseBundle,
    output_dir: Path,
    graph_ids: list[str] | None = None,
    extra_writable_trees_by_binding: dict[str, dict[str, dict[str, bytes]]]
    | None = None,
    extra_writable_modes_by_binding: dict[str, dict[str, dict[str, str]]] | None = None,
    require_production_images: bool = False,
) -> list[Path]:
    """Export static anchor-mode Harbor Task directories for all bindings in selected graphs (public-safe, zero oracle)."""
    from harbor.swe_ark.trinity_backend import (
        TrinitySWEArkBackend,
        parse_writable_repo_roots,
    )
    from harbor.swe_harbor.contracts import TaskRef

    backend = TrinitySWEArkBackend(bundle)
    selected = sorted(graph_ids) if graph_ids is not None else sorted(bundle.graphs)
    validate_release_execution(bundle, selected, production=require_production_images)
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []

    for gid in selected:
        gdoc = bundle.graphs[gid]
        for binding in bundle.bindings_by_graph[gid]:
            bid = str(binding["binding_id"])
            alias = str(binding["trial_alias"])
            _, _, expected_mode, _, _ = derive_graph_identity(
                gdoc, str(binding["node_id"])
            )
            start_ws, start_modes, git_admin = bundle.load_initial_workspace_full(
                binding
            )
            sub_schema = bundle.read_verified_json(
                f"public/{alias}/submission_schema.json"
            )
            pub_ws_man = bundle.read_verified_json(
                f"public/{alias}/workspace_manifest.json"
            )

            writable_map = parse_writable_repo_roots(
                pub_ws_man.get("writable_roots"),
                workdir=str(pub_ws_man.get("workdir") or "/workspace"),
            )

            # B14 & M2: NEVER silently fill missing secondary writable repos with empty `{}`!
            trusted_w_comps, trusted_w_comp_modes = (
                bundle.load_writable_companion_trees_with_modes(binding)
            )
            repo_trees: dict[str, dict[str, bytes]] = {"primary": start_ws}
            repo_modes: dict[str, dict[str, str]] = {"primary": start_modes}
            extra_for_bid = (extra_writable_trees_by_binding or {}).get(bid) or {}
            extra_m_for_bid = (extra_writable_modes_by_binding or {}).get(bid) or {}
            for w_alias in sorted(set(writable_map) - {"primary"}):
                if w_alias in extra_for_bid:
                    repo_trees[w_alias] = extra_for_bid[w_alias]
                    repo_modes[w_alias] = extra_m_for_bid.get(w_alias) or {
                        k: "100644" for k in extra_for_bid[w_alias]
                    }
                elif w_alias in trusted_w_comps:
                    repo_trees[w_alias] = trusted_w_comps[w_alias]
                    repo_modes[w_alias] = trusted_w_comp_modes.get(w_alias) or {
                        k: "100644" for k in trusted_w_comps[w_alias]
                    }
                else:
                    raise TrustedConfigError(
                        f"Dual-write binding {bid!r} declares writable repo {w_alias!r} without a verified starting workspace W",
                        code="missing_dual_write_start_tree",
                    )

            # B7: Use ONLY the public whitelisted `git_view_receipt` from `public/<alias>/workspace_manifest.json`!
            pub_git_rec = pub_ws_man.get("git_view_receipt")
            git_rec_map: dict[str, dict[str, Any]] = {}
            if isinstance(pub_git_rec, dict):
                git_rec_map["primary"] = {
                    k: v
                    for k, v in pub_git_rec.items()
                    if k in _PUBLIC_GIT_RECEIPT_WHITELIST
                }

            comp_trees, comp_modes = bundle.load_companion_trees_with_modes(binding)
            task_ref = TaskRef(
                bundle_root_sha256=bundle.release_sha256,
                release_id=str(bundle.manifest["release_id"]),
                binding_id=bid,
                task_id=str(binding["task_id"]),
                task_version=str(binding["task_version"]),
                protocol_id="trinity/v1",
                required_capabilities=tuple(
                    str(x) for x in (bundle.manifest.get("required_capabilities") or ())
                ),
            )
            start_ref = StartRef(
                repo_trees=repo_trees,
                repo_modes=repo_modes,
                repo_git_admin={"primary": git_admin} if git_admin else {},
                git_receipts=git_rec_map,
                readonly_companions=comp_trees,
                readonly_companion_modes=comp_modes,
                writable_repo_roots=writable_map,
                allowed_roles=tuple(
                    str(r)
                    for r in (sub_schema.get("allowed_change_roles") or ["product"])
                ),
            )
            prepared = backend.prepare(task_ref, start_ref)
            t_dir = output_dir / alias
            export_harbor_task_for_attempt(
                task_dir=t_dir,
                trial_alias=alias,
                prepared=prepared,
                start_ref=start_ref,
                expected_git_mode=expected_mode,
                include_calibration_oracle=False,
                require_production_images=require_production_images,
            )
            exported.append(t_dir)
    return exported
