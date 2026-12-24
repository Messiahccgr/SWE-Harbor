"""Mandatory pre-regrade guard and immutability snapshot check (`evalcraft-design.md` §6.3 & Codex §5, B9).

Enforces:
1. Source trial lookup by name is verified against recorded `trial_uuid`, `task_name`, `task_checksum`,
   `effective_task_digest`, `bundle_root_sha256`, `result.json`, `artifacts/manifest.json`,
   control-plane `swe_harbor_frozen_manifest.json`, per-file byte digests, decision payload, and exclusion rules.
2. Dual-fingerprint rule:
   - `answer_fingerprint` MUST match identically (recomputed from the actual target `task_dir` bytes,
     `task.toml` version/timeout/user/network/artifacts, `instruction.md`, `seed_state.json`, and
     `extra_instructions`; if ANY visible or runtime answering condition changed, regrade is rejected!).
   - `grader_fingerprint` MAY stay identical (reproducibility replay) or change (new verifier version/criteria,
     stored under a new versioned verdict slot without overwriting the source verdict, without restarting the
     agent or advancing the graph again).
3. Source trial directory digest is verified BEFORE and AFTER `RegradeTrial` runs to guarantee immutability
   across the entire copy & verification window.
"""

from __future__ import annotations

import json
import os
import stat
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harbor.models.trial.result import TrialResult
from harbor.swe_harbor.contracts import (
    FrozenSubmissionManifest,
    SubmissionRef,
    canonical_sha256,
    sha256_bytes,
)
from harbor.swe_harbor.errors import ArtifactTransferError, RegradeGuardError
from harbor.swe_harbor.manifest import reconcile_hop1_on_host
from harbor.swe_harbor.registry import RegisteredAttemptRecord, TrustedControlStore


@dataclass(frozen=True)
class RegradeValidationReport:
    source_attempt_id: str
    source_trial_uuid: str
    source_trial_dir: Path
    source_tree_digest: str
    frozen_manifest: FrozenSubmissionManifest
    verified_submission: SubmissionRef
    source_answer_fingerprint: str
    source_grader_fingerprint: str
    target_grader_fingerprint: str
    grader_changed: bool


def compute_effective_task_dir_digest(
    task_dir: Path,
    *,
    extra_instructions: tuple[str, ...] = (),
    agent_timeout_override_sec: float | None = None,
) -> dict[str, Any]:
    """Inspect a physical Harbor `task_dir` and return canonical answering-condition attributes + digest (`B9`)."""
    if not task_dir.is_dir() or task_dir.is_symlink():
        raise RegradeGuardError(
            f"Target task_dir is missing or symlink: {task_dir}",
            code="invalid_target_task_dir",
        )
    toml_p = task_dir / "task.toml"
    instr_p = task_dir / "instruction.md"
    if (
        not toml_p.is_file()
        or toml_p.is_symlink()
        or not instr_p.is_file()
        or instr_p.is_symlink()
    ):
        raise RegradeGuardError(
            f"Target task_dir missing task.toml or instruction.md: {task_dir}",
            code="invalid_target_task_dir",
        )
    try:
        toml_doc = tomllib.loads(toml_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RegradeGuardError(
            f"Malformed task.toml in {task_dir}: {exc}",
            code="invalid_target_task_toml",
        ) from exc

    instr_bytes = instr_p.read_bytes()
    env_root = task_dir / "environment"
    seed_p = env_root / "seed_state.json"
    seed_sha = (
        sha256_bytes(seed_p.read_bytes())
        if (seed_p.is_file() and not seed_p.is_symlink())
        else ""
    )
    dockerfile_p = env_root / "Dockerfile"
    dockerfile_sha = (
        sha256_bytes(dockerfile_p.read_bytes())
        if (dockerfile_p.is_file() and not dockerfile_p.is_symlink())
        else ""
    )

    def _scan_dir_entries_with_modes(dir_root: Path) -> dict[str, list[str]]:
        entries: dict[str, list[str]] = {}
        if not dir_root.is_dir() or dir_root.is_symlink():
            return entries
        for folder, dirs, fnames in os.walk(dir_root, followlinks=False):
            dirs.sort()
            parent = Path(folder)
            for d in list(dirs):
                dp = parent / d
                if dp.is_symlink():
                    rel_d = dp.relative_to(dir_root).as_posix()
                    entries[rel_d] = [
                        sha256_bytes(
                            os.readlink(dp).encode("utf-8", "surrogateescape")
                        ),
                        "120000",
                    ]
                    dirs.remove(d)
            for fn in sorted(fnames):
                fp = parent / fn
                rel = fp.relative_to(dir_root).as_posix()
                st = fp.lstat()
                if stat.S_ISLNK(st.st_mode):
                    entries[rel] = [
                        sha256_bytes(
                            os.readlink(fp).encode("utf-8", "surrogateescape")
                        ),
                        "120000",
                    ]
                elif stat.S_ISREG(st.st_mode):
                    mode_s = "100755" if (st.st_mode & 0o111) else "100644"
                    entries[rel] = [sha256_bytes(fp.read_bytes()), mode_s]
        return entries

    visible_env_files = _scan_dir_entries_with_modes(env_root)
    verifier_tests_files = _scan_dir_entries_with_modes(task_dir / "tests")

    def _hash_env_map(raw_map: Any) -> dict[str, str]:
        if not isinstance(raw_map, dict):
            return {}
        return {
            str(k): sha256_bytes(str(v).encode("utf-8"))
            for k, v in sorted(raw_map.items(), key=lambda kv: str(kv[0]))
        }

    # Parse via upstream `TaskConfig` and `resolve_verifier_environment_definition` so fallback/missing images are caught (`B9`, `R14`)
    parsed_cfg_projection: dict[str, Any] = {}
    parsed_verifier_projection: dict[str, Any] = {}
    resolved_ver_mode_str = ""
    resolved_ver_img_str = ""
    resolved_ver_net_str = ""
    resolved_ver_bundled_tests = False
    try:
        from harbor.models.task.config import TaskConfig
        from harbor.models.task.paths import TaskPaths
        from harbor.models.task.verifier_mode import (
            resolve_task_verifier_mode,
            resolve_verifier_environment_definition,
        )

        parsed_tc = TaskConfig.model_validate_toml(toml_p.read_text(encoding="utf-8"))
        res_mode = resolve_task_verifier_mode(parsed_tc)
        resolved_ver_mode_str = str(getattr(res_mode, "value", res_mode) or "")
        res_def = resolve_verifier_environment_definition(
            parsed_tc, TaskPaths(task_dir), validate_inputs=False
        )
        if res_def is not None:
            resolved_ver_img_str = str(res_def.config.docker_image or "")
            raw_r_net = getattr(res_def.config, "network_mode", None)
            resolved_ver_net_str = str(getattr(raw_r_net, "value", raw_r_net) or "")
            resolved_ver_bundled_tests = bool(res_def.bundled_tests)
        parsed_dump = parsed_tc.model_dump(mode="json")
        raw_ver_dump = parsed_dump.pop("verifier", None)
        if isinstance(raw_ver_dump, dict):
            raw_ver_dump["env"] = _hash_env_map(raw_ver_dump.get("env"))
            if isinstance(raw_ver_dump.get("environment"), dict):
                raw_ver_dump["environment"]["env"] = _hash_env_map(
                    raw_ver_dump["environment"].get("env")
                )
            parsed_verifier_projection = raw_ver_dump
        if isinstance(parsed_dump.get("environment"), dict):
            parsed_dump["environment"]["env"] = _hash_env_map(
                parsed_dump["environment"].get("env")
            )
        if isinstance(parsed_dump.get("agent"), dict):
            parsed_dump["agent"]["env"] = _hash_env_map(parsed_dump["agent"].get("env"))
        parsed_cfg_projection = parsed_dump
    except Exception:  # noqa: BLE001
        parsed_cfg_projection = {}
        parsed_verifier_projection = {}

    task_sec = toml_doc.get("task") or {}
    agent_sec = dict(toml_doc.get("agent") or {})
    env_sec = dict(toml_doc.get("environment") or {})
    ver_sec = dict(toml_doc.get("verifier") or {})
    ver_env_sec = dict(ver_sec.get("environment") or {})
    artifacts_sec = toml_doc.get("artifacts") or []
    eff_timeout = (
        float(agent_timeout_override_sec)
        if agent_timeout_override_sec is not None
        else float(agent_sec.get("timeout_sec") or 600.0)
    )
    raw_agent_other = {
        k: v for k, v in sorted(agent_sec.items()) if k not in {"env", "timeout_sec"}
    }
    raw_env_other = {k: v for k, v in sorted(env_sec.items()) if k != "env"}
    verifier_projection = {
        "verifier_environment_mode": str(ver_sec.get("environment_mode") or ""),
        "resolved_verifier_mode": resolved_ver_mode_str,
        "verifier_timeout_sec": float(ver_sec.get("timeout_sec") or 1800.0),
        "verifier_env_commitments": _hash_env_map(ver_sec.get("env")),
        "verifier_docker_image": str(ver_env_sec.get("docker_image") or ""),
        "resolved_verifier_docker_image": resolved_ver_img_str,
        "resolved_verifier_bundled_tests": resolved_ver_bundled_tests,
        "verifier_network_mode": str(ver_env_sec.get("network_mode") or ""),
        "resolved_verifier_network_mode": resolved_ver_net_str,
        "verifier_env_sub_commitments": _hash_env_map(ver_env_sec.get("env")),
        "parsed_verifier_config": parsed_verifier_projection,
        "verifier_tests_files": verifier_tests_files,
    }
    ver_phase_net = str(ver_sec.get("network_mode") or "")
    ver_phase_hosts = sorted(str(x) for x in (ver_sec.get("allowed_hosts") or []))
    ver_env_hosts = sorted(str(x) for x in (ver_env_sec.get("allowed_hosts") or []))
    if ver_phase_net:
        verifier_projection["verifier_phase_network_mode"] = ver_phase_net
    if ver_phase_hosts:
        verifier_projection["verifier_phase_allowed_hosts"] = ver_phase_hosts
    if ver_env_hosts:
        verifier_projection["verifier_env_allowed_hosts"] = ver_env_hosts
    answering_projection = {
        "top_version": str(toml_doc.get("version") or ""),
        "task_name": str(task_sec.get("name") or ""),
        "task_version_toml": str(task_sec.get("version") or ""),
        "instruction_sha256": sha256_bytes(instr_bytes),
        "agent_user": str(agent_sec.get("user") or "agent"),
        "agent_timeout_sec": eff_timeout,
        "agent_env_commitments": _hash_env_map(agent_sec.get("env")),
        "agent_other_config": raw_agent_other,
        "environment_docker_image": str(env_sec.get("docker_image") or ""),
        "environment_workdir": str(env_sec.get("workdir") or "/workspace"),
        "environment_network_mode": str(env_sec.get("network_mode") or ""),
        "environment_allow_internet": env_sec.get("allow_internet"),
        "environment_allowed_hosts": sorted(
            str(x) for x in (env_sec.get("allowed_hosts") or [])
        ),
        "environment_env_commitments": _hash_env_map(env_sec.get("env")),
        "environment_other_config": raw_env_other,
        "parsed_answering_config": parsed_cfg_projection,
        "artifacts": artifacts_sec,
        "seed_state_sha256": seed_sha,
        "dockerfile_sha256": dockerfile_sha,
        "visible_environment_files": visible_env_files,
        "extra_instructions": list(extra_instructions),
    }
    return {
        **answering_projection,
        **verifier_projection,
        "effective_task_digest": canonical_sha256(answering_projection),
        "effective_verifier_digest": canonical_sha256(verifier_projection),
    }


def validate_task_dir_verifier_policy(
    eff_info: dict[str, Any],
    *,
    expected_verifier_image_ref: str | None = None,
) -> None:
    """Enforce explicit `separate` verifier mode, offline network mode, and pinned verifier image (`R14`)."""
    raw_v_mode = str(eff_info.get("verifier_environment_mode") or "")
    res_v_mode = str(eff_info.get("resolved_verifier_mode") or "")
    if raw_v_mode != "separate" or res_v_mode != "separate":
        raise RegradeGuardError(
            f"Target task.toml requires explicit verifier.environment_mode='separate' (raw={raw_v_mode!r}, resolved={res_v_mode!r})",
            code="untrusted_verifier_environment_drift",
        )
    v_net = str(eff_info.get("verifier_network_mode") or "")
    res_v_net = str(eff_info.get("resolved_verifier_network_mode") or "")
    v_phase_net = str(eff_info.get("verifier_phase_network_mode") or "")
    v_phase_hosts = list(eff_info.get("verifier_phase_allowed_hosts") or ())
    v_env_hosts = list(eff_info.get("verifier_env_allowed_hosts") or ())
    if (
        v_net not in {"no-network", "none"}
        or res_v_net not in {"no-network", "none"}
        or (v_phase_net and v_phase_net not in {"no-network", "none"})
        or v_phase_hosts
        or v_env_hosts
    ):
        raise RegradeGuardError(
            f"Target task.toml requires explicit offline verifier.environment.network_mode='no-network' with no verifier allowlist "
            f"(raw={v_net!r}, resolved={res_v_net!r}, phase={v_phase_net!r}, hosts={v_phase_hosts or v_env_hosts!r})",
            code="untrusted_verifier_environment_drift",
        )
    v_img = str(eff_info.get("verifier_docker_image") or "")
    res_v_img = str(eff_info.get("resolved_verifier_docker_image") or "")
    res_bundled = bool(eff_info.get("resolved_verifier_bundled_tests"))
    if (
        not v_img
        or not res_v_img
        or not res_bundled
        or (
            expected_verifier_image_ref is not None
            and expected_verifier_image_ref != ""
            and (
                v_img != expected_verifier_image_ref
                or res_v_img != expected_verifier_image_ref
            )
        )
    ):
        raise RegradeGuardError(
            f"Target task.toml verifier.environment.docker_image (raw={v_img!r}, resolved={res_v_img!r}, bundled={res_bundled}) "
            f"missing, fell back to agent image, or disagrees with trusted backend {expected_verifier_image_ref!r}",
            code="untrusted_verifier_environment_drift",
        )


def compute_directory_immutability_digest(root: Path) -> str:
    """Compute a deterministic metadata + content SHA-256 over every entry in a source trial directory."""
    if not root.is_dir() or root.is_symlink():
        raise RegradeGuardError(
            f"Source trial path is missing or symlink: {root}",
            code="invalid_source_trial_dir",
        )
    records: list[list[str]] = []
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs.sort()
        parent = Path(folder)
        for d in list(dirs):
            dp = parent / d
            if dp.is_symlink():
                rel_d = dp.relative_to(root).as_posix()
                records.append(
                    [
                        rel_d,
                        "symlink",
                        sha256_bytes(
                            os.readlink(dp).encode("utf-8", "surrogateescape")
                        ),
                    ]
                )
                dirs.remove(d)
        for fn in sorted(names):
            fp = parent / fn
            rel = fp.relative_to(root).as_posix()
            st = fp.lstat()
            if stat.S_ISLNK(st.st_mode):
                records.append(
                    [
                        rel,
                        "symlink",
                        sha256_bytes(
                            os.readlink(fp).encode("utf-8", "surrogateescape")
                        ),
                    ]
                )
            elif stat.S_ISREG(st.st_mode):
                mode_tag = "0755" if (st.st_mode & 0o111) else "0644"
                records.append([rel, f"file:{mode_tag}", sha256_bytes(fp.read_bytes())])
            else:
                raise RegradeGuardError(
                    f"Special file inside source trial dir: {fp}",
                    code="invalid_source_trial_entry",
                )
    return canonical_sha256(records)


def validate_regrade_source(
    *,
    store: TrustedControlStore,
    source_attempt_id: str,
    source_trial_dir: Path,
    expected_task_name: str,
    expected_bundle_root_sha256: str,
    expected_answer_fingerprint: str,
    target_grader_fingerprint: str,
    expected_task_id: str | None = None,
    expected_task_version: str | None = None,
    expected_verifier_image_ref: str | None = None,
    target_task_dir: Path | None = None,
    extra_instructions: tuple[str, ...] = (),
    agent_timeout_override_sec: float | None = None,
) -> RegradeValidationReport:
    """Validate source trial identity, actual target `task_dir` bytes, dual fingerprints, and manifests BEFORE `Trial.create`."""
    adir = store.attempt_dir(source_attempt_id)
    reg_path = adir / "attempt_registration.json"
    frozen_path = adir / "swe_harbor_frozen_manifest.json"
    receipt_path = adir / "freeze_receipt.json"
    if (
        not reg_path.is_file()
        or not frozen_path.is_file()
        or not receipt_path.is_file()
    ):
        raise RegradeGuardError(
            f"Missing trusted control-plane registration or freeze receipt for {source_attempt_id!r}",
            code="missing_trusted_source_records",
        )

    reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    reg_doc.setdefault("attempt_token", "")
    reg = RegisteredAttemptRecord.model_validate(reg_doc)
    if reg.attempt_id != source_attempt_id:
        raise RegradeGuardError(
            "Source attempt_registration.json attempt_id mismatch",
            code="source_attempt_id_mismatch",
        )

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "ok" or receipt.get("attempt_id") != source_attempt_id:
        raise RegradeGuardError(
            f"Source attempt {source_attempt_id!r} does not have a valid freeze receipt",
            code="unfrozen_source_attempt",
        )

    if reg.task_name != expected_task_name:
        raise RegradeGuardError(
            f"Source attempt task_name {reg.task_name!r} != target {expected_task_name!r}",
            code="regrade_task_name_mismatch",
        )
    if expected_task_id is not None and reg.task_id and reg.task_id != expected_task_id:
        raise RegradeGuardError(
            f"Source attempt task_id {reg.task_id!r} != target {expected_task_id!r}",
            code="regrade_task_identity_mismatch",
        )
    if (
        expected_task_version is not None
        and reg.task_version
        and reg.task_version != expected_task_version
    ):
        raise RegradeGuardError(
            f"Source attempt task_version {reg.task_version!r} != target {expected_task_version!r}",
            code="regrade_task_identity_mismatch",
        )

    # B9: Verify actual target `task_dir` bytes (instruction, task.toml version, agent timeout, seed_state, artifacts)
    if target_task_dir is not None:
        eff_info = compute_effective_task_dir_digest(
            target_task_dir,
            extra_instructions=extra_instructions,
            agent_timeout_override_sec=agent_timeout_override_sec,
        )
        if eff_info["task_name"] != expected_task_name:
            raise RegradeGuardError(
                f"Target task.toml name {eff_info['task_name']!r} != {expected_task_name!r}",
                code="regrade_task_name_mismatch",
            )
        if (
            reg.effective_task_digest
            and eff_info["effective_task_digest"] != reg.effective_task_digest
        ):
            raise RegradeGuardError(
                "Target task_dir answering conditions (instruction.md, version, timeout, env, file modes, or seed_state) differ from source trial; re-answering required",
                code="answer_fingerprint_changed",
            )
        validate_task_dir_verifier_policy(
            eff_info,
            expected_verifier_image_ref=expected_verifier_image_ref,
        )

    # Dual-fingerprint rule (§6.3 & Codex §5 line 67)
    if reg.answer_fingerprint != expected_answer_fingerprint:
        raise RegradeGuardError(
            "answer_fingerprint changed (W, public statement/materials, timeout, or permissions differ); "
            "regrade forbidden — agent must re-answer",
            code="answer_fingerprint_changed",
        )
    if reg.bundle_root_sha256 and reg.bundle_root_sha256 != expected_bundle_root_sha256:
        raise RegradeGuardError(
            "Source attempt belongs to a different ReleaseBundle root digest",
            code="regrade_bundle_root_mismatch",
        )

    result_path = source_trial_dir / "result.json"
    if not result_path.is_file() or result_path.is_symlink():
        raise RegradeGuardError(
            f"Missing result.json in {source_trial_dir}",
            code="missing_source_result_json",
        )
    try:
        raw_res_doc = json.loads(result_path.read_text(encoding="utf-8"))
        trial_res = TrialResult.model_validate(raw_res_doc)
    except Exception as exc:
        raise RegradeGuardError(
            f"Malformed result.json in {source_trial_dir}: {exc}",
            code="corrupt_source_result_json",
        ) from exc

    if str(trial_res.id) != reg.trial_uuid:
        raise RegradeGuardError(
            f"Source trial UUID {trial_res.id} != control-plane registered UUID {reg.trial_uuid}",
            code="source_trial_uuid_mismatch",
        )
    if trial_res.task_name != expected_task_name:
        raise RegradeGuardError(
            f"Source result.json task_name {trial_res.task_name!r} != {expected_task_name!r}",
            code="regrade_task_name_mismatch",
        )
    res_task_checksum = str(raw_res_doc.get("task_checksum") or "")
    if reg.task_checksum and res_task_checksum != reg.task_checksum:
        raise RegradeGuardError(
            f"Source result.json task_checksum {res_task_checksum!r} != control-plane recorded {reg.task_checksum!r}",
            code="source_task_checksum_mismatch",
        )

    try:
        frozen = FrozenSubmissionManifest.model_validate_json(frozen_path.read_bytes())
    except Exception as exc:
        raise RegradeGuardError(
            f"Corrupt frozen manifest: {exc}", code="corrupt_frozen_manifest"
        ) from exc
    if (
        not frozen.verify_digest()
        or frozen.manifest_sha256 != receipt.get("manifest_sha256")
        or frozen.attempt_id != source_attempt_id
        or frozen.trial_key != reg.trial_key
        or frozen.protocol_id != reg.protocol_id
    ):
        raise RegradeGuardError(
            "Frozen manifest SHA-256 or attempt identity mismatch with freeze receipt",
            code="corrupt_frozen_manifest",
        )

    try:
        verified_sub = reconcile_hop1_on_host(
            artifacts_dir=source_trial_dir / "artifacts",
            frozen=frozen,
            expected_artifact_excludes=frozen.exclusion_rules,
            lock_readonly=True,
        )
    except ArtifactTransferError as exc:
        raise RegradeGuardError(
            f"Source trial artifacts failed integrity reconciliation ({exc.code}): {exc}",
            code=f"corrupt_source_artifacts_{exc.code}",
        ) from exc

    tree_digest = compute_directory_immutability_digest(source_trial_dir)
    return RegradeValidationReport(
        source_attempt_id=source_attempt_id,
        source_trial_uuid=str(trial_res.id),
        source_trial_dir=source_trial_dir,
        source_tree_digest=tree_digest,
        frozen_manifest=frozen,
        verified_submission=verified_sub,
        source_answer_fingerprint=reg.answer_fingerprint,
        source_grader_fingerprint=reg.grader_fingerprint,
        target_grader_fingerprint=target_grader_fingerprint,
        grader_changed=(reg.grader_fingerprint != target_grader_fingerprint),
    )


def assert_source_trial_unmodified(report: RegradeValidationReport) -> None:
    """Verify source trial directory remained 100% byte-for-byte immutable after regrade completed."""
    after = compute_directory_immutability_digest(report.source_trial_dir)
    if after != report.source_tree_digest:
        raise RegradeGuardError(
            f"Source trial directory {report.source_trial_dir} was mutated during regrade!",
            code="source_trial_mutated_during_regrade",
        )
