"""SWE-Ark 20-scenario grader facade & E2 continuous 3-way merger backed by `TrinitySWEArkBackend`.

Direct calls (`grade_trial_submission`), live Harbor `Trial.run()` (`SWEHarborVerifier`), and
`RegradeTrial` execute the exact same `TrinitySWEArkBackend.plan -> decide` pipeline (`evalcraft-design.md` §6.4,
Codex review B8, B11, B14).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from harbor.swe_ark.bundle import (
    LoadedReleaseBundle,
    sha256_bytes,
    validate_safe_bundle_relpath,
)
from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.grader.similarity import is_test_file
from harbor.swe_ark.models import AgentSubmission, GradeResult, TrialKey
from harbor.swe_ark.trinity_backend import (
    TrinitySWEArkBackend,
    parse_writable_repo_roots,
)
from harbor.swe_harbor.contracts import (
    AttemptContext,
    GroupObservation,
    StartRef,
    SubmissionRef,
    SWEVerdict,
    TaskRef,
    canonical_sha256,
    tree_and_mode_digest,
)
from harbor.swe_harbor.errors import SWEHarborError, TrustedConfigError
from harbor.swe_harbor.overlay import (
    OverlayPlanCorruptError,
    apply_unified_patch_to_tree_with_modes,
    assemble_verifier_overlay,
    three_way_merge_trees_with_modes,
)

TestStatus = Literal["pass", "fail", "skip", "error"]
VerifierTestExecutor = Callable[
    [dict[str, bytes], dict[str, Any]],
    tuple[dict[str, TestStatus], set[str], str | None],
]


def _canonical_tree_digest(tree: dict[str, bytes]) -> str:
    digs = {k: sha256_bytes(v) for k, v in sorted(tree.items())}
    return canonical_sha256(digs)


@dataclass(frozen=True)
class HandoffMergeOutcome:
    ok: bool
    merged_tree: dict[str, bytes]
    reason: str
    merged_modes: dict[str, str] = field(default_factory=dict)


def apply_e2_continuous_handoff(
    *,
    prev_submitted_product_tree: dict[str, bytes],
    handoff_plan: dict[str, Any],
    external_delta_diff: str | None,
    base_tree_override: dict[str, bytes] | None = None,
    next_anchor_workspace: dict[str, bytes] | None = None,
    prev_submitted_modes: dict[str, str] | None = None,
    base_modes_override: dict[str, str] | None = None,
    next_anchor_modes: dict[str, str] | None = None,
) -> HandoffMergeOutcome:
    """Explicit 3-way merge `(base=P, ours=clean_prev_agent_product, theirs=P⊕external_delta)` preserving `100644/100755/120000` modes (`B11`)."""
    if not handoff_plan.get("supported", False):
        return HandoffMergeOutcome(
            ok=False,
            merged_tree={},
            reason=f"handoff_unsupported:{handoff_plan.get('unsupported_reason')}",
        )
    clean_prev: dict[str, bytes] = {}
    clean_prev_modes: dict[str, str] = {}
    for k, v in prev_submitted_product_tree.items():
        if not is_test_file(k):
            nk = validate_safe_bundle_relpath(k, forbid_git=True)
            clean_prev[nk] = v
            clean_prev_modes[nk] = (
                (prev_submitted_modes or {}).get(k)
                or (prev_submitted_modes or {}).get(nk)
                or "100644"
            )

    visible_tests: dict[str, bytes] = {}
    visible_test_modes: dict[str, str] = {}
    for k, v in (next_anchor_workspace or {}).items():
        if is_test_file(k):
            nk = validate_safe_bundle_relpath(k, forbid_git=True)
            visible_tests[nk] = v
            visible_test_modes[nk] = (
                (next_anchor_modes or {}).get(k)
                or (next_anchor_modes or {}).get(nk)
                or "100644"
            )

    if base_tree_override is not None:
        expected_base_digest = handoff_plan.get("base_tree_digest")
        if (
            expected_base_digest
            and _canonical_tree_digest(base_tree_override) != expected_base_digest
        ):
            return HandoffMergeOutcome(
                ok=False, merged_tree={}, reason="handoff_base_digest_mismatch"
            )
        norm_base_modes = {
            k: (base_modes_override or {}).get(k, "100644") for k in base_tree_override
        }
        if external_delta_diff is None or not external_delta_diff.strip():
            return HandoffMergeOutcome(
                ok=True,
                merged_tree={**clean_prev, **visible_tests},
                merged_modes={**clean_prev_modes, **visible_test_modes},
                reason="inherited_clean_tree",
            )
        ok_p, theirs_tree, theirs_modes, p_reason = (
            apply_unified_patch_to_tree_with_modes(
                base_tree_override,
                external_delta_diff,
                base_modes=norm_base_modes,
            )
        )
        if not ok_p:
            return HandoffMergeOutcome(ok=False, merged_tree={}, reason=p_reason)
        ok_3w, merged_prod, merged_prod_modes, _ = three_way_merge_trees_with_modes(
            base_tree=base_tree_override,
            ours_tree=clean_prev,
            theirs_tree=theirs_tree,
            base_modes=norm_base_modes,
            ours_modes=clean_prev_modes,
            theirs_modes=theirs_modes,
        )
        if not ok_3w:
            return HandoffMergeOutcome(
                ok=False, merged_tree={}, reason="continuous_handoff_conflict"
            )
        return HandoffMergeOutcome(
            ok=True,
            merged_tree={**merged_prod, **visible_tests},
            merged_modes={**merged_prod_modes, **visible_test_modes},
            reason="merged_external_delta",
        )

    if external_delta_diff is None or not external_delta_diff.strip():
        return HandoffMergeOutcome(
            ok=True,
            merged_tree={**clean_prev, **visible_tests},
            merged_modes={**clean_prev_modes, **visible_test_modes},
            reason="inherited_clean_tree",
        )

    ok_apply, merged_prod, merged_prod_modes, _ = (
        apply_unified_patch_to_tree_with_modes(
            clean_prev,
            external_delta_diff,
            base_modes=clean_prev_modes,
        )
    )
    if not ok_apply:
        return HandoffMergeOutcome(
            ok=False, merged_tree={}, reason="continuous_handoff_conflict"
        )
    return HandoffMergeOutcome(
        ok=True,
        merged_tree={**merged_prod, **visible_tests},
        merged_modes={**merged_prod_modes, **visible_test_modes},
        reason="merged_external_delta",
    )


def _apply_overlay_in_memory(
    submitted_files: dict[str, bytes],
    overlay_plan: dict[str, Any],
    *,
    bundle: LoadedReleaseBundle | None = None,
) -> tuple[
    Literal["applied", "tampered", "inconclusive_overlay_conflict"],
    str,
    dict[str, bytes],
]:
    """Backwards-compatible wrapper around `swe_harbor.overlay.assemble_verifier_overlay` raising `BundleIntegrityError`."""
    try:
        res = assemble_verifier_overlay(
            submitted_files,
            overlay_plan,
            payload_reader=(bundle.read_verified_bytes if bundle is not None else None),
        )
    except OverlayPlanCorruptError as exc:
        raise BundleIntegrityError(str(exc), code=exc.code) from exc
    except SWEHarborError as exc:
        raise BundleIntegrityError(str(exc), code=exc.code) from exc
    return res.status, res.reason, res.assembled_files


def verdict_to_grade_result(
    *,
    verdict: SWEVerdict,
    trial_key: TrialKey,
    binding: dict[str, Any],
    scenario: str,
) -> GradeResult:
    if verdict.outcome == "resolved":
        res_val: Literal[0, 1] | None = 1
    elif verdict.outcome == "unresolved":
        res_val = 0
    else:
        res_val = None
    return GradeResult(
        trial_key=trial_key.as_str(),
        graph_id=str(binding["graph_id"]),
        scenario=scenario,
        binding_id=str(binding["binding_id"]),
        node_key=str(binding["node_key"]),
        mode=trial_key.mode,
        resolved=res_val,
        reason=verdict.reason,
        checks=verdict.checks,
        counts=verdict.counts,
        metrics=verdict.submetrics,
    )


def grade_trial_submission(
    *,
    bundle: LoadedReleaseBundle,
    trial_key: TrialKey,
    binding: dict[str, Any],
    actual_start_workspace: dict[str, bytes],
    submission: AgentSubmission,
    test_executor: VerifierTestExecutor,
    active_handoff_plan: dict[str, Any] | None = None,
    actual_start_modes: dict[str, str] | None = None,
    handoff_receipt_sha256: str = "",
    extra_writable_start_trees: dict[str, dict[str, bytes]] | None = None,
    extra_writable_start_modes: dict[str, dict[str, str]] | None = None,
) -> GradeResult:
    """Directly score a sealed submission through `TrinitySWEArkBackend.plan -> decide` (bit-identical to `Trial.run`)."""
    bid = str(binding["binding_id"])
    gid = str(binding["graph_id"])
    scenario = str(bundle.graphs[gid]["scenario"])
    runtime_plan = bundle.read_verified_json(binding["plan_ref"]["path"])
    sub_schema = bundle.read_verified_json(
        f"public/{binding['trial_alias']}/submission_schema.json"
    )
    pub_ws_man = bundle.read_verified_json(
        f"public/{binding['trial_alias']}/workspace_manifest.json"
    )

    backend = TrinitySWEArkBackend(bundle)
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
    writable_map = parse_writable_repo_roots(
        pub_ws_man.get("writable_roots"),
        workdir=str(pub_ws_man.get("workdir") or "/workspace"),
    )

    _, bundle_modes = bundle.load_initial_workspace_with_modes(binding)
    trusted_w_comps, trusted_w_comp_modes = (
        bundle.load_writable_companion_trees_with_modes(binding)
    )
    repo_trees: dict[str, dict[str, bytes]] = {"primary": actual_start_workspace}
    repo_modes: dict[str, dict[str, str]] = {
        "primary": {
            k: (actual_start_modes or {}).get(k, bundle_modes.get(k, "100644"))
            for k in actual_start_workspace
        }
    }
    # B14 & M2: Never silently fill missing secondary writable repos with empty `{}`!
    for w_alias in sorted(set(writable_map) - {"primary"}):
        if (
            extra_writable_start_trees is not None
            and w_alias in extra_writable_start_trees
        ):
            repo_trees[w_alias] = extra_writable_start_trees[w_alias]
            repo_modes[w_alias] = (extra_writable_start_modes or {}).get(w_alias) or {
                k: "100644" for k in extra_writable_start_trees[w_alias]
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

    comp_trees, comp_modes = bundle.load_companion_trees_with_modes(binding)
    eff_ho_plan: dict[str, Any] | None = None
    eff_ho_receipt = handoff_receipt_sha256
    if active_handoff_plan is not None:
        anchor_ws, anchor_modes_raw = bundle.load_initial_workspace_with_modes(binding)
        anchor_modes = {k: anchor_modes_raw.get(k, "100644") for k in anchor_ws}
        anchor_dig = tree_and_mode_digest(anchor_ws, anchor_modes)
        merged_dig = tree_and_mode_digest(actual_start_workspace, repo_modes["primary"])
        prev_bid = str(
            active_handoff_plan.get("from_binding_id")
            or active_handoff_plan.get("prev_binding_id")
            or ""
        )
        frozen_ho_rel = f"verifier/handoffs/{prev_bid}/{bid}/plan.json"
        try:
            frozen_ho_doc = bundle.read_verified_json(frozen_ho_rel)
        except BundleIntegrityError:
            frozen_ho_doc = dict(active_handoff_plan)
        frozen_ho_sha = canonical_sha256(frozen_ho_doc)
        prev_sub_dig = str(
            active_handoff_plan.get("prev_submitted_digest") or merged_dig
        )
        eff_ho_plan = {
            **active_handoff_plan,
            "prev_binding_id": prev_bid,
            "binding_id": bid,
            "handoff_plan_sha256": frozen_ho_sha,
            "prev_submitted_digest": prev_sub_dig,
            "anchor_start_digest": anchor_dig,
            "merged_start_digest": merged_dig,
            "git_admin_digest": tree_and_mode_digest({}, {}),
        }
        if not eff_ho_receipt:
            eff_ho_receipt = canonical_sha256(
                {
                    "prev_bid": prev_bid,
                    "bid": bid,
                    "handoff_plan_sha256": frozen_ho_sha,
                    "prev_submitted_digest": prev_sub_dig,
                    "anchor_digest": anchor_dig,
                    "merged_digest": merged_dig,
                    "git_digest": tree_and_mode_digest({}, {}),
                }
            )
    start_ref = StartRef(
        repo_trees=repo_trees,
        repo_modes=repo_modes,
        readonly_companions=comp_trees,
        readonly_companion_modes=comp_modes,
        writable_repo_roots=writable_map or {"primary": "/workspace"},
        allowed_roles=tuple(
            str(r) for r in (sub_schema.get("allowed_change_roles") or ["product"])
        ),
        active_handoff_plan=eff_ho_plan,
        handoff_receipt_sha256=eff_ho_receipt,
    )
    prepared = backend.prepare(task_ref, start_ref)
    attempt = AttemptContext(
        attempt_id=f"direct_{bid}",
        trial_key=trial_key.as_str(),
        task_ref=task_ref,
        start_ref=start_ref,
        answer_fingerprint=prepared.answer_fingerprint,
        grader_fingerprint=prepared.grader_fingerprint,
        evidence_mode="fixture_callback",
    )

    sub_primary = (
        submission.submitted_files
        if submission.submitted_files is not None
        else actual_start_workspace
    )
    sub_repo_trees = {"primary": sub_primary, **submission.submitted_companion_files}
    sub_repo_modes = {
        "primary": {
            k: submission.submitted_modes.get(k, repo_modes["primary"].get(k, "100644"))
            for k in sub_primary
        },
        **submission.submitted_companion_modes,
    }
    # B8: Commit full per-repo file contents, modes, and decision fields into `submission_sha256`!
    repo_digests_for_sha: dict[str, str] = {}
    for r_alias, r_tree in sorted(sub_repo_trees.items()):
        try:
            repo_digests_for_sha[r_alias] = tree_and_mode_digest(
                r_tree, sub_repo_modes.get(r_alias)
            )
        except Exception:  # noqa: BLE001
            # Unsafe relpaths will be caught cleanly inside `backend.plan()`; hash raw pairs deterministically
            repo_digests_for_sha[r_alias] = canonical_sha256(
                {str(k): sha256_bytes(v) for k, v in sorted(r_tree.items())}
            )
    sub_sha = canonical_sha256(
        {
            "trial_key": trial_key.as_str(),
            "repo_digests": repo_digests_for_sha,
            "decision": submission.decision,
            "rationale": submission.rationale,
            "unmerged": submission.has_unresolved_merge_conflicts,
            "self_verified_noop": submission.self_verified_noop,
            "self_verification_evidence": submission.self_verification_evidence,
        }
    )
    sub_ref = SubmissionRef(
        submission_kind="reconciled_tree",
        submission_sha256=sub_sha,
        frozen_manifest_sha256=sub_sha,
        repo_trees=sub_repo_trees,
        repo_modes=sub_repo_modes,
        unmerged_git_repos=("primary",)
        if submission.has_unresolved_merge_conflicts
        else (),
        decision=submission.decision,
        rationale=submission.rationale,
        self_verified_noop=submission.self_verified_noop,
        self_verification_evidence=submission.self_verification_evidence,
        # B11: Direct `grade_trial_submission` has no sandbox execution receipt unless explicitly verified!
        verified_agent_self_test=False,
    )

    plan = backend.plan(attempt, sub_ref)
    if plan.is_terminal:
        verdict = backend.decide(attempt, plan, ())
        return verdict_to_grade_result(
            verdict=verdict, trial_key=trial_key, binding=binding, scenario=scenario
        )

    observations: list[GroupObservation] = []
    for group in plan.groups:
        primary_tree = dict(group.assembled_repo_trees["primary"])
        enriched_plan = {
            **runtime_plan,
            "_group_id": group.group_id,
            "_assembled_repos": group.assembled_repo_trees,
            "_readonly_companions": group.readonly_companion_trees,
        }
        events, sides_ran, infra_err = test_executor(primary_tree, enriched_plan)
        non_test_primary = {
            k: v for k, v in primary_tree.items() if not is_test_file(k)
        }
        non_test_p_modes = {
            k: (group.assembled_repo_modes.get("primary") or {}).get(k, "100644")
            for k in non_test_primary
        }
        loaded_sources = {
            "fixture:primary": tree_and_mode_digest(non_test_primary, non_test_p_modes),
            **{
                f"fixture:companion:{ca}": tree_and_mode_digest(
                    {ck: cv for ck, cv in ct.items() if not is_test_file(ck)},
                    group.readonly_companion_modes.get(ca),
                )
                for ca, ct in sorted(group.readonly_companion_trees.items())
            },
        }
        observations.append(
            GroupObservation(
                attempt_id=attempt.attempt_id,
                submission_sha256=plan.submission_sha256,
                plan_sha256=plan.plan_sha256,
                group_id=group.group_id,
                run_generation=attempt.run_generation,
                exec_status="infra_error" if infra_err is not None else "ok",
                attribution_proven=infra_err is None,
                report_complete=infra_err is None,
                infra_error=infra_err,
                loaded_sources=loaded_sources if infra_err is None else {},
                sides_executed=tuple(sorted(sides_ran)),
                instance_results=events,
                raw_report_sha256=canonical_sha256(
                    {
                        "events": events,
                        "sides": sorted(sides_ran),
                        "err": infra_err,
                        "loaded": loaded_sources,
                    }
                ),
                evidence_refs=("fixture_callback",),
            )
        )

    verdict = backend.decide(attempt, plan, tuple(observations))
    return verdict_to_grade_result(
        verdict=verdict, trial_key=trial_key, binding=binding, scenario=scenario
    )
