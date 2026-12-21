"""Full-denominator attempt ledger accounting (`evalcraft-design.md` §6.3 & Codex §§4–5).

Prevents Harbor's default `Mean` metric from silently coercing `rewards=None` (`indeterminate`),
unstarted trials (verifier never ran), or handoff-blocked positions into `0`, while rejecting
duplicate attempt IDs and orphan/mismatched verdicts (`B10`).
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harbor.models.trial.result import TrialResult
from harbor.swe_harbor.contracts import (
    canonical_sha256,
    map_verdict_to_harbor_result,
    sha256_bytes,
)
from harbor.swe_harbor.errors import TrustedConfigError
from harbor.swe_harbor.registry import RegisteredAttemptRecord, TrustedControlStore

_EXEMPT_TRIAL_EXCEPTIONS = frozenset(
    {
        "NonZeroAgentExitCodeError",
        "AgentTimeoutError",
        "ContextWindowExceededError",
        "OutputTokenExceededError",
        "ContextLengthExceededError",
        "OutputLengthExceededError",
        "AgentSafetyRefusalError",
        "ContentPolicyViolationError",
    }
)


class AttemptAccountingSummary(BaseModel):
    """Full-denominator audit reconciling pre-registered attempts against Harbor `TrialResult`s and verdicts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    planned_total: int
    resolved_count: int
    unresolved_count: int
    indeterminate_count: int
    verifier_unstarted_count: int
    blocked_count: int
    contradiction_count: int = 0
    missing_verdict_artifact_count: int = 0
    judgeable_count: int
    judgeable_coverage_rate: float | None
    resolved_rate_over_judgeable: float | None
    resolved_rate_over_full_denominator: float | None
    per_attempt_status: dict[str, str] = Field(default_factory=dict)


def reconcile_attempt_ledger(
    *,
    store: TrustedControlStore,
    expected_attempt_ids: tuple[str, ...],
    trial_results_by_attempt: dict[str, TrialResult | None] | None = None,
    expected_effective_grader_fp_by_attempt: dict[str, str | None] | None = None,
) -> AttemptAccountingSummary:
    """Reconcile every unique planned attempt against control-plane registration, `verdict.json`, and `TrialResult`."""
    seen_ids: set[str] = set()
    for aid in expected_attempt_ids:
        if aid in seen_ids:
            raise TrustedConfigError(
                f"Duplicate attempt_id {aid!r} in expected_attempt_ids",
                code="duplicate_accounting_attempt_id",
            )
        seen_ids.add(aid)

    resolved_cnt = 0
    unresolved_cnt = 0
    indet_cnt = 0
    unstarted_cnt = 0
    blocked_cnt = 0
    contradiction_cnt = 0
    missing_verdict_cnt = 0
    per_status: dict[str, str] = {}
    t_map = trial_results_by_attempt or {}
    exp_fp_map = expected_effective_grader_fp_by_attempt or {}

    for aid in expected_attempt_ids:
        adir: Path = store.attempt_dir(aid)
        reg_p = adir / "attempt_registration.json"
        if not reg_p.is_file():
            unstarted_cnt += 1
            per_status[aid] = "unregistered_unstarted"
            continue

        reg_doc = json.loads(reg_p.read_text(encoding="utf-8"))
        reg_doc.setdefault("attempt_token", "")
        reg = RegisteredAttemptRecord.model_validate(reg_doc)
        if reg.attempt_id != aid:
            indet_cnt += 1
            contradiction_cnt += 1
            per_status[aid] = "indeterminate:registration_attempt_id_mismatch"
            continue

        if reg.status == "blocked":
            blocked_cnt += 1
            per_status[aid] = f"blocked:{reg.blocked_reason or 'unknown'}"
            continue

        t_res = t_map.get(aid)
        if t_res is not None and reg.trial_uuid and str(t_res.id) != reg.trial_uuid:
            indet_cnt += 1
            contradiction_cnt += 1
            per_status[aid] = "indeterminate:trial_uuid_mismatch"
            continue

        verdict, verdict_p = store.load_versioned_verdict(aid, reg=reg)
        if verdict is None or verdict_p is None:
            # Distinguish unstarted verifier from missing verdict artifact when `TrialResult` already carries a verifier_result (`B10a`)!
            if (
                t_res is not None and t_res.verifier_result is not None
            ) or reg.status.startswith("verified:"):
                indet_cnt += 1
                missing_verdict_cnt += 1
                per_status[aid] = "indeterminate:missing_verdict_artifact"
            else:
                unstarted_cnt += 1
                exc_type = (
                    t_res.exception_info.exception_type
                    if (t_res is not None and t_res.exception_info is not None)
                    else "verifier_not_started"
                )
                per_status[aid] = f"verifier_unstarted:{exc_type}"
            continue

        verdict_dump = verdict.model_dump(mode="json")
        vdir = verdict_p.parent
        obs_p = vdir / "observations.json"
        plan_p = vdir / "execution_plan.json"
        evidence_ok = True
        if reg.verdict_sha256 and canonical_sha256(verdict_dump) != reg.verdict_sha256:
            evidence_ok = False
        if reg.observations_sha256:
            if not obs_p.is_file():
                evidence_ok = False
            else:
                obs_doc = json.loads(obs_p.read_text(encoding="utf-8"))
                if canonical_sha256(obs_doc) != reg.observations_sha256:
                    evidence_ok = False
                elif isinstance(obs_doc, list):
                    # R12: Verify every persisted raw step report on disk matches `step_report_sha256s`!
                    for raw_obs_item in obs_doc:
                        if not isinstance(raw_obs_item, dict):
                            continue
                        step_shas = raw_obs_item.get("step_report_sha256s") or {}
                        if isinstance(step_shas, dict):
                            for rep_key, exp_rep_sha in step_shas.items():
                                if not isinstance(rep_key, str) or not isinstance(
                                    exp_rep_sha, str
                                ):
                                    evidence_ok = False
                                    break
                                if "/" in rep_key:
                                    rep_file = adir / rep_key
                                    if (
                                        not rep_file.is_file()
                                        or rep_file.is_symlink()
                                        or sha256_bytes(rep_file.read_bytes())
                                        != exp_rep_sha
                                    ):
                                        evidence_ok = False
                                        break
        if reg.plan_sha256:
            if not plan_p.is_file():
                evidence_ok = False
            else:
                plan_doc = json.loads(plan_p.read_text(encoding="utf-8"))
                if canonical_sha256(plan_doc) != reg.plan_sha256:
                    evidence_ok = False

        exp_eff_fp = exp_fp_map.get(aid)
        if (
            not evidence_ok
            or verdict.attempt_id != aid
            or verdict.trial_key != reg.trial_key
            or verdict.run_generation != reg.run_generation
            or verdict.answer_fingerprint != reg.answer_fingerprint
            or verdict.grader_fingerprint != reg.grader_fingerprint
            or (
                reg.effective_grader_fingerprint
                and verdict.effective_grader_fingerprint
                and verdict.effective_grader_fingerprint
                != reg.effective_grader_fingerprint
            )
            or (
                exp_eff_fp is not None
                and exp_eff_fp != ""
                and reg.effective_grader_fingerprint != exp_eff_fp
            )
        ):
            indet_cnt += 1
            contradiction_cnt += 1
            per_status[aid] = "indeterminate:orphan_or_mismatched_verdict"
            continue

        # Cross-verify `TrialResult.verifier_result.rewards` & non-exempt exception consistency when `t_res` is supplied (`B10a`, `R7`)!
        if t_res is not None:
            expected_rewards = map_verdict_to_harbor_result(verdict).rewards
            actual_rewards = (
                t_res.verifier_result.rewards
                if t_res.verifier_result is not None
                else None
            )
            if t_res.verifier_result is None or actual_rewards != expected_rewards:
                indet_cnt += 1
                contradiction_cnt += 1
                per_status[aid] = "indeterminate:trial_result_reward_contradiction"
                continue
            if t_res.exception_info is not None:
                exc_t = str(t_res.exception_info.exception_type or "")
                # Only explicit agent execution/context limit exceptions (`_EXEMPT_TRIAL_EXCEPTIONS`) are exempt;
                # environment/verifier/harness exceptions (`EnvironmentError`, etc.) contradict a scored verdict!
                if exc_t not in _EXEMPT_TRIAL_EXCEPTIONS and verdict.outcome in {
                    "resolved",
                    "unresolved",
                }:
                    indet_cnt += 1
                    contradiction_cnt += 1
                    per_status[aid] = (
                        f"indeterminate:non_exempt_trial_exception:{exc_t}"
                    )
                    continue

        if verdict.outcome == "resolved":
            resolved_cnt += 1
            per_status[aid] = "resolved"
        elif verdict.outcome == "unresolved":
            unresolved_cnt += 1
            per_status[aid] = f"unresolved:{verdict.reason}"
        else:
            indet_cnt += 1
            per_status[aid] = f"indeterminate:{verdict.reason}"

    total = len(expected_attempt_ids)
    judgeable = resolved_cnt + unresolved_cnt
    cov_rate = (judgeable / total) if total > 0 else None
    res_judgeable = (resolved_cnt / judgeable) if judgeable > 0 else None
    res_full = (resolved_cnt / total) if total > 0 else None

    return AttemptAccountingSummary(
        planned_total=total,
        resolved_count=resolved_cnt,
        unresolved_count=unresolved_cnt,
        indeterminate_count=indet_cnt,
        verifier_unstarted_count=unstarted_cnt,
        blocked_count=blocked_cnt,
        contradiction_count=contradiction_cnt,
        missing_verdict_artifact_count=missing_verdict_cnt,
        judgeable_count=judgeable,
        judgeable_coverage_rate=cov_rate,
        resolved_rate_over_judgeable=res_judgeable,
        resolved_rate_over_full_denominator=res_full,
        per_attempt_status=per_status,
    )
