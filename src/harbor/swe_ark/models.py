"""Strict Pydantic models for SWE-Ark trials, submissions, grades, and leaderboard metrics."""

from __future__ import annotations

from typing import Any, Literal, Protocol
from urllib.parse import quote, unquote

from pydantic import BaseModel, ConfigDict, Field

E2EvalMode = Literal["anchor", "continuous"]
TrialPhase = Literal["started", "submit_sealed", "independently_verified", "advanced"]


class TrialKey(BaseModel):
    """Idempotent unique identity of a single step execution attempt (ReleaseBundle v1 §2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release_id: str
    run_id: str
    stream_id: str
    mode: E2EvalMode = "anchor"
    binding_id: str
    attempt: int = Field(default=1, ge=1)

    def as_str(self) -> str:
        fields = (
            self.release_id,
            self.run_id,
            self.stream_id,
            self.mode,
            self.binding_id,
            str(self.attempt),
        )
        return "v2:" + ":".join(quote(value, safe="") for value in fields)

    @classmethod
    def from_str(cls, raw: str) -> TrialKey:
        parts = raw.split(":")
        if len(parts) != 7 or parts[0] != "v2":
            raise ValueError(f"Malformed or unsupported TrialKey: {raw!r}")
        return cls.model_validate(
            dict(
                zip(
                    (
                        "release_id",
                        "run_id",
                        "stream_id",
                        "mode",
                        "binding_id",
                        "attempt",
                    ),
                    map(unquote, parts[1:]),
                    strict=True,
                )
            )
        )


class AgentTrialInput(BaseModel):
    """Sanitized public view delivered to the candidate Coding Agent (zero internal IDs or verifier refs)."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    workspace_dir: str
    instruction_markdown: str
    materials_texts: tuple[str, ...] = ()
    submission_schema: dict[str, Any]
    public_input_files: tuple[str, ...] = ()
    exec_command: Any = Field(default=None, exclude=True)


class AgentSubmission(BaseModel):
    """Sealed output captured from candidate Coding Agent before independent verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    submitted_files: dict[str, bytes] | None = None
    submitted_modes: dict[str, str] = Field(default_factory=dict)
    submitted_companion_files: dict[str, dict[str, bytes]] = Field(default_factory=dict)
    submitted_companion_modes: dict[str, dict[str, str]] = Field(default_factory=dict)
    submission_mode: Literal["auto", "physical", "dict"] = "auto"
    decision: str | None = None
    rationale: str | None = None
    self_verified_noop: bool = False
    self_verification_evidence: str = ""
    has_unresolved_merge_conflicts: bool = False


class AgentPort(Protocol):
    """Adapter interface for running any scripted or external Coding Agent on a sanitized trial input."""

    def solve(self, trial_input: AgentTrialInput) -> AgentSubmission: ...


class GradeResult(BaseModel):
    """Tri-valued task grade (`resolved`: 1 pass, 0 behavioral/protocol fail, None infra/handoff inconclusive)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_key: str
    graph_id: str
    scenario: str
    binding_id: str
    node_key: str
    mode: E2EvalMode
    resolved: Literal[0, 1] | None
    reason: str
    checks: dict[str, str] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)


class F2BlindReport(BaseModel):
    """Mandatory 4-metric anti-gaming F2 blind transplant & refusal report (never refusal-only)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    positive_passed: int
    positive_total: int
    refusal_passed: int
    refusal_total: int
    false_transplants: int
    tpr: float | None
    tnr: float | None
    balanced_f2_score: float | None
    false_transplant_rate: float | None


class BenchmarkSummary(BaseModel):
    """Aggregated leaderboard report separating resolved scores from inconclusive infrastructure losses."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release_id: str
    run_id: str
    mode: E2EvalMode
    total_positions: int
    scored_positions: int
    inconclusive_positions: int
    resolved_positions: int
    position_pass_rate: float | None
    unique_node_pass_rate: float | None
    complete_graphs_passed: int
    complete_graphs_total: int
    graph_all_pass_rate: float | None
    per_scenario_pass_rate: dict[str, float | None]
    f2_blind_report: F2BlindReport | None = None
    e2_noop_restraint_count: int = 0
