"""SWE-Ark 20-scenario grading, similarity, and E2 continuous handoff modules."""

from harbor.swe_ark.grader.scenario_grader import (
    HandoffMergeOutcome,
    TestStatus,
    VerifierTestExecutor,
    _apply_overlay_in_memory,
    apply_e2_continuous_handoff,
    grade_trial_submission,
)
from harbor.swe_ark.grader.similarity import (
    CoverageCheckOutcome,
    build_filtered_tree_diff,
    check_strict_directional_coverage_below,
    compare_diffs,
    is_irrelevant,
    is_test_file,
)

__all__ = [
    "CoverageCheckOutcome",
    "HandoffMergeOutcome",
    "TestStatus",
    "VerifierTestExecutor",
    "_apply_overlay_in_memory",
    "apply_e2_continuous_handoff",
    "build_filtered_tree_diff",
    "check_strict_directional_coverage_below",
    "compare_diffs",
    "grade_trial_submission",
    "is_irrelevant",
    "is_test_file",
]
