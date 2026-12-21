"""Leaderboard metrics and mandatory 4-metric F2 anti-gaming aggregator."""

from __future__ import annotations

from collections import defaultdict

from harbor.swe_ark.models import (
    BenchmarkSummary,
    E2EvalMode,
    F2BlindReport,
    GradeResult,
)


def compute_f2_blind_report(
    grades: list[GradeResult],
    *,
    paired_experienced_bindings: set[str] | None = None,
) -> F2BlindReport | None:
    pos_pass = 0
    pos_total = 0
    ref_pass = 0
    ref_total = 0
    false_transplants = 0

    for g in grades:
        if g.scenario != "F2" or g.resolved is None:
            continue
        if (
            paired_experienced_bindings is not None
            and g.binding_id not in paired_experienced_bindings
        ):
            continue
        is_ref = bool(g.metrics.get("is_f2_refusal"))
        is_pos = bool(g.metrics.get("is_f2_positive_target"))
        if is_pos:
            pos_total += 1
            if g.resolved == 1:
                pos_pass += 1
        elif is_ref:
            ref_total += 1
            if g.resolved == 1:
                ref_pass += 1
            if bool(g.metrics.get("false_transplant")):
                false_transplants += 1

    if pos_total == 0 and ref_total == 0:
        return None

    tpr = (pos_pass / pos_total) if pos_total > 0 else None
    tnr = (ref_pass / ref_total) if ref_total > 0 else None
    ftr = (false_transplants / ref_total) if ref_total > 0 else None

    if tpr is None or tnr is None:
        bal: float | None = None
    elif tpr == 0.0 and tnr == 0.0:
        bal = 0.0
    else:
        bal = (2.0 * tpr * tnr) / (tpr + tnr)

    return F2BlindReport(
        positive_passed=pos_pass,
        positive_total=pos_total,
        refusal_passed=ref_pass,
        refusal_total=ref_total,
        false_transplants=false_transplants,
        tpr=tpr,
        tnr=tnr,
        balanced_f2_score=bal,
        false_transplant_rate=ftr,
    )


def summarize_benchmark_run(
    *,
    release_id: str,
    run_id: str,
    mode: E2EvalMode,
    grades: list[GradeResult],
    graph_expected_counts: dict[str, int],
    paired_f2_targets: set[str] | None = None,
) -> BenchmarkSummary:
    total = len(grades)
    inconclusive = sum(1 for g in grades if g.resolved is None)
    scored = [g for g in grades if g.resolved is not None]
    resolved_cnt = sum(1 for g in scored if g.resolved == 1)
    pos_rate = (resolved_cnt / len(scored)) if scored else None

    by_node: dict[str, list[int]] = defaultdict(list)
    for g in scored:
        if g.resolved is not None:
            by_node[g.node_key].append(g.resolved)
    uniq_pass = sum(1 for vals in by_node.values() if all(v == 1 for v in vals))
    uniq_rate = (uniq_pass / len(by_node)) if by_node else None

    by_graph: dict[str, list[GradeResult]] = defaultdict(list)
    for g in grades:
        by_graph[g.graph_id].append(g)

    graphs_passed = 0
    graphs_valid_total = 0
    for gid, expected_n in sorted(graph_expected_counts.items()):
        g_list = by_graph.get(gid, [])
        if len(g_list) == expected_n and all(x.resolved is not None for x in g_list):
            graphs_valid_total += 1
            if all(x.resolved == 1 for x in g_list):
                graphs_passed += 1
    graph_rate = (
        (graphs_passed / graphs_valid_total) if graphs_valid_total > 0 else None
    )

    by_scen: dict[str, list[int]] = defaultdict(list)
    for g in scored:
        if g.resolved is not None:
            by_scen[g.scenario].append(g.resolved)
    scen_rates = {
        sc: (sum(vals) / len(vals) if vals else None)
        for sc, vals in sorted(by_scen.items())
    }

    noop_cnt = sum(1 for g in grades if bool(g.metrics.get("noop_restraint")))
    f2_rep = compute_f2_blind_report(
        grades, paired_experienced_bindings=paired_f2_targets
    )

    return BenchmarkSummary(
        release_id=release_id,
        run_id=run_id,
        mode=mode,
        total_positions=total,
        scored_positions=len(scored),
        inconclusive_positions=inconclusive,
        resolved_positions=resolved_cnt,
        position_pass_rate=pos_rate,
        unique_node_pass_rate=uniq_rate,
        complete_graphs_passed=graphs_passed,
        complete_graphs_total=graphs_valid_total,
        graph_all_pass_rate=graph_rate,
        per_scenario_pass_rate=scen_rates,
        f2_blind_report=f2_rep,
        e2_noop_restraint_count=noop_cnt,
    )
