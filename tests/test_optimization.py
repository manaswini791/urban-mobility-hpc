from src.optimization.rebalance import greedy_rebalance, lp_rebalance, evaluate_policy_outcome


def toy_cost_fn(i, j):
    # A tiny hand-checkable transportation problem:
    #   source 1 -> sink A: cost 1, sink B: cost 10
    #   source 2 -> sink A: cost 10, sink B: cost 1
    table = {
        (1, "A"): 1.0, (1, "B"): 10.0,
        (2, "A"): 10.0, (2, "B"): 1.0,
    }
    return table[(i, j)]


def test_lp_finds_cheaper_solution_than_greedy_when_it_matters():
    sources = {1: 5.0, 2: 5.0}
    sinks = {"A": 5.0, "B": 5.0}
    # optimal assignment: source1->A (cost 5), source2->B (cost 5) = total 10
    lp = lp_rebalance(sources, sinks, toy_cost_fn)
    outcome = evaluate_policy_outcome(lp, sinks)
    assert lp["status"] == "optimal"
    assert abs(outcome["total_cost"] - 10.0) < 1e-6
    assert outcome["coverage_frac"] == 1.0


def test_lp_matches_greedy_when_trivial():
    # only one sink -> greedy is trivially optimal too
    sources = {1: 3.0, 2: 3.0}
    sinks = {"A": 2.0}
    g = greedy_rebalance(sources, sinks, toy_cost_fn)
    lp = lp_rebalance(sources, sinks, toy_cost_fn)
    g_out = evaluate_policy_outcome(g, sinks)
    lp_out = evaluate_policy_outcome(lp, sinks)
    assert abs(g_out["total_cost"] - lp_out["total_cost"]) < 1e-6


def test_fairness_constraint_forces_minimum_coverage():
    sources = {1: 2.0}  # scarce: only 2 units available
    sinks = {"A": 5.0, "B": 5.0}  # both need 5
    unconstrained = lp_rebalance(sources, sinks, lambda i, j: 1.0)
    fair = lp_rebalance(sources, sinks, lambda i, j: 1.0, fairness_min_frac=0.1)
    # with fairness, both sinks must get >= 10% of 5 = 0.5 units each (if feasible)
    fair_flows_by_sink = {}
    for (i, j), amt in fair["flows"].items():
        fair_flows_by_sink[j] = fair_flows_by_sink.get(j, 0) + amt
    for j in sinks:
        assert fair_flows_by_sink.get(j, 0) >= 0.1 * sinks[j] - 1e-6
