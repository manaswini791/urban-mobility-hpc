"""Kernel 2: fleet-rebalancing optimization for ONE time window.

Three strategies, all operating on the same (sources, sinks, cost) input so they are
directly comparable:
  - `greedy_rebalance`   : baseline — repeatedly match the nearest available source to
                            the largest remaining deficit sink. Fast, simple, suboptimal.
  - `lp_rebalance`       : exact transportation-problem optimum via scipy.optimize.linprog
                            (HiGHS), minimizing total repositioning distance-cost subject
                            to source-capacity and sink-capacity constraints.
  - `lp_rebalance` with `fairness_min_frac` : adds a minimum-coverage constraint so every
                            sink zone receives at least `fairness_min_frac` of its deficit,
                            even if that is not cost-optimal — the efficiency/fairness
                            trade-off requested in the upgrade brief.

`sources`: dict {zone_id: available_surplus_units}
`sinks`  : dict {zone_id: needed_deficit_units}
`cost_fn`: callable(pu_zone, do_zone) -> cost (from src.optimization.cost_matrix)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, vstack as sparse_vstack


def greedy_rebalance(sources: dict, sinks: dict, cost_fn):
    src = dict(sources)
    snk = dict(sinks)
    flows = {}
    total_cost = 0.0
    # process sinks in descending order of deficit (serve the biggest need first)
    for j in sorted(snk, key=lambda z: -snk[z]):
        need = snk[j]
        if need <= 0:
            continue
        # find cheapest available source for this sink, repeatedly, until need met or sources exhausted
        while need > 1e-9:
            candidates = [(i, cost_fn(i, j)) for i, avail in src.items() if avail > 1e-9]
            if not candidates:
                break
            i, c = min(candidates, key=lambda t: t[1])
            amount = min(need, src[i])
            flows[(i, j)] = flows.get((i, j), 0.0) + amount
            src[i] -= amount
            need -= amount
            total_cost += amount * c
    unmet = sum(snk.values()) - sum(flows.values())
    return {"flows": flows, "total_cost": total_cost, "unmet_deficit": max(unmet, 0.0)}


#: Modeling assumption (documented, not measured): the "value" of repositioning one unit
#: of vehicle capacity into a deficit zone — a proxy standing in for avoided passenger
#: wait-time / lost-trip cost, expressed in the same units as `cost_fn` (miles). Set well
#: above any realistic empirical repositioning distance (max observed < ~60 miles) so the
#: LP prefers serving deficit over leaving it unserved, then minimizes distance among all
#: max-service solutions — i.e. "serve as much deficit as possible, then minimize cost"
#: expressed as a single linear objective. See docs/limitations.md.
SERVICE_VALUE_PER_UNIT = 1000.0


def lp_rebalance(sources: dict, sinks: dict, cost_fn, fairness_min_frac: float | None = None):
    src_zones = [z for z, v in sources.items() if v > 1e-9]
    snk_zones = [z for z, v in sinks.items() if v > 1e-9]
    if not src_zones or not snk_zones:
        return {"flows": {}, "total_cost": 0.0, "unmet_deficit": sum(sinks.values()), "status": "no_sources_or_sinks"}

    n_s, n_k = len(src_zones), len(snk_zones)
    n_vars = n_s * n_k

    raw_cost = np.array([cost_fn(i, j) for i in src_zones for j in snk_zones])
    # objective coefficient = repositioning cost minus the service value, so the LP
    # maximizes service first (dominant term) and minimizes distance second (tie-break)
    c = raw_cost - SERVICE_VALUE_PER_UNIT

    # source capacity constraints: sum_j x_ij <= supply_i
    A_ub = lil_matrix((n_s + n_k, n_vars))
    b_ub = np.zeros(n_s + n_k)
    for si, i in enumerate(src_zones):
        for sj in range(n_k):
            A_ub[si, si * n_k + sj] = 1.0
        b_ub[si] = sources[i]
    for sj, j in enumerate(snk_zones):
        for si in range(n_s):
            A_ub[n_s + sj, si * n_k + sj] = 1.0
        b_ub[n_s + sj] = sinks[j]

    if fairness_min_frac is not None:
        # minimum coverage: sum_i x_ij >= fairness_min_frac * sinks[j]  ->  -sum_i x_ij <= -frac*sinks[j]
        A_fair = lil_matrix((n_k, n_vars))
        b_fair = np.zeros(n_k)
        for sj, j in enumerate(snk_zones):
            for si in range(n_s):
                A_fair[sj, si * n_k + sj] = -1.0
            b_fair[sj] = -fairness_min_frac * sinks[j]
        A_ub = sparse_vstack([A_ub, A_fair])
        b_ub = np.concatenate([b_ub, b_fair])

    res = linprog(c, A_ub=A_ub.tocsr(), b_ub=b_ub, bounds=(0, None), method="highs")

    if not res.success:
        return {"flows": {}, "total_cost": None, "unmet_deficit": sum(sinks.values()), "status": f"infeasible: {res.message}"}

    x = res.x.reshape(n_s, n_k)
    flows = {}
    true_reposition_cost = 0.0
    for si, i in enumerate(src_zones):
        for sj, j in enumerate(snk_zones):
            if x[si, sj] > 1e-6:
                amt = float(x[si, sj])
                flows[(i, j)] = amt
                true_reposition_cost += amt * raw_cost[si * n_k + sj]
    delivered = sum(flows.values())
    unmet = max(sum(sinks.values()) - delivered, 0.0)
    return {"flows": flows, "total_cost": true_reposition_cost, "unmet_deficit": unmet, "status": "optimal"}


def evaluate_policy_outcome(result: dict, sinks: dict) -> dict:
    total_deficit = sum(sinks.values())
    delivered = sum(result["flows"].values())
    coverage_frac = delivered / total_deficit if total_deficit > 0 else 1.0
    return {
        "total_cost": result.get("total_cost"),
        "delivered": delivered,
        "total_deficit": total_deficit,
        "coverage_frac": coverage_frac,
        "unmet_deficit": result.get("unmet_deficit"),
    }
