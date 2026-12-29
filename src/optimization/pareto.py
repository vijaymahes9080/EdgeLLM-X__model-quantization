"""Pareto Optimization Engine: multi-objective nondominated frontier."""
from typing import Dict, List


def pareto_frontier(points: List[Dict], minimize_keys: List[str]) -> List[Dict]:
    """Return nondominated configurations minimizing all specified keys."""
    frontier = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            if all(q[k] <= p[k] for k in minimize_keys) and any(q[k] < p[k] for k in minimize_keys):
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    return frontier
