from __future__ import annotations

import json

from .data import PoreGraph
from .physics import permeability_proxy, formation_factor_proxy
from .topology import connected_components, degree_distribution


def _mean(arr: list[float]) -> float:
    return sum(arr) / len(arr) if arr else 0.0


def _std(arr: list[float]) -> float:
    if len(arr) < 2:
        return 0.0
    m = _mean(arr)
    return (sum((x - m) ** 2 for x in arr) / (len(arr) - 1)) ** 0.5


def _hist_stats(arr: list[float], bins: int = 20) -> dict:
    if not arr:
        return {"mean": 0.0, "std": 0.0, "hist": [0.0] * bins}
    lo, hi = min(arr), max(arr)
    if hi <= lo:
        hist = [0.0] * bins
        hist[0] = 1.0
        return {"mean": _mean(arr), "std": _std(arr), "hist": hist}
    w = (hi - lo) / bins
    counts = [0] * bins
    for x in arr:
        idx = min(int((x - lo) / w), bins - 1)
        counts[idx] += 1
    total = float(sum(counts))
    hist = [c / total for c in counts]
    return {"mean": _mean(arr), "std": _std(arr), "hist": hist}


def summarize_graphs(graphs: list[PoreGraph]) -> dict:
    pore_n = [float(len(g.x_nodes)) for g in graphs]
    pore_r = [n[3] for g in graphs for n in g.x_nodes]
    throat_r = [e[0] for g in graphs for e in g.x_edges]
    throat_l = [e[1] for g in graphs for e in g.x_edges]

    degree = []
    n_comp = []
    spanning = []
    porosity = []
    perm = []
    ff = []
    for g in graphs:
        degree.extend(degree_distribution(len(g.x_nodes), g.edge_index))
        n_comp.append(float(len(connected_components(len(g.x_nodes), g.edge_index))))
        spanning.append(1.0 if (g.spanning_x or g.spanning_y or g.spanning_z) else 0.0)
        porosity.append(g.porosity)
        k = permeability_proxy(g.edge_index, g.x_edges, g.domain_size)
        perm.append(k)
        ff.append(formation_factor_proxy(g.porosity, k))

    return {
        "pore_count": _hist_stats(pore_n),
        "pore_radius": _hist_stats(pore_r),
        "throat_radius": _hist_stats(throat_r),
        "throat_length": _hist_stats(throat_l),
        "degree": _hist_stats([float(x) for x in degree]),
        "connected_components_mean": _mean(n_comp),
        "spanning_probability": _mean(spanning),
        "porosity": _hist_stats(porosity),
        "permeability_proxy": _hist_stats(perm),
        "formation_factor_proxy": _hist_stats(ff),
    }


def compare_real_vs_generated(real: list[PoreGraph], generated: list[PoreGraph]) -> dict:
    a = summarize_graphs(real)
    b = summarize_graphs(generated)

    def d(key: str) -> dict:
        return {"real_mean": a[key]["mean"], "gen_mean": b[key]["mean"], "abs_diff": abs(a[key]["mean"] - b[key]["mean"])}

    return {
        "geometry": {
            "pore_count": d("pore_count"),
            "pore_radius": d("pore_radius"),
            "throat_radius": d("throat_radius"),
            "throat_length": d("throat_length"),
        },
        "topology": {
            "degree": d("degree"),
            "connected_components_mean": {"real": a["connected_components_mean"], "gen": b["connected_components_mean"]},
            "spanning_probability": {"real": a["spanning_probability"], "gen": b["spanning_probability"]},
        },
        "physics": {
            "porosity": d("porosity"),
            "permeability_proxy": d("permeability_proxy"),
            "formation_factor_proxy": d("formation_factor_proxy"),
        },
        "real_summary": a,
        "generated_summary": b,
    }


def save_report(report: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
