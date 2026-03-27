from __future__ import annotations

import math


def porosity_from_graph(x_nodes: list[list[float]], domain_size: list[float]) -> float:
    pore_vol = 0.0
    for node in x_nodes:
        pore_vol += (4.0 / 3.0) * math.pi * (node[3] ** 3)
    bulk = domain_size[0] * domain_size[1] * domain_size[2]
    return pore_vol / (bulk + 1e-12)


def permeability_proxy(edge_index: list[list[int]], x_edges: list[list[float]], domain_size: list[float]) -> float:
    if not x_edges:
        return 0.0
    conductance = 0.0
    for rt, lt in x_edges:
        conductance += (rt**4) / max(lt, 1e-9)
    return conductance / (domain_size[0] + 1e-12)


def formation_factor_proxy(porosity: float, permeability: float) -> float:
    return (1.0 / (porosity + 1e-9)) / (math.sqrt(permeability + 1e-12) + 1e-9)
