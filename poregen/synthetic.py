from __future__ import annotations

import math
import random

from .data import PoreGraph
from .physics import porosity_from_graph
from .topology import spanning_flags


def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def generate_synthetic_graph(rng: random.Random, n_nodes: int, domain_size: list[float], edge_k: int = 4) -> PoreGraph:
    x_nodes: list[list[float]] = []
    for _ in range(n_nodes):
        x = rng.random() * domain_size[0]
        y = rng.random() * domain_size[1]
        z = rng.random() * domain_size[2]
        r = max(0.005, min(0.12 * min(domain_size), rng.lognormvariate(-2.2, 0.35) * min(domain_size)))
        x_nodes.append([x, y, z, r])

    edge_i, edge_j, x_edges = [], [], []
    for i in range(1, n_nodes):
        d_sorted = sorted([(j, _dist(x_nodes[i], x_nodes[j])) for j in range(i)], key=lambda t: t[1])
        feasible = d_sorted[: max(1, min(edge_k, i))]
        connect_set = {feasible[0][0]}
        for j, d in feasible[1:]:
            p = math.exp(-d / (0.25 * min(domain_size)))
            if rng.random() < p:
                connect_set.add(j)
        for j in sorted(connect_set):
            d = _dist(x_nodes[i], x_nodes[j])
            min_r = min(x_nodes[i][3], x_nodes[j][3])
            ratio = 0.35 + 0.5 * math.exp(-d / (0.2 * min(domain_size)))
            rt = min_r * ratio
            lt = max(d - 0.5 * (x_nodes[i][3] + x_nodes[j][3]), 1e-6)
            edge_i.append(j)
            edge_j.append(i)
            x_edges.append([rt, lt])

    edge_index = [edge_i, edge_j]
    phi = porosity_from_graph(x_nodes, domain_size)
    sx, sy, sz = spanning_flags(x_nodes, edge_index, domain_size)
    return PoreGraph(x_nodes, edge_index, x_edges, domain_size, phi, sx, sy, sz)


def generate_synthetic_dataset(
    n_graphs: int,
    seed: int,
    n_nodes_range: tuple[int, int] = (20, 60),
    domain_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[PoreGraph]:
    rng = random.Random(seed)
    graphs: list[PoreGraph] = []
    dom = [float(domain_size[0]), float(domain_size[1]), float(domain_size[2])]
    for _ in range(n_graphs):
        n_nodes = rng.randint(n_nodes_range[0], n_nodes_range[1])
        graphs.append(generate_synthetic_graph(rng, n_nodes, dom))
    return graphs
