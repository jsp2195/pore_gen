from __future__ import annotations

import json
from pathlib import Path

from .data import PoreGraph


def to_openpnm_like(graph: PoreGraph) -> dict:
    return {
        "pore.coords": [n[:3] for n in graph.x_nodes],
        "pore.diameter": [2.0 * n[3] for n in graph.x_nodes],
        "throat.conns": [[a, b] for a, b in zip(graph.edge_index[0], graph.edge_index[1])],
        "throat.diameter": [2.0 * e[0] for e in graph.x_edges],
        "throat.length": [e[1] for e in graph.x_edges],
        "meta.domain_size": graph.domain_size,
        "meta.porosity": graph.porosity,
        "meta.spanning": {"x": graph.spanning_x, "y": graph.spanning_y, "z": graph.spanning_z},
    }


def save_openpnm_like(graph: PoreGraph, path: str) -> None:
    payload = to_openpnm_like(graph)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
