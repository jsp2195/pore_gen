from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import json


@dataclass
class PoreGraph:
    x_nodes: list[list[float]]  # (N,4)
    edge_index: list[list[int]]  # [i_list, j_list]
    x_edges: list[list[float]]  # (M,2)
    domain_size: list[float]  # (3,)
    porosity: float
    spanning_x: bool
    spanning_y: bool
    spanning_z: bool

    def validate(self) -> None:
        assert all(len(row) == 4 for row in self.x_nodes)
        assert len(self.edge_index) == 2
        assert len(self.edge_index[0]) == len(self.edge_index[1])
        assert len(self.x_edges) == len(self.edge_index[0])
        n = len(self.x_nodes)
        for a, b in zip(self.edge_index[0], self.edge_index[1]):
            assert 0 <= a < n and 0 <= b < n and a < b
        for k, (a, b) in enumerate(zip(self.edge_index[0], self.edge_index[1])):
            assert self.x_edges[k][0] <= min(self.x_nodes[a][3], self.x_nodes[b][3]) + 1e-8

    def to_json_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "PoreGraph":
        return cls(**data)


def save_graphs_json(graphs: list[PoreGraph], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([g.to_json_dict() for g in graphs], f)


def load_graphs_json(path: str) -> list[PoreGraph]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    graphs = [PoreGraph.from_json_dict(d) for d in payload]
    for g in graphs:
        g.validate()
    return graphs
