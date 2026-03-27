from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

from .data import PoreGraph
from .physics import porosity_from_graph
from .topology import spanning_flags


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 0.03
    edge_cutoff: float = 0.45


class SequentialGeometryModel:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.seed = seed
        self.edge_cutoff = 0.45

        self.node_W = [[self.rng.gauss(0.0, 0.05) for _ in range(4)] for _ in range(5)]
        self.node_log_std = [0.0, 0.0, 0.0, 0.0]
        self.edge_w = [self.rng.gauss(0.0, 0.1) for _ in range(6)]
        self.throat_w = [self.rng.gauss(0.0, 0.1) for _ in range(5)]

        self.n_dist = [30.0, 8.0]
        self.domain_size = [1.0, 1.0, 1.0]

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _dist(a: list[float], b: list[float]) -> float:
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

    def _node_summary(self, prev_nodes: list[list[float]]) -> list[float]:
        if not prev_nodes:
            return [0.5, 0.5, 0.5, 0.04, 0.0]
        n = len(prev_nodes)
        mean = [sum(row[k] for row in prev_nodes) / n for k in range(4)]
        return [mean[0], mean[1], mean[2], mean[3], n / max(self.n_dist[0], 1.0)]

    def _predict_node_dist(self, prev_nodes: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
        summary = self._node_summary(prev_nodes)
        raw = [self._dot(summary, [self.node_W[r][c] for r in range(5)]) for c in range(4)]
        mu_xyz = [self._sigmoid(raw[0]) * self.domain_size[0], self._sigmoid(raw[1]) * self.domain_size[1], self._sigmoid(raw[2]) * self.domain_size[2]]
        mu_r = math.log1p(math.exp(raw[3]))
        mu = [mu_xyz[0], mu_xyz[1], mu_xyz[2], mu_r]
        std = [math.exp(v) + 1e-5 for v in self.node_log_std]
        return mu, std, raw

    def _edge_features(self, ni: list[float], nj: list[float]) -> list[float]:
        d = self._dist(ni, nj)
        min_r = min(ni[3], nj[3])
        return [1.0, d, ni[3], nj[3], min_r, d / (min(self.domain_size) + 1e-9)]

    def _throat_features(self, ni: list[float], nj: list[float]) -> list[float]:
        d = self._dist(ni, nj)
        min_r = min(ni[3], nj[3])
        return [1.0, d, ni[3], nj[3], min_r]

    def _edge_prob(self, feat: list[float]) -> float:
        return self._sigmoid(self._dot(feat, self.edge_w))

    def _throat_radius(self, feat: list[float], min_r: float) -> float:
        ratio = self._sigmoid(self._dot(feat, self.throat_w))
        return ratio * min_r

    def fit(self, graphs: list[PoreGraph], config: TrainConfig) -> list[dict[str, float]]:
        self.edge_cutoff = config.edge_cutoff
        self.domain_size = [sum(g.domain_size[k] for g in graphs) / len(graphs) for k in range(3)]
        n_counts = [len(g.x_nodes) for g in graphs]
        mean_n = sum(n_counts) / len(n_counts)
        std_n = math.sqrt(sum((n - mean_n) ** 2 for n in n_counts) / max(len(n_counts) - 1, 1))
        self.n_dist = [mean_n, std_n + 1e-6]

        logs = []
        for _ in range(config.epochs):
            grad_node_W = [[0.0] * 4 for _ in range(5)]
            grad_node_log_std = [0.0] * 4
            grad_edge_w = [0.0] * 6
            grad_throat_w = [0.0] * 5
            losses = {"node": 0.0, "edge_bce": 0.0, "edge_reg": 0.0, "constraint": 0.0, "overlap": 0.0, "connectivity": 0.0, "porosity": 0.0, "spanning": 0.0}

            for g in graphs:
                x = g.x_nodes
                edge_lookup = {(a, b): k for k, (a, b) in enumerate(zip(g.edge_index[0], g.edge_index[1]))}

                for i in range(len(x)):
                    prev = x[:i]
                    mu, std, raw = self._predict_node_dist(prev)
                    err = [x[i][k] - mu[k] for k in range(4)]
                    inv_var = [1.0 / (s * s) for s in std]
                    losses["node"] += 0.5 * sum((err[k] ** 2) * inv_var[k] + 2 * math.log(std[k] + 1e-9) for k in range(4))
                    dmu = [-(err[k]) * inv_var[k] for k in range(4)]
                    summary = self._node_summary(prev)
                    draw = [0.0] * 4
                    for ax in range(3):
                        s = self._sigmoid(raw[ax])
                        draw[ax] = dmu[ax] * self.domain_size[ax] * s * (1.0 - s)
                    draw[3] = dmu[3] * self._sigmoid(raw[3])
                    for r in range(5):
                        for c in range(4):
                            grad_node_W[r][c] += summary[r] * draw[c]
                    for k in range(4):
                        grad_node_log_std[k] += 1.0 - (err[k] ** 2) * inv_var[k]

                for i in range(1, len(x)):
                    ni = x[i]
                    dists = [(j, self._dist(ni, x[j])) for j in range(i)]
                    candidates = [j for j, d in dists if d <= self.edge_cutoff * min(self.domain_size)]
                    if not candidates:
                        candidates = [min(dists, key=lambda t: t[1])[0]]
                    probs = []
                    for j in candidates:
                        feat = self._edge_features(ni, x[j])
                        p = self._edge_prob(feat)
                        probs.append(p)
                        y = 1.0 if (j, i) in edge_lookup else 0.0
                        losses["edge_bce"] += -(y * math.log(p + 1e-9) + (1.0 - y) * math.log(1.0 - p + 1e-9))
                        for k in range(6):
                            grad_edge_w[k] += (p - y) * feat[k]
                        if y > 0.5:
                            idx = edge_lookup[(j, i)]
                            rt_true = g.x_edges[idx][0]
                            min_r = min(ni[3], x[j][3])
                            tf = self._throat_features(ni, x[j])
                            ratio = self._sigmoid(self._dot(tf, self.throat_w))
                            rt_pred = ratio * min_r
                            diff = rt_pred - rt_true
                            losses["edge_reg"] += diff * diff
                            dratio = 2.0 * diff * min_r
                            for k in range(5):
                                grad_throat_w[k] += dratio * ratio * (1.0 - ratio) * tf[k]
                            v = max(rt_pred - min_r, 0.0)
                            losses["constraint"] += v * v
                    c_loss = max(1.0 - sum(probs), 0.0)
                    losses["connectivity"] += c_loss * c_loss

                for i in range(len(x)):
                    for j in range(i):
                        d = self._dist(x[i], x[j])
                        ov = max(x[i][3] + x[j][3] - d, 0.0)
                        losses["overlap"] += ov * ov

                phi_hat = porosity_from_graph(x, g.domain_size)
                losses["porosity"] += (phi_hat - g.porosity) ** 2
                x_low = any((node[0] - node[3]) <= 0.05 * g.domain_size[0] for node in x)
                x_high = any((node[0] + node[3]) >= 0.95 * g.domain_size[0] for node in x)
                span_pred = 1.0 if (x_low and x_high) else 0.0
                losses["spanning"] += (span_pred - (1.0 if g.spanning_x else 0.0)) ** 2

            scale = 1.0 / max(len(graphs), 1)
            for r in range(5):
                for c in range(4):
                    self.node_W[r][c] -= config.lr * grad_node_W[r][c] * scale
            for k in range(4):
                self.node_log_std[k] -= config.lr * grad_node_log_std[k] * scale * 0.05
            for k in range(6):
                self.edge_w[k] -= config.lr * grad_edge_w[k] * scale
            for k in range(5):
                self.throat_w[k] -= config.lr * grad_throat_w[k] * scale

            logs.append({k: v * scale for k, v in losses.items()})
        return logs

    def sample(self, n_nodes: int | None = None) -> PoreGraph:
        if n_nodes is None:
            n_nodes = max(4, int(self.rng.gauss(self.n_dist[0], self.n_dist[1])))

        nodes: list[list[float]] = []
        edge_i: list[int] = []
        edge_j: list[int] = []
        x_edges: list[list[float]] = []

        for i in range(n_nodes):
            mu, std, _ = self._predict_node_dist(nodes)
            node = [self.rng.gauss(mu[k], std[k]) for k in range(4)]
            for ax in range(3):
                node[ax] = self._sigmoid(node[ax]) * self.domain_size[ax]
            node[3] = math.log1p(math.exp(node[3]))
            nodes.append(node)

            if i == 0:
                continue
            ni = node
            dists = [(j, self._dist(ni, nodes[j])) for j in range(i)]
            candidates = [j for j, d in dists if d <= self.edge_cutoff * min(self.domain_size)]
            if not candidates:
                candidates = [min(dists, key=lambda t: t[1])[0]]

            selected: list[int] = []
            probs = []
            for j in candidates:
                feat = self._edge_features(ni, nodes[j])
                p = self._edge_prob(feat)
                probs.append((j, p))
                if self.rng.random() < p:
                    selected.append(j)
            if not selected:
                selected = [max(probs, key=lambda t: t[1])[0]]

            for j in sorted(set(selected)):
                min_r = min(ni[3], nodes[j][3])
                tf = self._throat_features(ni, nodes[j])
                rt = self._throat_radius(tf, min_r)
                d = self._dist(ni, nodes[j])
                lt = max(d - 0.5 * (ni[3] + nodes[j][3]), 1e-6)
                edge_i.append(j)
                edge_j.append(i)
                x_edges.append([rt, lt])

        edge_index = [edge_i, edge_j]
        porosity = porosity_from_graph(nodes, self.domain_size)
        sx, sy, sz = spanning_flags(nodes, edge_index, self.domain_size)
        return PoreGraph(nodes, edge_index, x_edges, self.domain_size[:], porosity, sx, sy, sz)

    def save(self, path: str) -> None:
        payload = {
            "seed": self.seed,
            "edge_cutoff": self.edge_cutoff,
            "node_W": self.node_W,
            "node_log_std": self.node_log_std,
            "edge_w": self.edge_w,
            "throat_w": self.throat_w,
            "n_dist": self.n_dist,
            "domain_size": self.domain_size,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "SequentialGeometryModel":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        m = cls(seed=int(payload["seed"]))
        m.edge_cutoff = float(payload["edge_cutoff"])
        m.node_W = payload["node_W"]
        m.node_log_std = payload["node_log_std"]
        m.edge_w = payload["edge_w"]
        m.throat_w = payload["throat_w"]
        m.n_dist = payload["n_dist"]
        m.domain_size = payload["domain_size"]
        return m
