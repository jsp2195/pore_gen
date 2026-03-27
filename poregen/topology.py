from __future__ import annotations

from collections import deque


def adjacency(n: int, edge_index: list[list[int]]) -> list[list[int]]:
    adj = [[] for _ in range(n)]
    for i, j in zip(edge_index[0], edge_index[1]):
        adj[i].append(j)
        adj[j].append(i)
    return adj


def connected_components(n: int, edge_index: list[list[int]]) -> list[list[int]]:
    adj = adjacency(n, edge_index)
    seen = [False] * n
    comps: list[list[int]] = []
    for s in range(n):
        if seen[s]:
            continue
        q = deque([s])
        seen[s] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        comps.append(comp)
    return comps


def spanning_flags(x_nodes: list[list[float]], edge_index: list[list[int]], domain_size: list[float]) -> tuple[bool, bool, bool]:
    n = len(x_nodes)
    comps = connected_components(n, edge_index)

    def axis_span(axis: int) -> bool:
        low = [(node[axis] - node[3]) <= 0.0 for node in x_nodes]
        high = [(node[axis] + node[3]) >= domain_size[axis] for node in x_nodes]
        for comp in comps:
            has_low = any(low[i] for i in comp)
            has_high = any(high[i] for i in comp)
            if has_low and has_high:
                return True
        return False

    return axis_span(0), axis_span(1), axis_span(2)


def degree_distribution(n: int, edge_index: list[list[int]]) -> list[int]:
    deg = [0] * n
    for i, j in zip(edge_index[0], edge_index[1]):
        deg[i] += 1
        deg[j] += 1
    return deg
