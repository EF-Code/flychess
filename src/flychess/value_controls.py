"""Matched value estimators for testing FlyNet's signed graph prior."""
from __future__ import annotations

from dataclasses import replace
from random import Random

from .flynet import FLYNET_FEATURES, FlyNetGraph, FlyNetModel, generate_flynet_graph


def rewire_graph(graph: FlyNetGraph, seed: int) -> FlyNetGraph:
    """Swap target endpoints of equal-sign edges; preserve per-node signed degrees."""
    rng = Random(seed)
    src, dst, signs = graph.edge_source, list(graph.edge_target), graph.edge_sign
    active = set(zip(src, dst))
    by_sign = {s: [i for i, value in enumerate(signs) if value == s] for s in (-1., 1.)}
    groups = [g for g in by_sign.values() if len(g) >= 2]
    successful = 0
    for _ in range(8 * len(dst)):
        if not groups:
            break
        a, b = rng.sample(rng.choice(groups), 2)
        u, v = src[a], src[b]
        x, y = dst[a], dst[b]
        if u == v or x == y or u == y or v == x or (u, y) in active or (v, x) in active:
            continue
        active.remove((u, x))
        active.remove((v, y))
        active.update(((u, y), (v, x)))
        dst[a], dst[b] = y, x
        successful += 1
        if successful == 4 * len(dst):
            break
    if set(zip(src, dst)) == set(zip(src, graph.edge_target)):
        raise RuntimeError("rewire did not change topology")
    return replace(graph, edge_target=tuple(dst), seed=seed)


def models(topology_seed: int, init_seed: int, device: str):
    """Build value-only graph arms and one near-parameter-matched dense arm."""
    import torch
    from torch import nn

    graph = generate_flynet_graph(node_count=192, edge_count=1536, input_nodes=32,
                                  readout_nodes=48, seed=topology_seed)

    class GraphValue(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.core = FlyNetModel(g, steps=3, readout_width=48, device=device).module
            # The policy head has no objective in this experiment.
            del self.core.policy_head

        def forward(self, x):
            return self.core.evaluate_value(x)

    torch.manual_seed(init_seed)
    sparse = GraphValue(graph)
    torch.manual_seed(init_seed)
    rewired_graph = rewire_graph(graph, topology_seed + 1057)
    rewired = GraphValue(rewired_graph)
    target = sum(p.numel() for p in sparse.parameters())

    class DenseValue(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(FLYNET_FEATURES,width), nn.LayerNorm(width),
                                     nn.Tanh(), nn.Linear(width,1), nn.Tanh())

        def forward(self,x):
            return self.net(x).squeeze(-1)

    width = min(range(8, 256), key=lambda w: abs((FLYNET_FEATURES+4)*w+1-target))
    torch.manual_seed(init_seed)
    dense = DenseValue(width).to(device)
    overlap = len(set(zip(graph.edge_source,graph.edge_target)) &
                  set(zip(rewired_graph.edge_source,rewired_graph.edge_target)))
    return {"flynet": sparse, "rewired": rewired, "dense": dense}, {
        "graph_nodes":graph.node_count,"graph_edges":len(graph.edge_source),"edge_overlap":overlap,
        "dense_width":width,"topology_seed":topology_seed,"init_seed":init_seed}
