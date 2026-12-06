"""dependency graph stuff.

tasks are 0..n-1, preds[i] = tasks that have to be finished before i can start,
so it's a DAG with an edge p -> i for each p in preds[i].

wrote the main algorithms by hand (they're short), networkx only for the cycle
message and betweenness because writing Brandes' algorithm myself wasn't worth it
"""
from collections import deque

import networkx as nx
import numpy as np


def successors(n, preds):
    succ = [[] for _ in range(n)]
    for i, ps in enumerate(preds):
        for p in ps:
            succ[p].append(i)
    return succ


def topo_order(n, preds):
    # Kahn: keep taking nodes with nothing left blocking them. O(n + edges).
    # anything never freed is on a cycle
    succ = successors(n, preds)
    indeg = [len(ps) for ps in preds]
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        i = q.popleft()
        order.append(i)
        for s in succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0:
                q.append(s)
    if len(order) != n:
        g = nx.DiGraph([(p, i) for i, ps in enumerate(preds) for p in ps])
        raise ValueError(f"Dependency cycle: {nx.find_cycle(g)}")
    return order


def closure(n, preds, order):
    # anc[i, j] = j has to be done before i (or j == i).
    # in topo order, i's ancestors = its preds + their ancestors, so one pass does it.
    # row i = "everything needed for i", column j = "everything j unlocks"
    anc = np.eye(n, dtype=bool)
    for i in order:
        for p in preds[i]:
            anc[i] |= anc[p]
    return anc


def longest_path(preds, dur, order, mask=None):
    """critical path = longest chain of dependent work.
    finish[i] = dur[i] + max finish of its preds. even with infinite helpers
    you can't beat this chain. returns (length, [nodes])"""
    n = len(dur)
    if mask is None:
        mask = np.ones(n, dtype=bool)
    finish = np.zeros(n)
    came_from = [-1] * n
    for i in order:
        if not mask[i]:
            continue
        prev = [(finish[p], p) for p in preds[i] if mask[p]]
        if prev:
            start, came_from[i] = max(prev)
        else:
            start, came_from[i] = 0.0, -1
        finish[i] = start + dur[i]
    end = int(np.argmax(np.where(mask, finish, -1)))
    path = [end]
    while came_from[path[-1]] != -1:
        path.append(came_from[path[-1]])
    path.reverse()
    return float(finish[end]), path


def lawler_deadlines(order, succ, deadline, dur):
    # d'_i = min(d_i, min over successors k of d'_k - dur_k)
    # i.e. if k is due at d'_k and takes dur_k, everything k waits on is really due
    # at d'_k - dur_k. Lawler (1973): one worker, known durations -> doing ready tasks
    # in d' order minimises the worst lateness. (durations aren't known here, which
    # is the whole reason policies.py exists)
    d = deadline.astype(float).copy()
    for i in reversed(order):
        for k in succ[i]:
            d[i] = min(d[i], d[k] - dur[k])
    return d


def to_networkx(labels, preds):
    g = nx.DiGraph()
    g.add_nodes_from((i, {"label": lab}) for i, lab in enumerate(labels))
    g.add_edges_from((p, i) for i, ps in enumerate(preds) for p in ps)
    return g


def betweenness(preds, n):
    # how many dependency chains go THROUGH each task (0..1). something in the middle
    # of lots of chains holds everything downstream of it hostage
    g = to_networkx([str(i) for i in range(n)], preds)
    bc = nx.betweenness_centrality(g, normalized=True)
    return np.array([bc.get(i, 0.0) for i in range(n)])
