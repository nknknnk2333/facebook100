from abc import ABC, abstractmethod
import heapq
import numpy as np
import networkx as nx
import scipy.sparse as sp


class LinkPrediction(ABC):
    def __init__(self, graph):
        self.graph = graph
        self.N = len(graph)

    def neighbors(self, v):
        return list(self.graph.neighbors(v))

    @abstractmethod
    def score(self, u, v):
        raise NotImplementedError("score must be implemented")

    @abstractmethod
    def fit(self):
        raise NotImplementedError("Fit must be implemented")

    def _prepare(self):
        self.nodes = list(self.graph.nodes())
        self.index = {v: i for i, v in enumerate(self.nodes)}
        self.A = nx.to_scipy_sparse_array(self.graph, nodelist=self.nodes, format="csr", dtype=np.float64)
        self.A = sp.csr_matrix(self.A)
        self.deg = np.asarray(self.A.sum(axis=1)).ravel()

    def _block_scores(self, rows):
        raise NotImplementedError

    def predict(self, k=400, block=512):
        heap = []
        n = self.N
        for start in range(0, n, block):
            rows = np.arange(start, min(start + block, n))
            S = self._block_scores(rows)
            S = np.asarray(S.todense()) if sp.issparse(S) else np.asarray(S)
            S[np.arange(n)[None, :] <= rows[:, None]] = -np.inf
            A_block = self.A[rows].toarray() > 0
            S[A_block] = -np.inf
            flat = S.ravel()
            kk = min(k, flat.size)
            top = np.argpartition(-flat, kk - 1)[:kk]
            for t in top:
                s = flat[t]
                if s <= 0 or not np.isfinite(s):
                    continue
                i, j = rows[t // n], t % n
                item = (s, np.random.random(), i, j)
                if len(heap) < k:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
        heap.sort(reverse=True)
        return [(self.nodes[i], self.nodes[j], s) for s, _, i, j in heap]


class CommonNeighbors(LinkPrediction):
    def __init__(self, graph):
        super(CommonNeighbors, self).__init__(graph)

    def score(self, u, v):
        return len(set(self.neighbors(u)) & set(self.neighbors(v)))

    def fit(self):
        self._prepare()
        return self

    def _block_scores(self, rows):
        return self.A[rows] @ self.A


class Jaccard(LinkPrediction):
    def __init__(self, graph):
        super(Jaccard, self).__init__(graph)

    def score(self, u, v):
        nu, nv = set(self.neighbors(u)), set(self.neighbors(v))
        union = len(nu | nv)
        return len(nu & nv) / union if union else 0.0

    def fit(self):
        self._prepare()
        return self

    def _block_scores(self, rows):
        cn = (self.A[rows] @ self.A).toarray()
        union = self.deg[rows][:, None] + self.deg[None, :] - cn
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(union > 0, cn / union, 0.0)


class AdamicAdar(LinkPrediction):
    def __init__(self, graph):
        super(AdamicAdar, self).__init__(graph)

    def score(self, u, v):
        common = set(self.neighbors(u)) & set(self.neighbors(v))
        return sum(1.0 / np.log(self.graph.degree(w)) for w in common if self.graph.degree(w) > 1)

    def fit(self):
        self._prepare()
        w = np.zeros(self.N)
        mask = self.deg > 1
        w[mask] = 1.0 / np.log(self.deg[mask])
        self.W = sp.diags(w)
        return self

    def _block_scores(self, rows):
        return self.A[rows] @ self.W @ self.A


PREDICTORS = {"Common neighbors": CommonNeighbors, "Jaccard": Jaccard, "Adamic/Adar": AdamicAdar}


def remove_edges(G, fraction, seed=0):
    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    n_remove = int(round(fraction * len(edges)))
    idx = rng.choice(len(edges), n_remove, replace=False)
    removed = [edges[i] for i in idx]
    H = G.copy()
    H.remove_edges_from(removed)
    return H, removed


def evaluate(predicted, removed, ks=(50, 100, 200, 300, 400)):
    removed_set = {frozenset(e) for e in removed}
    hits = np.array([frozenset((u, v)) in removed_set for u, v, _ in predicted])
    out = {}
    for k in ks:
        tp = hits[:k].sum()
        out[f"precision@{k}"] = tp / k
        out[f"recall@{k}"] = tp / len(removed_set)
    return out


def pair_scores(predictor, pairs):
    idx = predictor.index
    u = np.array([idx[a] for a, _ in pairs])
    v = np.array([idx[b] for _, b in pairs])
    A = predictor.A
    if isinstance(predictor, AdamicAdar):
        cn = np.asarray((A[u] @ predictor.W).multiply(A[v]).sum(axis=1)).ravel()
        return cn
    cn = np.asarray(A[u].multiply(A[v]).sum(axis=1)).ravel()
    if isinstance(predictor, Jaccard):
        union = predictor.deg[u] + predictor.deg[v] - cn
        return np.where(union > 0, cn / np.maximum(union, 1e-12), 0.0)
    return cn


def sample_non_edges(G, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    out = set()
    while len(out) < n_samples:
        a, b = rng.choice(len(nodes), 2, replace=False)
        u, v = nodes[a], nodes[b]
        if not G.has_edge(u, v):
            out.add((min(u, v), max(u, v)))
    return list(out)
