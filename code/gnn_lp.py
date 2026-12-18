import numpy as np
import warnings
warnings.filterwarnings("ignore")
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import scipy.sparse as sp
from linkpred import LinkPrediction, AdamicAdar

FEATURES = ["student_fac", "gender", "major_index", "dorm", "year"]


def node_features(G, nodes, attrs=FEATURES, min_count=3):
    blocks = []
    for a in attrs:
        vals = np.array([G.nodes[v].get(a, 0) for v in nodes])
        cats, counts = np.unique(vals[vals != 0], return_counts=True)
        cats = cats[counts >= min_count]
        onehot = (vals[:, None] == cats[None, :]).astype(np.float32)
        blocks.append(onehot)
    return np.concatenate(blocks, axis=1)


def norm_adj(n, edges):
    src = np.r_[edges[:, 0], edges[:, 1]]
    dst = np.r_[edges[:, 1], edges[:, 0]]
    deg = np.bincount(src, minlength=n).astype(np.float32)
    w = 1.0 / np.maximum(deg[src], 1)
    idx = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(w, dtype=torch.float32), (n, n)).coalesce()


class SAGEEncoder(nn.Module):
    def __init__(self, in_dim, hidden=128, out=64, n_nodes=None, dropout=0.3, use_graph=True, emb_dim=0):
        super().__init__()
        self.use_graph = use_graph
        self.emb = nn.Embedding(n_nodes, emb_dim) if emb_dim else None
        d0 = in_dim + emb_dim
        self.self1, self.neigh1 = nn.Linear(d0, hidden), nn.Linear(d0, hidden, bias=False)
        self.self2, self.neigh2 = nn.Linear(hidden, out), nn.Linear(hidden, out, bias=False)
        self.bn = nn.BatchNorm1d(hidden)
        self.dropout = dropout

    def forward(self, x, adj):
        if self.emb is not None:
            x = torch.cat([x, self.emb.weight], dim=1) if x.shape[1] else self.emb.weight
        h = self.self1(x) + (self.neigh1(torch.sparse.mm(adj, x)) if self.use_graph else 0)
        h = F.relu(self.bn(h))
        h = F.dropout(h, self.dropout, self.training)
        z = self.self2(h) + (self.neigh2(torch.sparse.mm(adj, h)) if self.use_graph else 0)
        return z


class GNNLinkPredictor(LinkPrediction):
    def __init__(self, graph, use_features=True, use_graph=True, epochs=200, lr=0.01, seed=0, hard_negatives=0.5, decoder="cosine", n_candidates=5000):
        super(GNNLinkPredictor, self).__init__(graph)
        self.decoder, self.n_candidates = decoder, n_candidates
        self.use_features, self.use_graph = use_features, use_graph
        self.hard_negatives = hard_negatives
        self.epochs, self.lr, self.seed = epochs, lr, seed

    def score(self, u, v):
        return float(self.pair_scores([(u, v)])[0])

    def _csr(self, e):
        n = self.N
        A = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
        A.data[:] = 1.0
        return A

    def _pair_struct(self, A, pairs):
        deg = np.asarray(A.sum(1)).ravel()
        w = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
        Au, Av = A[pairs[:, 0]], A[pairs[:, 1]]
        cn = np.asarray(Au.multiply(Av).sum(1)).ravel()
        aa = np.asarray((Au @ sp.diags(w)).multiply(Av).sum(1)).ravel()
        union = deg[pairs[:, 0]] + deg[pairs[:, 1]] - cn
        jac = np.where(union > 0, cn / np.maximum(union, 1), 0.0)
        return torch.tensor(np.stack([np.log1p(cn), aa / 5.0, jac], 1), dtype=torch.float32)

    def _logits(self, z, pairs, A=None):
        zn = F.normalize(z, dim=1)
        if self.decoder == "hybrid":
            h = torch.cat([zn[pairs[:, 0]] * zn[pairs[:, 1]], self._pair_struct(A, pairs)], 1)
            return self.mlp(h).squeeze(1)
        return self.scale * (zn[pairs[:, 0]] * zn[pairs[:, 1]]).sum(1)

    def fit(self):
        self._prepare()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n = self.N
        X = node_features(self.graph, self.nodes) if self.use_features else np.zeros((n, 0), np.float32)
        x = torch.tensor(X)
        edges = np.array([(self.index[u], self.index[v]) for u, v in self.graph.edges()])
        self.model = SAGEEncoder(x.shape[1], n_nodes=n, use_graph=self.use_graph, emb_dim=0 if self.use_features else 64)
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.mlp = nn.Sequential(nn.Linear(64 + 3, 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(list(self.model.parameters()) + [self.scale] + list(self.mlp.parameters()), lr=self.lr, weight_decay=1e-5)
        for epoch in range(self.epochs):
            self.model.train()
            perm = rng.permutation(len(edges))
            n_sup = len(edges) // 5
            sup, msg = edges[perm[:n_sup]], edges[perm[n_sup:]]
            adj = norm_adj(n, msg)
            n_hard = int(self.hard_negatives * n_sup)
            neg = np.vstack([rng.integers(0, n, size=(n_sup - n_hard, 2)), self._two_hop_pairs(rng, n_hard)])
            z = self.model(x, adj)
            A_msg = self._csr(msg) if self.decoder == "hybrid" else None
            pos_logit = self._logits(z, sup, A_msg)
            neg_logit = self._logits(z, neg, A_msg)
            loss = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit)) + \
                   F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.model.eval()
        with torch.no_grad():
            self.z = self.model(x, norm_adj(n, edges))
            self.Z = F.normalize(self.z, dim=1).numpy().astype(np.float64)
        self.final_loss = float(loss.detach())
        return self

    def _two_hop_pairs(self, rng, size):
        indptr, indices = self.A.indptr, self.A.indices
        u = rng.integers(0, self.N, size=size * 2)
        deg_u = np.diff(indptr)[u]
        u = u[deg_u > 0]
        w = indices[indptr[u] + (rng.random(len(u)) * np.diff(indptr)[u]).astype(int)]
        v = indices[indptr[w] + (rng.random(len(w)) * np.diff(indptr)[w]).astype(int)]
        keep = (u != v) & (np.asarray(self.A[u, v]).ravel() == 0)
        pairs = np.stack([u[keep], v[keep]], 1)[:size]
        return pairs

    def _block_scores(self, rows):
        return self.Z[rows] @ self.Z.T

    def pair_scores(self, pairs):
        idx = np.array([(self.index[a], self.index[b]) for a, b in pairs])
        with torch.no_grad():
            return self._logits(self.z, idx, self.A).numpy()

    def predict(self, k=400, block=512):
        if self.decoder != "hybrid":
            return super().predict(k, block)
        cand = AdamicAdar(self.graph).fit().predict(self.n_candidates)
        s = self.pair_scores([(u, v) for u, v, _ in cand])
        order = np.argsort(-s)[:k]
        return [(cand[i][0], cand[i][1], float(s[i])) for i in order]
