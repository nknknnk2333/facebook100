import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import scipy.sparse as sp
import networkx as nx
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
import fbload

import os
TARGETS = os.environ.get("Q5_TARGETS", "dorm,major_index,gender,year").split(",")
FEATURE_ATTRS = ["student_fac", "gender", "major_index", "dorm", "year", "high_school"]
FRACTIONS = [0.1, 0.2, 0.3, 0.4]


def label_propagation(A, labels, known_mask, n_iter=200, tol=1e-6):
    classes = np.unique(labels[known_mask])
    cidx = {c: i for i, c in enumerate(classes)}
    n, c = A.shape[0], len(classes)
    Y0 = np.zeros((n, c))
    for v in np.where(known_mask)[0]:
        Y0[v, cidx[labels[v]]] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    P = sp.diags(1.0 / np.maximum(deg, 1)) @ A
    Fm = Y0.copy()
    for _ in range(n_iter):
        F_new = P @ Fm
        F_new[known_mask] = Y0[known_mask]
        if np.abs(F_new - Fm).sum() < tol * n:
            Fm = F_new
            break
        Fm = F_new
    pred = classes[Fm.argmax(1)]
    majority = pd.Series(labels[known_mask]).mode()[0]
    pred[Fm.sum(1) == 0] = majority
    return pred


class GCNLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, A_hat):
        return torch.sparse.mm(A_hat, self.lin(x))


class GCN(nn.Module):
    def __init__(self, d_in, hidden, n_classes, dropout=0.5):
        super().__init__()
        self.gc1 = GCNLayer(d_in, hidden)
        self.gc2 = GCNLayer(hidden, n_classes)
        self.dropout = dropout

    def forward(self, x, A_hat):
        x = F.dropout(x, self.dropout, self.training)
        h = F.relu(self.gc1(x, A_hat))
        h = F.dropout(h, self.dropout, self.training)
        return self.gc2(h, A_hat)


def normalized_adjacency(A):
    A = A + sp.eye(A.shape[0])
    d = np.asarray(A.sum(1)).ravel()
    Dm = sp.diags(1.0 / np.sqrt(d))
    A_hat = (Dm @ A @ Dm).tocoo()
    idx = torch.tensor(np.vstack([A_hat.row, A_hat.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(A_hat.data, dtype=torch.float32), A_hat.shape).coalesce()


def one_hot_features(G, nodes, exclude, min_count=3):
    blocks = []
    for a in FEATURE_ATTRS:
        if a == exclude:
            continue
        vals = np.array([G.nodes[v].get(a, 0) for v in nodes])
        cats, counts = np.unique(vals[vals != 0], return_counts=True)
        cats = cats[counts >= min_count]
        blocks.append((vals[:, None] == cats[None, :]).astype(np.float32))
    return np.concatenate(blocks, 1)


def train_gcn(A_hat, X, labels, train_mask, seed=0, hidden=64, epochs=300, lr=0.01, wd=5e-4, patience=30, label_input=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels[train_mask])
    cidx = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cidx.get(l, -1) for l in labels])
    tr = np.where(train_mask)[0]
    rng.shuffle(tr)
    n_val = max(1, len(tr) // 10)
    val_idx, tr_idx = torch.tensor(tr[:n_val]), torch.tensor(tr[n_val:])
    x = torch.tensor(X)
    n_cls = len(classes)
    Y_in = np.zeros((len(labels), n_cls), np.float32)
    for v in np.where(train_mask)[0]:
        Y_in[v, cidx[labels[v]]] = 1.0
    Y_in = torch.tensor(Y_in)

    def inputs(drop_idx=None):
        if not label_input:
            return x
        Y = Y_in.clone()
        if drop_idx is not None:
            Y[drop_idx] = 0
        return torch.cat([x, Y], 1)

    model = GCN(X.shape[1] + (n_cls if label_input else 0), hidden, n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, wait = -1, None, 0
    for epoch in range(epochs):
        model.train()
        if label_input:
            perm = tr_idx[torch.randperm(len(tr_idx))]
            sup = perm[: len(perm) // 2]
            out = model(inputs(torch.cat([sup, val_idx])), A_hat)
        else:
            sup = tr_idx
            out = model(x, A_hat)
        loss = F.cross_entropy(out[sup], y[sup])
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(inputs(val_idx), A_hat)[val_idx].argmax(1) == y[val_idx]).float().mean().item()
        if acc > best:
            best, wait = acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait > patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return classes[model(inputs(), A_hat).argmax(1).numpy()]


def run(name, seeds=(0, 1, 2), data_dir=None, with_gcn=True):
    G = fbload.load(name, data_dir=data_dir)
    nodes = list(G.nodes())
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=np.float64))
    A_hat = normalized_adjacency(A)
    rows = []
    for target in TARGETS:
        labels = np.array([G.nodes[v].get(target, 0) for v in nodes])
        known = np.where(labels != 0)[0]
        X = one_hot_features(G, nodes, exclude=target)
        for f in FRACTIONS:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                hidden = rng.choice(known, int(round(f * len(known))), replace=False)
                train_mask = labels != 0
                train_mask[hidden] = False
                y_true = labels[hidden]
                majority = pd.Series(labels[train_mask]).mode()[0]
                preds = {"Majority class": np.full(len(hidden), majority),
                         "Label propagation": label_propagation(A, labels, train_mask)[hidden]}
                if with_gcn:
                    preds["GCN"] = train_gcn(A_hat, X, labels, train_mask, seed=seed)[hidden]
                    preds["GCN + known labels as input"] = train_gcn(A_hat, X, labels, train_mask, seed=seed, label_input=True)[hidden]
                for method, y_pred in preds.items():
                    rows.append(dict(network=name, attribute=target, fraction=f, seed=seed, method=method,
                                     accuracy=accuracy_score(y_true, y_pred),
                                     mae=mean_absolute_error(y_true, y_pred),
                                     f1_macro=f1_score(y_true, y_pred, average="macro"),
                                     f1_weighted=f1_score(y_true, y_pred, average="weighted"),
                                     n_classes=len(np.unique(labels[known]))))
            print(name, target, f, "done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    nets = sys.argv[1:] or ["Caltech36", "Johns Hopkins55"]
    df = pd.concat([run(n) for n in nets])
    out = os.environ.get("Q5_OUT", "../results/q5_label_recovery.csv")
    df.to_csv(out, index=False)
    for n in nets:
        sub = df[(df.network == n)]
        print("\n=====", n)
        for metric in ["accuracy", "mae", "f1_weighted"]:
            print(f"--- {metric}")
            print(sub.pivot_table(index=["method", "attribute"], columns="fraction", values=metric, aggfunc="mean").round(3).to_string())
