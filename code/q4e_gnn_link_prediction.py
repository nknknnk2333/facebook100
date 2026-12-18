import sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import fbload
from linkpred import PREDICTORS, remove_edges, evaluate, pair_scores, sample_non_edges
from gnn_lp import GNNLinkPredictor

KS = [50, 100, 200, 300, 400]
F = 0.1
SEEDS = [0]
NETWORKS = ["Caltech36", "Reed98", "Haverford76", "Simmons81", "Swarthmore42", "Bowdoin47"]
GNN_VARIANTS = {
    "GNN (features + graph, cosine decoder)": dict(decoder="cosine"),
    "Hybrid GNN (features + graph)": dict(decoder="hybrid"),
    "Hybrid GNN (graph only, no features)": dict(decoder="hybrid", use_features=False),
    "Hybrid MLP (features only, no message passing)": dict(decoder="hybrid", use_graph=False),
}


def run(networks, data_dir=None):
    rows = []
    for name in networks:
        G = fbload.load(name, data_dir=data_dir)
        for seed in SEEDS:
            H, removed = remove_edges(G, F, seed)
            negatives = sample_non_edges(G, len(removed), seed + 100)
            y = np.r_[np.ones(len(removed)), np.zeros(len(negatives))]
            for method, cls in PREDICTORS.items():
                t = time.time()
                p = cls(H).fit()
                res = evaluate(p.predict(max(KS)), removed, KS)
                res["auc"] = roc_auc_score(y, np.r_[pair_scores(p, removed), pair_scores(p, negatives)])
                res.update(network=name, n=G.number_of_nodes(), seed=seed, method=method, time=time.time() - t)
                rows.append(res)
            for method, kw in GNN_VARIANTS.items():
                t = time.time()
                p = GNNLinkPredictor(H, seed=seed, **kw).fit()
                res = evaluate(p.predict(max(KS)), removed, KS)
                res["auc"] = roc_auc_score(y, np.r_[p.pair_scores(removed), p.pair_scores(negatives)])
                res.update(network=name, n=G.number_of_nodes(), seed=seed, method=method, time=time.time() - t)
                rows.append(res)
            print(name, seed, "done", flush=True)
            pd.DataFrame(rows).to_csv("../results/q4e_gnn_vs_heuristics.csv", index=False)
    return pd.DataFrame(rows)


def plot(df):
    order = list(PREDICTORS) + list(GNN_VARIANTS)
    g = df.groupby("method")[["precision@50", "precision@100", "precision@400", "auc", "time"]].mean().loc[order]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:gray", "tab:red", "tab:purple", "tab:brown"]
    for ax, col, title in zip(axes, ["precision@100", "auc", "time"], ["Precision@100 (top@100)", "AUC (removed edges vs random non-edges)", "Running time per graph (s)"]):
        ax.barh(range(len(order)), g[col], color=colors)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order if ax is axes[0] else [""] * len(order))
        ax.invert_yaxis()
        ax.set_title(title)
        if col == "auc":
            ax.set_xlim(0.75, 1.0)
        else:
            ax.set_xlim(0, g[col].max() * 1.15)
        for i, v in enumerate(g[col]):
            ax.text(v, i, f" {v:.3f}" if col != "time" else f" {v:.1f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("../figures/q4e_gnn_vs_heuristics.png", dpi=150)
    return g


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--plots-only":
    print(plot(pd.read_csv("../results/q4e_gnn_vs_heuristics.csv")).round(3).to_string())
elif __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else None
    df = run(NETWORKS, data_dir)
    print(plot(df).round(3).to_string())
