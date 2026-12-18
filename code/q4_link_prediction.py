import sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import fbload
from linkpred import PREDICTORS, remove_edges, evaluate, pair_scores, sample_non_edges

FRACTIONS = [0.05, 0.1, 0.15, 0.2]
KS = [50, 100, 200, 300, 400]
SEEDS = [0, 1, 2]


def run(networks, data_dir=None):
    rows = []
    for name in networks:
        G = fbload.load(name, data_dir=data_dir)
        for f in FRACTIONS:
            for seed in SEEDS:
                H, removed = remove_edges(G, f, seed)
                negatives = sample_non_edges(G, len(removed), seed + 100)
                for method, cls in PREDICTORS.items():
                    t = time.time()
                    p = cls(H).fit()
                    pred = p.predict(max(KS))
                    res = evaluate(pred, removed, KS)
                    s_pos = pair_scores(p, removed)
                    s_neg = pair_scores(p, negatives)
                    res["auc"] = roc_auc_score(np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))], np.r_[s_pos, s_neg])
                    res.update(network=name, n=G.number_of_nodes(), fraction=f, seed=seed, method=method, time=time.time() - t)
                    rows.append(res)
            print(name, f, "done", flush=True)
    return pd.DataFrame(rows)


def plots(df):
    methods = list(PREDICTORS)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for ax, f in zip(axes, FRACTIONS):
        sub = df[df.fraction == f]
        for m in methods:
            s = sub[sub.method == m]
            ax.errorbar(KS, [s[f"precision@{k}"].mean() for k in KS], yerr=[s[f"precision@{k}"].std() for k in KS], marker="o", capsize=3, label=m)
        ax.set(title=f"removed fraction f = {f}", xlabel="k", ylim=(0, 1))
        ax.legend()
    axes[0].set_ylabel("precision@k (top@k)")
    plt.tight_layout()
    plt.savefig("../figures/q4c_precision_at_k.png", dpi=150)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for ax, f in zip(axes, FRACTIONS):
        sub = df[df.fraction == f]
        for m in methods:
            s = sub[sub.method == m]
            ax.errorbar(KS, [s[f"recall@{k}"].mean() for k in KS], yerr=[s[f"recall@{k}"].std() for k in KS], marker="o", capsize=3, label=m)
        ax.set(title=f"removed fraction f = {f}", xlabel="k")
        ax.legend()
    axes[0].set_ylabel("recall@k")
    plt.tight_layout()
    plt.savefig("../figures/q4c_recall_at_k.png", dpi=150)

    sub = df[df.fraction == 0.1].groupby(["network", "method"])["precision@100"].mean().unstack()[methods]
    sub = sub.loc[df.drop_duplicates("network").sort_values("n").network]
    ax = sub.plot.bar(figsize=(12, 4), width=0.8)
    ax.set(ylabel="precision@100", title="Precision@100 per network (f = 0.1, mean of 3 runs), sorted by size", xlabel="")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("../figures/q4d_precision_per_network.png", dpi=150)


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else None
    nets = [n for n in fbload.SELECTED if n in fbload.list_networks(data_dir)]
    df = run(nets, data_dir)
    df.to_csv("../results/q4_link_prediction.csv", index=False)
    cols = ["precision@50", "precision@100", "precision@400", "recall@400", "auc", "time"]
    print(df.groupby(["fraction", "method"])[cols].mean().round(3).to_string())
    print(df.groupby(["method"])[cols].mean().round(3).to_string())
    plots(df)
