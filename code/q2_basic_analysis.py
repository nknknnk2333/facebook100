import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fbload

NETWORKS = {"Caltech36": "Caltech", "MIT8": "MIT", "Johns Hopkins55": "Johns Hopkins"}
COLORS = {"Caltech": "tab:orange", "MIT": "tab:blue", "Johns Hopkins": "tab:green"}


def degree_ccdf(degrees):
    d = np.sort(degrees)
    ccdf = 1.0 - np.arange(len(d)) / len(d)
    return d, ccdf


def main():
    graphs = {label: fbload.load(name) for name, label in NETWORKS.items()}
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for label, G in graphs.items():
        deg = np.array([d for _, d in G.degree()])
        c = COLORS[label]
        counts = np.bincount(deg)
        k = np.nonzero(counts)[0]
        axes[0].hist(deg, bins=50, histtype="step", density=True, lw=1.5, color=c, label=label)
        axes[1].loglog(k, counts[k] / counts.sum(), ".", ms=3, color=c, label=label)
        x, y = degree_ccdf(deg)
        axes[2].loglog(x, y, lw=1.5, color=c, label=label)
        n, m = G.number_of_nodes(), G.number_of_edges()
        rows.append({
            "network": label,
            "nodes (LCC)": n,
            "edges": m,
            "mean degree": round(2 * m / n, 2),
            "median degree": float(np.median(deg)),
            "max degree": int(deg.max()),
            "global clustering (transitivity)": round(nx.transitivity(G), 4),
            "mean local clustering": round(nx.average_clustering(G), 4),
            "edge density": round(nx.density(G), 5),
            "ER clustering (= density)": round(nx.density(G), 5),
        })
    axes[0].set(xlabel="degree k", ylabel="P(k)", title="Degree distribution (linear)")
    axes[1].set(xlabel="degree k", ylabel="P(k)", title="Degree distribution (log-log)")
    axes[2].set(xlabel="degree k", ylabel="P(K ≥ k)", title="CCDF (log-log)")
    for ax in axes:
        ax.legend()
    plt.tight_layout()
    plt.savefig("../figures/q2a_degree_distribution.png", dpi=150)

    df = pd.DataFrame(rows)
    df.to_csv("../results/q2a_statistics.csv", index=False)
    print(df.T.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (label, G) in zip(axes, graphs.items()):
        cl = nx.clustering(G)
        deg = dict(G.degree())
        x = np.array([deg[v] for v in G])
        y = np.array([cl[v] for v in G])
        ax.scatter(x, y, s=4, alpha=0.35, color=COLORS[label])
        bins = np.unique(np.logspace(0, np.log10(x.max() + 1), 20).astype(int))
        idx = np.digitize(x, bins)
        mx = [x[idx == i].mean() for i in np.unique(idx)]
        my = [y[idx == i].mean() for i in np.unique(idx)]
        ax.plot(mx, my, "k-o", ms=3, lw=1.2, label="mean per degree bin")
        ax.set_xscale("log")
        ax.set(xlabel="degree k", title=label)
        ax.axhline(nx.density(G), color="red", ls="--", lw=1, label="edge density")
        ax.legend()
        r = np.corrcoef(np.log(x), y)[0, 1]
        print(f"{label}: corr(log degree, local clustering) = {r:.3f}")
    axes[0].set_ylabel("local clustering coefficient")
    plt.tight_layout()
    plt.savefig("../figures/q2b_degree_vs_clustering.png", dpi=150)


if __name__ == "__main__":
    main()
