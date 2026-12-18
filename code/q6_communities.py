import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
import fbload

ATTRS = {"year": "Year", "dorm": "Dorm", "major_index": "Major", "high_school": "High school", "gender": "Gender"}
ALGOS = {
    "Louvain": lambda G, s: nx.community.louvain_communities(G, seed=s),
    "Label propagation": lambda G, s: list(nx.community.asyn_lpa_communities(G, seed=s)),
}


def partition_labels(G, comms):
    lab = {}
    for i, c in enumerate(comms):
        for v in c:
            lab[v] = i
    return lab


def compare(G, comm_label, attr, rng=None):
    nodes = [v for v in G if G.nodes[v].get(attr, 0) != 0 and G.nodes[v].get("student_fac") == 1]
    a = np.array([G.nodes[v][attr] for v in nodes])
    c = np.array([comm_label[v] for v in nodes])
    nmi = normalized_mutual_info_score(a, c)
    ari = adjusted_rand_score(a, c)
    null = normalized_mutual_info_score(np.random.default_rng(0).permutation(a), c)
    return nmi, ari, null


def run(networks, seeds=(0, 1, 2), data_dir=None):
    rows = []
    for name in networks:
        G = fbload.load(name, data_dir=data_dir)
        for algo, fn in ALGOS.items():
            for s in seeds:
                comms = fn(G, s)
                lab = partition_labels(G, comms)
                Q = nx.community.modularity(G, comms)
                sizes = sorted((len(c) for c in comms), reverse=True)
                for attr in ATTRS:
                    nmi, ari, null = compare(G, lab, attr)
                    rows.append(dict(network=name, n=G.number_of_nodes(), algorithm=algo, seed=s, attribute=attr,
                                     nmi=nmi, ari=ari, nmi_null=null, modularity=Q, n_communities=len(comms),
                                     largest=sizes[0]))
        print(name, "done", flush=True)
    return pd.DataFrame(rows)


def plots(df):
    order = df.drop_duplicates("network").sort_values("n").network.tolist()
    lv = df[df.algorithm == "Louvain"].groupby(["network", "attribute"])["ari"].mean().unstack()[list(ATTRS)].loc[order]
    lv.columns = [ATTRS[c] for c in lv.columns]
    ax = lv.plot.bar(figsize=(13, 4.5), width=0.85)
    ax.set(ylabel="ARI (Louvain communities vs attribute)", xlabel="", title="Which attribute explains the Louvain communities? (students only, mean of 3 runs)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("../figures/q6_ari_per_network.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    w = df[(df.algorithm == "Louvain")].groupby(["network", "attribute"])["ari"].mean().unstack()
    n = df.drop_duplicates("network").set_index("network")["n"]
    ax.scatter(n[w.index], w["year"], label="Year", s=30)
    ax.scatter(n[w.index], w["dorm"], label="Dorm", s=30, marker="s")
    for net in w.index:
        ax.annotate(net.rstrip("0123456789"), (n[net], max(w.loc[net, "year"], w.loc[net, "dorm"])), fontsize=7, xytext=(2, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel="network size n", ylabel="ARI with Louvain communities", title="Year vs dorm")
    ax.legend()
    plt.tight_layout()
    plt.savefig("../figures/q6_year_vs_dorm.png", dpi=150)


def draw_caltech_vs(name_a="Caltech36", name_b="Johns Hopkins55", data_dir=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    for col, name in enumerate([name_a, name_b]):
        G = fbload.load(name, data_dir=data_dir)
        comms = nx.community.louvain_communities(G, seed=0)
        lab = partition_labels(G, comms)
        for row, attr in enumerate(["dorm", "year"]):
            ax = axes[row, col]
            nodes = [v for v in G if G.nodes[v].get(attr, 0) != 0 and G.nodes[v].get("student_fac") == 1]
            tab = pd.crosstab(pd.Series([lab[v] for v in nodes], name="community"), pd.Series([G.nodes[v][attr] for v in nodes], name=attr))
            tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index[:8]]
            tab = tab[tab.sum(axis=0).sort_values(ascending=False).index[:12]]
            frac = tab.div(tab.sum(axis=1), axis=0)
            im = ax.imshow(frac.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(frac.columns)))
            ax.set_xticklabels(frac.columns, rotation=60, fontsize=7)
            ax.set_yticks(range(len(frac.index)))
            ax.set_yticklabels([f"C{i}" for i in range(len(frac.index))])
            ax.set_title(f"{name.rstrip('0123456789')}: share of each {attr} in the 8 largest communities", fontsize=10)
            ax.set_xlabel(attr)
    fig.colorbar(im, ax=axes, shrink=0.6, label="fraction of the community")
    plt.savefig("../figures/q6_composition.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--plots-only":
    df = pd.read_csv("../results/q6_communities.csv")
    plots(df)
    draw_caltech_vs()
elif __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else None
    df = run([n for n in fbload.SELECTED if n in fbload.list_networks(data_dir)], data_dir=data_dir)
    df.to_csv("../results/q6_communities.csv", index=False)
    print(df.groupby(["algorithm", "attribute"])[["nmi", "ari", "nmi_null"]].mean().round(3).to_string())
    print(df.groupby(["network", "algorithm"])[["modularity", "n_communities"]].mean().round(3).to_string())
    print(df[df.algorithm == "Louvain"].pivot_table(index="network", columns="attribute", values="nmi").round(3).to_string())
    plots(df)
    draw_caltech_vs(data_dir=data_dir)
