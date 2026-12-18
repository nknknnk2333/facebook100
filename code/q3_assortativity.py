import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fbload

ATTRIBUTES = {
    "student_fac": "Status (student/faculty)",
    "major_index": "Major",
    "degree": "Vertex degree",
    "dorm": "Dorm",
    "gender": "Gender",
}


def attribute_assortativity(G, attr):
    known = [v for v, x in G.nodes(data=attr) if x not in (0, None)]
    H = G.subgraph(known)
    if H.number_of_edges() == 0:
        return np.nan
    return nx.attribute_assortativity_coefficient(H, attr)


def compute_all(data_dir=None):
    rows = []
    for name in fbload.list_networks(data_dir):
        G = fbload.load(name, lcc=False, data_dir=data_dir)
        row = {"network": name, "n": G.number_of_nodes(), "m": G.number_of_edges()}
        for attr in ATTRIBUTES:
            if attr == "degree":
                row[attr] = nx.degree_assortativity_coefficient(G)
            else:
                row[attr] = attribute_assortativity(G, attr)
        rows.append(row)
        print(name, {k: round(v, 3) for k, v in row.items() if k in ATTRIBUTES}, flush=True)
    return pd.DataFrame(rows)


def plot(df, out="../figures/q3_assortativity.png"):
    fig, axes = plt.subplots(2, len(ATTRIBUTES), figsize=(4 * len(ATTRIBUTES), 7))
    for j, (attr, title) in enumerate(ATTRIBUTES.items()):
        ax = axes[0, j]
        ax.scatter(df["n"], df[attr], s=18, alpha=0.8)
        ax.set_xscale("log")
        ax.axhline(0, color="red", ls="--", lw=1, label="no assortativity")
        ax.set(xlabel="network size n", ylabel="assortativity", title=title)
        ax.legend(fontsize=8)
        ax = axes[1, j]
        ax.hist(df[attr].dropna(), bins=15, alpha=0.8, edgecolor="white")
        ax.axvline(0, color="red", ls="--", lw=1)
        ax.axvline(df[attr].mean(), color="black", lw=1.2, label=f"mean = {df[attr].mean():.3f}")
        ax.set(xlabel="assortativity", ylabel="number of networks")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150)


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else None
    df = compute_all(data_dir)
    df.to_csv("../results/q3_assortativity.csv", index=False)
    print(df[list(ATTRIBUTES)].describe().round(3).to_string())
    plot(df)
