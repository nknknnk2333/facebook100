import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"dorm": "Dorm", "major_index": "Major", "gender": "Gender", "year": "Year"}
METHODS = ["Majority class", "Label propagation", "GCN", "GCN + known labels as input"]


def main():
    df = pd.read_csv("../results/q5_label_recovery.csv")
    for net in df.network.unique():
        sub = df[df.network == net]
        for metric in ["accuracy", "mae", "f1_weighted"]:
            t = sub.pivot_table(index=["method", "attribute"], columns="fraction", values=metric, aggfunc="mean").round(3)
            print(f"\n=== {net} {metric}\n{t.to_string()}")
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharey="col")
    for r, net in enumerate(["Caltech36", "Johns Hopkins55"]):
        for c, attr in enumerate(NAMES):
            ax = axes[r, c]
            s = df[(df.network == net) & (df.attribute == attr)]
            for m, mk in zip(METHODS, "osD^"):
                g = s[s.method == m].groupby("fraction")["accuracy"]
                ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values, marker=mk, capsize=3, label=m)
            ax.set(title=f"{net.rstrip('0123456789')} \u2014 {NAMES[attr]}", xlabel="fraction of labels removed", ylim=(0, 1))
            if c == 0:
                ax.set_ylabel("accuracy on removed labels")
    axes[0, 0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("../figures/q5_label_recovery.png", dpi=150)


if __name__ == "__main__":
    main()
