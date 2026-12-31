import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from walkthrough import OUT

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#a3b5c4", "text.color": "#102c42",
                     "axes.labelcolor": "#344b60", "font.size": 10})


def draw(ax, points, labels, visits):
    groups = sorted(set(labels)-{-1}, key=lambda i: visits[labels == i].mean())
    for i, color, marker in zip(groups, ["#007e79", "#5252ac", "#d36615", "#b43c72"], "oDs^"):
        ax.scatter(*points[labels == i].T, c=color, marker=marker, s=54,
                   edgecolors="white", linewidths=.6, alpha=.9)
    if -1 in labels:
        ax.scatter(*points[labels == -1].T, c="#252e39", marker="x", s=64, linewidths=2)
    ax.set_axisbelow(True)
    ax.grid(color="#e4eaf0")
    ax.margins(.1)


def plots(x, labels, coords, variance):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), sharex=True, sharey=True)
    fig.subplots_adjust(top=.83, hspace=.34, left=.1, bottom=.1, right=.97, wspace=.1)
    fig.text(.1, .94, "Monthly shopping patterns", weight="bold", fontsize=19)
    fig.text(.1, .895, "30 fictional records    /    Colors ordered by mean visits within each panel    /    × marks noise")
    for ax, (name, ids) in zip(axes.flat, labels.items()):
        draw(ax, x, ids, x[:, 0])
        ax.set_title(f"{name}    •    {len(set(ids)-{-1})} groups, {sum(ids==-1)} noise",
                     loc="left", weight="bold", fontsize=11)
        ax.set_xticks([0, 5, 10, 15, 20])
    for ax in axes[:, 0]:
        ax.set_ylabel("Spending (INR)")
    for ax in axes[1]:
        ax.set_xlabel("Visits per month")
    fig.savefig(OUT / "clusters.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.subplots_adjust(top=.81, bottom=.13, left=.13, right=.94)
    fig.text(.12, .92, "Shopping records in PCA coordinates", fontsize=17, weight="bold")
    fig.text(.12, .865, "DBSCAN at radius 0.45    /    Three groups    /    × marks noise")
    draw(ax, coords, labels["DBSCAN 0.45"], x[:, 0])
    ax.set_xlabel(f"PC1 ({variance[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({variance[1]:.1%} of variance)")
    ax.set_aspect("equal", adjustable="datalim")
    fig.savefig(OUT / "pca.png", dpi=160)
    plt.close(fig)
