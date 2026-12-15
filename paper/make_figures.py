"""Figures of the manuscript, drawn only from the saved result records.  python paper/make_figures.py"""
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, "..", "research", "results"), os.path.join(HERE, "figures")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def rows(*path):
    with open(os.path.join(RES, *path)) as f:
        return [json.loads(x) for x in f]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def seeds(recs, test):
    v = [r["macro_f1"] for r in recs if test(r) and str(r["calib_seed"]) in "012"]
    assert len(v) == 3, len(v)
    return np.array(v)


def calibration():
    p2, p3, ab = rows("phase2", "classical.jsonl"), rows("phase3", "cv.jsonl"), rows("phase5", "ablations.jsonl")
    ks = (0, 2, 5, 10, 20)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    spec = [("SVM, plain + graph", p2, lambda r: r["features"] == "both" and r["classifier"] == "SVM", "abl_svm_m0-5_"),
            ("Frozen WavLM Base+", p3, lambda r: r["model"] == "WavLM-base_plus", "abl_wavlm-base_plus_m0-5_")]
    for ax, (title, base, sel, pre) in zip(axes, spec):
        a = [seeds(base, lambda r: sel(r) and r["protocol"] == "A" and r["k"] == k) for k in ks]
        b = [a[0]] + [seeds(ab, lambda r: r["id"].startswith(f"{pre}A_k{k}_")) for k in ks[1:]]
        for v, c, m, lab in ((b, BLUE, "o", "Mean shrinkage (m0 = 5)"), (a, ORANGE, "s", "No mean shrinkage (m0 = 0)")):
            ax.errorbar(range(5), [x.mean() for x in v], [x.std() for x in v], color=c, marker=m, ms=6, lw=2,
                        capsize=2, label=lab)
        ax.axhline(a[0].mean(), color=MUTED, lw=0.8, ls=":")
        ax.set(title=title, xticks=range(5), xlabel="Calibration clips per speaker (k)")
        ax.set_xticklabels(ks)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, "fig1_calibration")


LANG = {"lolo_en": "English", "cafe": "French", "subesco": "Bangla", "emozionalmente": "Italian"}


def phase7():
    D = collections.defaultdict(list)
    for part in ("svm", "wavlm", "tgat", "within"):
        for r in rows("phase7", f"{part}.jsonl"):
            if str(r["calib_seed"]) in "012" and r["k"] == 0:
                D[r["target"], r["system"]].append(r)
    return D


def transfer(D):
    sysn = [("svm-plain", "SVM, plain (34)"), ("tgat", "Temporal GAT"), ("svm-graph", "SVM, graph (183)"),
            ("svm-egemaps", "SVM, eGeMAPS (88)"), ("svm-both", "SVM, plain + graph (217)"),
            ("wavlm-large_mlp", "Frozen WavLM Large")]
    f = lambda s: np.mean([np.mean([r["macro_f1"] for r in D[t, s]]) for t in LANG])  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    for i, (s, _) in enumerate(sysn):
        a, b = f(s), f(s + "@within")
        ax.plot([a, b], [i, i], color="#bdbdbd", lw=2, zorder=1)
        ax.scatter(a, i, s=55, color=BLUE, zorder=2, label="Language never seen in training" if i == 0 else None)
        ax.scatter(b, i, s=55, color=ORANGE, marker="s", zorder=2,
                   label="Same language, other speakers" if i == 0 else None)
        ax.text(a - 0.012, i, f"{a:.2f}", ha="right", va="center", fontsize=8)
        ax.text(b + 0.012, i, f"{b:.2f}", ha="left", va="center", fontsize=8)
    ax.set(yticks=range(len(sysn)), xlim=(0.15, 0.9), xlabel="Macro-F1, mean of four languages (k = 0)")
    ax.set_yticklabels([n for _, n in sysn], color=INK)
    c = np.mean([np.mean([r["macro_f1"] for r in rows("phase7", "control.jsonl")
                          if r["target"] == t and str(r["calib_seed"]) in "012"]) for t in LANG])
    ax.axvline(c, color=MUTED, lw=0.8, ls=":")
    ax.text(c - 0.006, 2.5, "shuffled labels", fontsize=7, color=MUTED, va="center", ha="right", rotation=90)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.03), ncol=2, fontsize=8)
    save(fig, "fig2_transfer")


def confusion(D):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    names = ["calm", "happy", "sad", "stressed"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3), sharey=True)
    for ax, (t, lab) in zip(axes, LANG.items()):
        C = sum(np.array(r["confusion"], float) for r in D[t, "wavlm-large_mlp"])
        C /= C.sum(1, keepdims=True)
        ax.imshow(C, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if C[i, j] > 0.6 else INK)
        ax.set(title=lab, xticks=range(4), yticks=range(4), xlabel="Predicted")
        ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_yticklabels(names)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("True")
    save(fig, "fig3_confusion")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    calibration()
    d7 = phase7()
    transfer(d7)
    confusion(d7)
