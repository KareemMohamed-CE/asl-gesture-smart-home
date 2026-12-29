"""Figures of the evaluation section. Reads only recorded results. Usage: python figures/figs_new.py [PREVIEW_DIR]"""
import json, os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "results_recognizer")); import analysis_stored as R, final_scores as F, extra_scores as X
prev = sys.argv[1] if len(sys.argv) > 1 else None; L = R.L; ink, mut, grid = "#1f1f1e", "#5c5b57", "#e4e3df"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "font.size": 8, "text.color": ink, "axes.labelcolor": ink, "xtick.color": mut, "ytick.color": mut, "axes.edgecolor": "#b9b8b2", "axes.linewidth": .6})
def save(f, n, **k):
    f.savefig(os.path.join(here, n + ".pdf"), **k)
    if prev: f.savefig(os.path.join(prev, n + ".png"), dpi=200, **k)

# accuracy per held-out signer
acc = {m: F.NEW[m]["acc"] for m in ("both", "image", "landmark")}
fig, ax = plt.subplots(figsize=(3.45, 2.05)); x = np.r_[np.arange(5), 5.35]
for m, n, c, mk, z, dx in (("landmark", "Landmark classifier", "#00b894", "^", 2, .13), ("image", "Image network", "#f47230", "s", 3, -.13), ("both", "Combined", "#257de0", "o", 4, 0)):
    v = 100 * np.r_[acc[m], np.mean(acc[m])]; ax.plot(x + dx, v, ls="none", marker=mk, ms=6.4, color=c, markeredgecolor="white", markeredgewidth=.8, label=n, zorder=z)
    if m == "both": [ax.annotate(f"{q:.1f}", (a, q), (0, 5.5), textcoords="offset points", ha="center", fontsize=7.5) for a, q in zip(x, v)]
ax.axvline(4.68, color=grid, lw=.8); ax.set_xticks(x, [*"ABCDE", "Mean"]); ax.set_xlim(-.45, 5.85); ax.set_ylim(74, 98); ax.set_yticks([75, 80, 85, 90, 95]); ax.set_xlabel("Signer left out of training"); ax.set_ylabel("Accuracy (%)")
ax.grid(axis="y", color=grid, lw=.5); ax.set_axisbelow(True); ax.tick_params(length=0); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]
h, l = ax.get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, fontsize=8, handletextpad=.1, columnspacing=1.1, bbox_to_anchor=(.53, -.02)); fig.tight_layout(pad=.3, rect=(0, .085, 1, 1)); save(fig, "SignerAccuracy")

# correct commands against false commands when the threshold varies (single images of people not seen in training)
C = json.load(open(os.path.join(here, "..", "results_recognizer", "final_table.json")))["CURVE"]; fig, ax = plt.subplots(figsize=(3.45, 2.35))
for m, n, c, mk, z in (("landmark", "Landmark classifier", "#00b894", "^", 2), ("image", "Image network", "#f47230", "s", 3), ("both", "Combined", "#257de0", "o", 4)):
    x, y = (100 * np.array(C[m + "/new"][k]) for k in ("other", "correct")); ax.plot(x, y, color=c, lw=1.6, zorder=z, solid_capstyle="round"); ax.plot(x[80], y[80], ls="none", marker=mk, ms=6.8, color=c, markeredgecolor="white", markeredgewidth=.8, zorder=z + 3)
    ax.plot([], [], color=c, lw=1.6, marker=mk, ms=6, markeredgecolor="white", markeredgewidth=.8, label=n)
    dx, dy, ha = {"both": (7, -9, "left"), "image": (2, -11, "center"), "landmark": (7, -7, "left")}[m]; ax.annotate(f"{y[80]:.1f}%", (x[80], y[80]), (dx, dy), textcoords="offset points", fontsize=7.5, ha=ha)
ax.set_xlim(-.04, 2.75); ax.set_ylim(48, 101); ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.set_xticks([0, .5, 1, 1.5, 2, 2.5]); ax.set_xlabel("False commands (% of images of other letters)"); ax.set_ylabel("Correct commands (%)")
ax.grid(color=grid, lw=.5); ax.set_axisbelow(True); ax.tick_params(length=0); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]
h, l = ax.get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=1.3, handletextpad=.4, columnspacing=1.1, bbox_to_anchor=(.53, -.02)); fig.tight_layout(pad=.3, rect=(0, .075, 1, 1)); save(fig, "CommandTradeoff")

# confusion matrices of the combined model
d = json.load(open(os.path.join(here, "..", "results_recognizer", "cm_new_people.json"))); N = sum(np.array(v) for v in d.values()); M = np.array([[int(v) for v in r.split()] for r in R.CM_MAIN.split("\n")]); assert N.sum() == 65774 and M.sum() == 5 * 28437
cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9ec5f4", "#257de0", "#0d366b"]); fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.75), sharey=True)
for a, C, n in zip(ax, (N, M), ("People not seen in training", "Test part of the main dataset")):
    P = 100 * C / C.sum(1, keepdims=True); im = a.pcolormesh(P, cmap=cm, vmin=0, vmax=100, edgecolors="#efeeea", linewidth=.3); a.set_aspect("equal")
    [a.text(j + .5, i + .53, f"{P[i, j]:.0f}", ha="center", va="center", fontsize=5, color="white" if P[i, j] > 50 else ink) for i in range(24) for j in range(24) if P[i, j] >= 1]
    a.set_xticks(np.arange(24) + .5, L, fontsize=6.5); a.set_yticks(np.arange(24) + .5, L, fontsize=6.5); a.tick_params(length=0); a.set_title(n, fontsize=8.5); a.set_xlabel("Predicted letter")
ax[0].invert_yaxis(); ax[0].set_ylabel("True letter"); fig.tight_layout(pad=.4); c = fig.colorbar(im, ax=ax, fraction=.02, pad=.015); c.set_label("Percent of the true letter"); c.outline.set_visible(False); save(fig, "ConfusionMatrixCombined", bbox_inches="tight", pad_inches=.02)

# error rate per letter and left-out signer (combined model); control gestures in bold
fig, ax = plt.subplots(figsize=(3.45, 1.32)); E = np.array([100 * (1 - np.diag(np.array(d[q])) / np.array(d[q]).sum(1)) for q in "ABCDE"])
im = ax.pcolormesh(E, cmap=cm, vmin=0, vmax=100, edgecolors="#dcdbd6", linewidth=.4)
[ax.text(j + .5, i + .54, f"{E[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if E[i, j] > 60 else ink) for i in range(5) for j in range(24) if E[i, j] >= 5]
ax.set_xticks(np.arange(24) + .5, L, fontsize=7.5); ax.set_yticks(np.arange(5) + .5, "ABCDE", fontsize=7.5); ax.tick_params(length=0, pad=2); ax.invert_yaxis(); ax.set_xlabel("True letter", labelpad=1.5); ax.set_ylabel("Left-out signer", labelpad=2)
[(t.set_fontweight("bold"), t.set_color(ink)) for t in ax.get_xticklabels() if t.get_text() in "ABLV"]; [q.set_visible(False) for q in ax.spines.values()]
fig.tight_layout(pad=.3); save(fig, "LettersBySigner")

# accuracy on a left-out signer against the number of other signers in the training data (small marks: the five left-out signers, lines: means)
if all(X.complete(p, 0) for p in ("one", "two")):
    fig, ax = plt.subplots(figsize=(3.45, 2.05)); n = np.array([1, 2, 4])
    for m, name, c, mk, z, dx in (("landmark", "Landmark classifier", "#00b894", "^", 2, .07), ("image", "Image network", "#f47230", "s", 3, -.07), ("both", "Combined", "#257de0", "o", 4, 0)):
        v = 100 * np.array([X.get("one", 0, m), X.get("two", 0, m), F.NEW[m]["acc"]]); y = v.mean(1)
        ax.plot(np.repeat(n + dx, 5), v.ravel(), ls="none", marker=mk, ms=2.6, color=c, alpha=.4, markeredgewidth=0, zorder=1); ax.plot(n, y, color=c, lw=1.6, marker=mk, ms=6.4, markeredgecolor="white", markeredgewidth=.8, label=name, zorder=z)
        if m == "both": [ax.annotate(f"{q:.1f}", (a, q), o, textcoords="offset points", ha="center", va="center", fontsize=7.5, zorder=9) for a, q, o in zip(n, y, ((15, -5), (-13, 9), (-13, 9)))]
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlim(.75, 4.25); ax.set_ylim(50, 100); ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.set_xlabel("Other signers in the training data"); ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", color=grid, lw=.5); ax.set_axisbelow(True); ax.tick_params(length=0); [ax.spines[q].set_visible(False) for q in ("top", "right", "left")]
    h, l = ax.get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=1.3, handletextpad=.4, columnspacing=1.1, bbox_to_anchor=(.53, -.02)); fig.tight_layout(pad=.3, rect=(0, .085, 1, 1)); save(fig, "NumberOfSigners")
