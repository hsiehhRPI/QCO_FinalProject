import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HW = "analysis/repetition_meas2_Hardware.json"
NOISY = "analysis/repetition_meas2_noisyAer.json"
CORR = "analysis/repetition_meas2_correlations.json"
OUT = "report"

DISTANCES = [3, 5, 7]
CODES = {"ZZ": ("ZZ{}_0", r"Bit-flip (ZZ), $|0\rangle_L$"),
         "XX": ("XX{}_plus", r"Phase-flip (XX), $|+\rangle_L$")}
#full_short_meas came out identical to full, so we leave it out
PRESETS = ["ideal", "gate_only", "readout_only", "idle_only", "crosstalk_only",
           "independent", "full", "full_meas2"]
PRESET_LABELS = ["ideal", "gate", "readout", "idle", "crosstalk",
                 "indep.", "full", "full+m2", "hardware"]

#Colors: red/blue everywhere, gray for the unencoded baseline
BLUE, RED, GRAY = "#2166ac", "#b2182b", "#8a8a8a"
DIST_COLORS = ["#b2182b", "#7b3f8c", "#2166ac"]   # d = 3, 5, 7 red to blue
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def load(path):
    with open(path) as f:
        return json.load(f)


def errs(entry):
    #Pull the numbers out of circuit's result
    e = entry["logicalErrors"]
    return e["numErr"], e["logErrRate"], e["stdErr"], e.get("numErrMajority")


def save(fig, name):
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    fig.savefig(f"{OUT}/figures/{name}.png")
    plt.close(fig)
    print(f"wrote {OUT}/figures/{name}.png")


def hardwareFigure(hw, shots):
    """Logical error rate vs distance on hardware: MWPM, majority vote, unencoded."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    floor = 1 / shots   # where we draw circuits that had zero failures
    for ax, (check, (fmt, title)) in zip(axes, CODES.items()):
        rows = {"MWPM": [], "majority vote": [], "unencoded": []}
        for d in DISTANCES:
            n, rate, se, nMaj = errs(hw[fmt.format(d)])
            un, urate, use, _ = errs(hw["U_" + fmt.format(d)])
            rows["MWPM"].append((n, rate, se))
            rows["majority vote"].append((nMaj, nMaj / shots, np.sqrt(nMaj / shots * (1 - nMaj / shots) / shots)))
            rows["unencoded"].append((un, urate, use))
        for (label, pts), color, marker, dx in zip(rows.items(), [BLUE, RED, GRAY], ["o", "s", "^"], [-0.12, 0, 0.12]):
            x = np.array(DISTANCES) + dx
            y = np.array([p[1] for p in pts])
            se = np.array([p[2] for p in pts])
            zero = y == 0
            ax.plot(x, np.where(zero, np.nan, y), color=color, lw=1.5, marker=marker, ms=5, label=label)
            ax.errorbar(x[~zero], y[~zero], yerr=se[~zero], fmt="none", ecolor=color, elinewidth=1, capsize=2)
            #Zero failures can't go on a log axis, so show them as an open marker at 1/shots
            if zero.any():
                ax.scatter(x[zero], np.full(zero.sum(), floor), marker=marker, s=25,
                           facecolors="white", edgecolors=color, linewidths=1.2, zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(floor / 3, 0.5)
        ax.set_xticks(DISTANCES)
        ax.set_xlabel("code distance $d$")
        ax.set_title(title)
    axes[0].set_ylabel("logical error rate")
    #Legend above both panels so it doesn't sit on the unencoded line
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "rep_hardware_vs_distance")


def ablationFigure(noisy, hw):
    """Failures per preset for each distance, with hardware on the end for comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
    width = 0.26
    x = np.arange(len(PRESET_LABELS))
    for ax, (check, (fmt, title)) in zip(axes, CODES.items()):
        for k, (d, color) in enumerate(zip(DISTANCES, DIST_COLORS)):
            name = fmt.format(d)
            counts = [errs(noisy[f"{name}_{p}"])[0] for p in PRESETS] + [errs(hw[name])[0]]
            ax.bar(x + (k - 1) * width, counts, width * 0.9, color=color, label=f"$d={d}$")
        #Shade the hardware group so it reads as a different kind of bar
        ax.axvspan(len(PRESETS) - 0.5, len(PRESETS) + 0.5, color="#f3f3f3", zorder=0,
                   label="hardware (shaded)")
        ax.set_xticks(x)
        ax.set_xticklabels(PRESET_LABELS, rotation=45, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("logical failures (MWPM) per 5000 shots")
    #Legend above both panels, with the hardware shading in it too
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    save(fig, "rep_noise_ablation")


def heatmapFigure(corr):
    """p_ij between detection events, hardware next to the full (meas_2) noise model."""
    names = ["ZZ7_0", "XX7_plus"]
    sources = [("hardware", "hardware"), ("full_meas2", "full model (meas_2)")]
    vmax = 0.02   # one XX7 hardware pair is ~0.09, we clip so the rest is visible
    #p_ij is never negative here, so we only need the blue half of the red/blue map
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blueHalf", plt.get_cmap("RdBu")(np.linspace(0.5, 1, 256)))
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.0))
    fig.subplots_adjust(wspace=0.25, hspace=0.35)
    for row, name in enumerate(names):
        c = corr["circuits"][name]
        nAnc = c["distance"] - 1
        nEv = len(c["events"])
        for col, (src, label) in enumerate(sources):
            ax = axes[row, col]
            pij = np.array(c[src]["pij"], dtype=float)
            np.fill_diagonal(pij, np.nan)   # diagonal is just the event rate, not a correlation
            im = ax.imshow(np.clip(pij, 0, None), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            #Lines between rounds so you can see space vs time correlations
            for b in range(nAnc, nEv, nAnc):
                ax.axhline(b - 0.5, color=GRAY, lw=0.6)
                ax.axvline(b - 0.5, color=GRAY, lw=0.6)
            ticks = [r * nAnc + (nAnc - 1) / 2 for r in range(nEv // nAnc)]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"r{r}" for r in range(len(ticks))])
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"r{r}" for r in range(len(ticks))])
            ax.grid(False)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            nAbove = c[src]["summary"]["off_graph"]["numAboveThreshold"]
            nPairs = c[src]["summary"]["off_graph"]["numPairs"]
            ax.set_title(f"{name.split('_')[0]}, {label}\n{nAbove}/{nPairs} off-graph pairs above thr.",
                         fontsize=8)
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, extend="max", pad=0.03)
    cbar.set_label("$p_{ij}$ (clipped at 0.02)")
    cbar.outline.set_visible(False)
    save(fig, "rep_correlation_heatmaps")


def fmtRate(n, shots):
    #Rate and standard error in the 1e-3 units we use in the tables
    p = n / shots
    se = np.sqrt(p * (1 - p) / shots)
    return f"{1e3 * p:.1f} $\\pm$ {1e3 * se:.1f}"


if __name__ == '__main__':
    hwRecord = load(HW)
    shots = hwRecord["shots"]
    hw = hwRecord[str(shots)]
    noisy = load(NOISY)[str(shots)]
    corr = load(CORR)

    hardwareFigure(hw, shots)
    ablationFigure(noisy, hw)
    heatmapFigure(corr)
