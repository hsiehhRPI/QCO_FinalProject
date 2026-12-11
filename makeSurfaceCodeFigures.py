import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HW = "analysis/Hardware.json"
NOISY = "analysis/noisyAer.json"
NOISELESS = "analysis/noiselessAer.json"
OUT = "report"
SHOTS = 2048   # the biggest run, the one we report

DISTANCES = [3, 5]
TYPES = {"rotated": ("R", r"Rotated"), "unrotated": ("U", r"Unrotated")}
STATES = {"0": ("0", r"$|0\rangle_L$", "numZErr"),
          "+": ("plus", r"$|+\rangle_L$", "numXErr")}
PRESETS = ["ideal", "gate_only", "readout_only", "idle_only", "crosstalk_only",
           "independent", "full", "full_short_meas"]
PRESET_LABELS = ["ideal", "gate", "readout", "idle", "crosstalk",
                 "indep.", "full", "full+m2", "hardware"]

#Same red/blue colors as the repetition figures so the report looks like one thing
BLUE, RED, GRAY = "#2166ac", "#b2182b", "#8a8a8a"
DIST_COLORS = ["#b2182b", "#2166ac"]   # d = 3 red, d = 5 blue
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


def hwName(kind, d, state):
    #Hardware file calls them RSCD3_0, USCD5_plus, ...
    return f"{TYPES[kind][0]}SCD{d}_{STATES[state][0]}"
def simName(kind, d, state):
    #The simulations call them R3_0, U5_+, ...
    return f"{TYPES[kind][0]}{d}_{state}"
def failures(entry, state):
    #Number of shots where the logical value we care about came out wrong
    return int(entry["logicalErrors"][STATES[state][2]])
def simFailures(noisy, kind, d, state, preset):
    #Fifi's noisyAer.json keeps every preset inside each circuit's entry,
    #as "<preset>_logicalErrors"
    entry = noisy[f"{simName(kind, d, state)}_{preset}"]
    return int(entry[f"{preset}_logicalErrors"][STATES[state][2]])


def rate(n, shots):
    p = n / shots
    return p, np.sqrt(p * (1 - p) / shots)


def save(fig, name):
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    fig.savefig(f"{OUT}/figures/{name}.png")
    plt.close(fig)
    print(f"wrote {OUT}/figures/{name}.png")


def sanityCheck(noiseless, noisy):
    """Make sure the files look right before we plot them."""
    for shots, run in noiseless.items():
        if not shots.isdigit():
            continue
        for kind in TYPES:
            for d in DISTANCES:
                for state in STATES:
                    n = failures(run[simName(kind, d, state)], state)
                    if n != 0:
                        print(f"WARNING: noiseless {simName(kind, d, state)} has {n} failures "
                              f"at {shots} shots, the decoder or the metric is off")
    #The ideal preset is noiseless too, so it should also give 0
    run = noisy[str(SHOTS)]
    for kind in TYPES:
        for d in DISTANCES:
            for state in STATES:
                n = simFailures(run, kind, d, state, "ideal")
                if n != 0:
                    print(f"WARNING: ideal preset {simName(kind, d, state)} has {n} failures")


def hardwareFigure(hw, noisy, shots):
    """Logical error rate vs distance: hardware (solid) and the full noise model (dashed)."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for ax, (state, (_, title, _)) in zip(axes, STATES.items()):
        for (kind, (_, label)), color, marker, dx in zip(TYPES.items(), [BLUE, RED],
                                                         ["o", "s"], [-0.04, 0.04]):
            x = np.array(DISTANCES) + dx
            hwPts = [rate(failures(hw[hwName(kind, d, state)], state), shots) for d in DISTANCES]
            simPts = [rate(simFailures(noisy, kind, d, state, "full"), shots) for d in DISTANCES]
            y, se = np.array(hwPts).T
            ax.errorbar(x, y, yerr=se, color=color, lw=1.5, marker=marker, ms=5,
                        capsize=2, elinewidth=1, label=f"{label}, hardware")
            ys, _ = np.array(simPts).T
            ax.plot(x, ys, color=color, lw=1, ls="--", marker=marker, ms=4,
                    mfc="white", label=f"{label}, full model")
        #Above this line the decoder is doing no better than guessing
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
        ax.text(DISTANCES[0] - 0.15, 0.5, "random guess", va="bottom", fontsize=6, color=INK2)
        ax.set_ylim(0, 0.6)
        ax.set_xlim(DISTANCES[0] - 0.4, DISTANCES[-1] + 0.4)
        ax.set_xticks(DISTANCES)
        ax.set_xlabel("code distance $d$")
        ax.set_title(title)
    axes[0].set_ylabel("logical error rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "sc_hardware_vs_distance")


def ablationFigure(noisy, hw):
    """Failures per preset, rows = rotated/unrotated, columns = |0>/|+>."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.6), sharey=True, sharex=True)
    width = 0.38
    x = np.arange(len(PRESET_LABELS))
    for row, (kind, (_, kindLabel)) in enumerate(TYPES.items()):
        for col, (state, (_, stateLabel, _)) in enumerate(STATES.items()):
            ax = axes[row, col]
            for k, (d, color) in enumerate(zip(DISTANCES, DIST_COLORS)):
                counts = [simFailures(noisy, kind, d, state, p) for p in PRESETS]
                counts.append(failures(hw[hwName(kind, d, state)], state))
                ax.bar(x + (k - 0.5) * width, counts, width * 0.9, color=color, label=f"$d={d}$")
            #Shade the hardware group so it reads as a different kind of bar
            ax.axvspan(len(PRESETS) - 0.5, len(PRESETS) + 0.5, color="#f3f3f3", zorder=0,
                       label="hardware (shaded)")
            ax.axhline(SHOTS / 2, color=INK2, lw=0.8, ls=":", label="random guess")
            ax.set_title(f"{kindLabel}, {stateLabel}")
            ax.grid(axis="x", visible=False)
            ax.set_xticks(x)
            ax.set_xticklabels(PRESET_LABELS, rotation=45, ha="right")
        axes[row, 0].set_ylabel(f"failures per {SHOTS} shots")
    #Legend above all four panels, with the hardware shading and the guess line in it
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    save(fig, "sc_noise_ablation")


def shotsFigure(hwRecord):
    """Hardware error rate at each shot count, to show the numbers have settled."""
    shotList = sorted(int(k) for k in hwRecord if k.isdigit())
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    styles = [(kind, d, color, marker)
              for kind, marker in zip(TYPES, ["o", "s"])
              for d, color in zip(DISTANCES, DIST_COLORS)]
    for ax, (state, (_, title, _)) in zip(axes, STATES.items()):
        for kind, d, color, marker in styles:
            pts = [rate(failures(hwRecord[str(s)][hwName(kind, d, state)], state), s) for s in shotList]
            y, se = np.array(pts).T
            ls = "-" if kind == "rotated" else "--"
            ax.errorbar(shotList, y, yerr=se, color=color, ls=ls, marker=marker, ms=4,
                        capsize=2, elinewidth=1, label=f"{TYPES[kind][1]}, $d={d}$")
        ax.set_xscale("log", base=2)
        ax.set_xticks(shotList)
        ax.set_xticklabels([str(s) for s in shotList])
        ax.set_ylim(0, 0.6)
        ax.set_xlabel("shots")
        ax.set_title(title)
    axes[0].set_ylabel("logical error rate (hardware)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.1))
    save(fig, "sc_vs_shots")


def fmtRate(n, shots):
    #Rate and standard error in the 1e-2 units we use in the tables
    #(surface code rates are much bigger than the repetition code ones)
    p, se = rate(n, shots)
    return f"{1e2 * p:.1f} $\\pm$ {1e2 * se:.1f}"


if __name__ == '__main__':
    hwRecord = load(HW)
    noisyRecord = load(NOISY)
    noiselessRecord = load(NOISELESS)
    sanityCheck(noiselessRecord, noisyRecord)

    hw = hwRecord[str(SHOTS)]
    noisy = noisyRecord[str(SHOTS)]

    hardwareFigure(hw, noisy, SHOTS)
    ablationFigure(noisy, hw)
    shotsFigure(hwRecord)
