'''
This file looks at which detection events fire together (p_ij) in the repetition code runs.

For every encoded circuit we compute p_ij from:
1. the hardware shots (the saved job in data/raw/)
2. Noisy Aer with the "independent" preset (no crosstalk)
3. Noisy Aer with the "full" preset (independent + crosstalk)

Every pair of events is labelled by the edge of the matching graph that joins it
(space, time or diagonal), or "off_graph" if no single error in our model should flip both.
If the noise is the kind the decoder assumes, only graph pairs should have a big p_ij.

To know what counts as significant, each event's column is shuffled on its own, which keeps how often
each event fires but breaks any correlation, and recompute p_ij. The 99th percentile of that
is the shot-noise threshold.
'''
import argparse
import glob
import json
import os
import warnings

import numpy as np
from qiskit_ibm_runtime.fake_provider import FakeNighthawk

import decode
import noise
from analyzeRepetitionCode import circuitName, outPath, pickTag, presetsFor, rebuild
from correlations import detectionEvents, pairwiseP

# The two presets we compare, so the difference is just the crosstalk
SIM_PRESETS = ("independent", "full")

# How many shuffles to use for the shot-noise threshold
NUM_SHUFFLES = 20

# How many of the biggest off-graph pairs to save per circuit
TOP_N = 10


def eventLabels(m):
    """Name every detection event like r1c0 (round 1, check 0), in the same order as detectionEvents."""
    nChecks = len(m["checks"])
    return [f"r{r}c{i}" for r in range(m["rounds"] + 1) for i in range(nChecks)]


def edgeKinds(m):
    """Dict of (u, v) -> "space"/"time"/"diagonal" for every pair joined by an edge."""
    kinds = {}
    for e in decode.buildEdges(m):
        #Boundary edges only touch one event, so they aren't a pair
        if e.v is decode.BOUNDARY:
            continue
        kinds[(min(e.u, e.v), max(e.u, e.v))] = e.kind
    return kinds


def shuffleThreshold(events, seed=1):
    """99th percentile of p_ij once every correlation is shuffled away, so we know the shot noise."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(events.shape[1], 1)
    nullValues = []
    for _ in range(NUM_SHUFFLES):
        #Shuffle each column by itself, the event rates stay the same but pairs become independent
        shuffled = np.column_stack([rng.permutation(col) for col in events.T])
        nullValues.append(pairwiseP(shuffled)[iu])
    return float(np.percentile(np.concatenate(nullValues), 99))


def checkQubit(m, phys, i):
    #Physical qubit of ancilla i (the data qubits come first in the layout)
    return phys[m["distance"] + i]


def analyze(memory, m, phys):
    """p_ij for one circuit, plus a summary of graph vs off-graph pairs."""
    events = detectionEvents(memory, m)
    pij = pairwiseP(events)
    labels = eventLabels(m)
    kinds = edgeKinds(m)
    threshold = shuffleThreshold(events)
    nChecks = len(m["checks"])

    #Sort every pair into the edge it sits on, or off_graph
    groups = {"space": [], "time": [], "diagonal": [], "off_graph": []}
    offGraph = []
    n = pij.shape[0]
    for u in range(n):
        for v in range(u + 1, n):
            kind = kinds.get((u, v), "off_graph")
            groups[kind].append(float(pij[u, v]))
            if kind == "off_graph":
                offGraph.append((float(pij[u, v]), u, v))

    #Mean and max p_ij for each kind of pair
    summary = {}
    for kind, vals in groups.items():
        summary[kind] = {
            "numPairs": len(vals),
            "mean": float(np.mean(vals)) if vals else None,
            "max": float(np.max(vals)) if vals else None,
        }
    summary["off_graph"]["numAboveThreshold"] = sum(p > threshold for p, _, _ in offGraph)

    # Biggest off-graph pairs, with the ancillas they belong to so we can find them on the chip
    offGraph.sort(reverse=True)
    top = []
    for p, u, v in offGraph[:TOP_N]:
        top.append({
            "events": [labels[u], labels[v]],
            "ancillaQubits": [checkQubit(m, phys, u % nChecks), checkQubit(m, phys, v % nChecks)],
            "pij": p,
            "aboveThreshold": p > threshold,
        })

    return {
        "threshold": threshold,
        "eventRates": [float(x) for x in events.mean(axis=0)],   # <x_i> for each event
        "summary": summary,
        "topOffGraph": top,
        "pij": np.round(pij, 6).tolist(),
    }


def save(path, data):
    #Make the folder if it isn't there yet, then write it out
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {path}")


if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description="Pairwise correlations p_ij for the repetition code.")
    p.add_argument("hardware_file", nargs="?", help="saved hardware run (default: newest in data/raw/)")
    p.add_argument("--no-sim", action="store_true", help="skip the noisy simulations")
    p.add_argument("--tag", help="add this to the output file name (measure_2 runs get 'meas2')")
    args = p.parse_args()

    #Use the file given, or the newest hardware run
    hwPath = args.hardware_file or sorted(glob.glob("data/raw/repetition_hw_*.json"))[-1]
    with open(hwPath) as f:
        record = json.load(f)
    shots = record["shots"]
    tag = pickTag(record, args.tag)
    print(f"Hardware file: {hwPath} ({shots} shots)")

    #A measure_2 run also gets compared with full using rensselaer's shorter measure/reset times
    presets = presetsFor(record)
    simPresets = list(SIM_PRESETS) + (["full_meas2"] if "full_meas2" in presets else [])

    #Rebuild the circuits on the hardware qubits, only needed for the simulations
    backend = FakeNighthawk()
    transpiled = None if args.no_sim else rebuild(record, backend)

    out = {"hardware_file": hwPath, "job_id": record.get("job_id"), "shots": shots,
           "rounds": record["rounds"], "numShuffles": NUM_SHUFFLES, "circuits": {}}

    for k, r in enumerate(record["runs"]):
        m = r["metadata"]
        #The unencoded qubit has no syndrome, so there is nothing to correlate
        if m["code"] != "repetition":
            continue
        name = circuitName(m)
        phys = r["physical_qubits"]
        entry = {"check": m["check"], "distance": m["distance"], "initState": m["initState"],
                 "physical_qubits": phys, "events": eventLabels(m)}

        entry["hardware"] = analyze(r["memory"], m, phys)

        #Same circuit and qubits in the simulator, with and without crosstalk
        if transpiled is not None:
            for preset in simPresets:
                memory = noise.run(transpiled[k], backend, presets[preset],
                                   shots=shots, seed=1, memory=True)
                entry[preset] = analyze(memory, m, phys)

        out["circuits"][name] = entry
        print(f"  {name} done")

    save(outPath("correlations", tag), out)

    #Quick summary so we don't have to open the file
    sources = ["hardware"] + ([] if args.no_sim else simPresets)
    print(f"\n{'circuit':10s} {'source':12s} {'space':>8s} {'time':>8s} {'diag':>8s} "
          f"{'off(max)':>9s} {'thresh':>8s} {'off>thr':>8s}")
    for name, entry in out["circuits"].items():
        for src in sources:
            s = entry[src]["summary"]
            mean = lambda kind: s[kind]["mean"] if s[kind]["mean"] is not None else float("nan")
            nOff = f"{s['off_graph']['numAboveThreshold']}/{s['off_graph']['numPairs']}"
            print(f"{name:10s} {src:12s} {mean('space'):8.4f} {mean('time'):8.4f} "
                  f"{mean('diagonal'):8.4f} {s['off_graph']['max']:9.4f} "
                  f"{entry[src]['threshold']:8.4f} {nOff:>8s}")
