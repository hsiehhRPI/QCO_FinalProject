"""
The goal is to turn raw shots into a logical error rate by finding the most
likely set of errors behind the detection events (minimum-weight matching).

Only the repetition code and the unencoded baseline are supported so far,
surface code has its own.

Matching graph: each node is a detection event (r, i) = layer r, check i
(layer R comes from the final data). Each edge is one error that flips the
events at its ends:

    space    - data qubit j flips:           (r, j-1) -- (r, j)
    time     - ancilla i misread:            (r, i)   -- (r+1, i)
    diagonal - data j flips between the two CX layers; ancilla j-1 sees it
               this round, and ancilla j only next round:
                                             (r, j-1) -- (r+1, j)

The phase-flip code (XX) has the same graph, with Z errors instead of X.
Weights are log((1-p)/p): the same p everywhere by default, or measured
per edge from correlations.pairwiseP.

Typical use:

    import decode
    mem = noise.run(transpiled, backend, cfg, memory=True)
    res = decode.decode(mem, qc.metadata)
    res["logical_error_rate"], res["std_err"]
"""

from dataclasses import dataclass, replace
import math

import numpy as np

from circuits import splitShot
from correlations import detectionEvents

BOUNDARY = None


@dataclass(frozen=True)
class Edge:
    u: int               # detection event index
    v: int | None        # other event index, or BOUNDARY
    p: float             # probability of this error
    flipsLogical: bool   # does it flip the logical observable?
    kind: str            # "space", "time" or "diagonal"


# matching graph
def _nChecks(metadata):
    return len(metadata["checks"])


def _node(metadata, r, i):
    return r * _nChecks(metadata) + i       # same order as detectionEvents


def buildEdges(metadata, p: float = 1e-2) -> list[Edge]:
    """Every error in a repetition-code circuit, each with a probability p"""
    if metadata.get("code") != "repetition":
        raise ValueError("buildEdges only knows the repetition code layout")
    d = metadata["distance"]
    R = metadata["rounds"]
    if metadata["logical_data_qubits"] != [0]:
        raise ValueError("expected the logical observable to be data qubit 0")
    n = lambda r, i: _node(metadata, r, i)
    edges = []

    # space edges, in every layer including the final data readout
    for r in range(R + 1):
        edges.append(Edge(n(r, 0), BOUNDARY, p, True, "space"))
        for j in range(1, d - 1):
            edges.append(Edge(n(r, j - 1), n(r, j), p, False, "space"))
        edges.append(Edge(n(r, d - 2), BOUNDARY, p, False, "space"))

    # time + diagonal edges, between consecutive layers
    for r in range(R):
        for i in range(d - 1):
            edges.append(Edge(n(r, i), n(r + 1, i), p, False, "time"))
        for j in range(1, d - 1):
            edges.append(Edge(n(r, j - 1), n(r + 1, j), p, False, "diagonal"))

    return edges


# weights
def applyCorrelations(edges: list[Edge], pij: np.ndarray,
                      floor: float = 1e-6) -> list[Edge]:
    """Give each bulk edge the measured pij[u, v].
    Boundary edges keep their p: pairwiseP only sees pairs of events.
    Estimates of 0 (shot noise) are raised to floor so the edge stays usable."""
    out = []
    for e in edges:
        if e.v is BOUNDARY:
            out.append(e)
        else:
            out.append(replace(e, p=max(float(pij[e.u, e.v]), floor)))
    return out


def _weight(p):
    p = min(max(p, 1e-12), 0.5 - 1e-12)
    return math.log((1 - p) / p)


def makeMatching(metadata, edges: list[Edge] | None = None):
    """pymatching.Matching for the graph (default: buildEdges(metadata))."""
    import pymatching

    edges = edges if edges is not None else buildEdges(metadata)
    m = pymatching.Matching()
    for e in edges:
        faults = {0} if e.flipsLogical else set()
        if e.v is BOUNDARY:
            m.add_boundary_edge(e.u, fault_ids=faults, weight=_weight(e.p),
                                error_probability=e.p, merge_strategy="independent")
        else:
            m.add_edge(e.u, e.v, fault_ids=faults, weight=_weight(e.p),
                       error_probability=e.p, merge_strategy="independent")
    # every event must be a node, even if no edge touched it
    nEvents = (metadata["rounds"] + 1) * _nChecks(metadata)
    if m.num_detectors < nEvents:
        raise ValueError("matching graph is missing detection events")
    return m


# decoding
def decode(memory, metadata, pij: np.ndarray | None = None,
           edges: list[Edge] | None = None) -> dict:
    """Decode memory strings (Aer get_memory() / hardware format).

    pij   - optional pairwiseP matrix for the weights; take it from a
            different run than the one being decoded
    edges - optional custom edge list (e.g. from weights.py); overrides pij

    Returns logical_error_rate, std_err, shots, failures,
    raw_error_rate (majority vote / bare qubit) and corrected (per shot)."""
    expected = metadata["expected_logical"]
    code = metadata.get("code")

    # unencoded: nothing to decode
    if code == "unencoded":
        values = np.array([int(s.split()[0][-1]) for s in memory], dtype=np.uint8)
        return _summary(values, values, expected)

    if code != "repetition":
        raise ValueError(f"no decoder for code {code!r} yet")

    results = np.array([splitShot(s, metadata)[1] for s in memory], dtype=np.uint8)
    d = metadata["distance"]
    majority = (results.sum(axis=1) > d / 2).astype(np.uint8)

    if edges is None:
        edges = buildEdges(metadata)
        if pij is not None:
            edges = applyCorrelations(edges, pij)
    events = detectionEvents(memory, metadata)
    # the matcher predicts whether data qubit 0 ended up flipped
    flips = makeMatching(metadata, edges).decode_batch(events)[:, 0]
    corrected = results[:, 0] ^ flips.astype(np.uint8)
    return _summary(corrected, majority, expected)


def _summary(corrected, raw, expected):
    shots = len(corrected)
    failures = int((corrected != expected).sum())
    rate = failures / shots if shots else float("nan")
    return {
        "logical_error_rate": rate,
        "raw_error_rate": float((raw != expected).mean()) if shots else float("nan"),
        "shots": shots,
        "failures": failures,
        "std_err": math.sqrt(rate * (1 - rate) / shots) if shots else float("nan"),
        "corrected": corrected,
    }


if __name__ == "__main__":
    import warnings
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeNighthawk
    import noise
    from circuits import makeRepetitionCode

    warnings.filterwarnings("ignore")
    backend = FakeNighthawk()
    shots = 5000

    print("Logical error rate: matching decoder vs majority vote")
    for check, init in (("ZZ", "0"), ("XX", "+")):
        for d in (3, 5, 7, 11, 21):
            cfg = noise.NoiseConfig(scale=5)
            qc = makeRepetitionCode(d, numRounds=3, initState=init, check=check)
            t = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=1)
            mem = noise.run(t, backend, noise.PRESETS["full"], shots=shots,
                            seed=1, memory=True)
            res = decode(mem, qc.metadata)
            print(f"  {check} |{init}> d={d:2d}  decoded "
                  f"{res['logical_error_rate']:.4f} +/- {res['std_err']:.4f}   "
                  f"majority {res['raw_error_rate']:.4f}")
