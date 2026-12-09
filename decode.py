"""Decoding: turn the raw shots into a logical error rate.

We use minimum-weight matching (pymatching) to find the most likely errors
behind the detection events. Only the repetition code and the unencoded
qubit for now, the surface code has its own decoder.

Matching graph: each node is a detection event (r, i), meaning round r, check i
(round R is the one we get from the final data). Each edge is one error,
and it flips the two events at its ends:

    space    - data qubit j flips:            (r, j-1) -- (r, j)
    time     - ancilla i gets misread:        (r, i)   -- (r+1, i)
    diagonal - data qubit j flips between the two CX layers, so ancilla j-1
               sees it this round but ancilla j only sees it next round:
                                              (r, j-1) -- (r+1, j)

The XX code has the same graph, just with Z errors instead of X.
Edge weights are log((1-p)/p), with the same p for every edge unless we
pass in measured p's from correlations.pairwiseP.
"""

from dataclasses import dataclass, replace
import math

import numpy as np

from circuits import splitShot
from correlations import detectionEvents

# Marks an edge that goes off the end of the chain instead of to another event
BOUNDARY = None


# One possible error in the circuit, drawn as an edge in the matching graph
@dataclass(frozen=True)
class Edge:
    u: int               # detection event index
    v: int | None        # other event index, or BOUNDARY
    p: float             # probability of this error
    flipsLogical: bool   # does it flip the logical observable?
    kind: str            # "space", "time" or "diagonal"


# Matching graph
def _nChecks(metadata):
    # Number of checks (ancillas) per round
    return len(metadata["checks"])


def _node(metadata, r, i):
    # Turn (round, check) into a single node number
    return r * _nChecks(metadata) + i       # same order as detectionEvents


def buildEdges(metadata, p: float = 1e-2) -> list[Edge]:
    """Every error in a repetition-code circuit, each with a probability p"""
    # Check that we are given a repetition code we know how to decode
    if metadata.get("code") != "repetition":
        raise ValueError("buildEdges only knows the repetition code layout")
    d = metadata["distance"]
    R = metadata["rounds"]
    if metadata["logical_data_qubits"] != [0]:
        raise ValueError("expected the logical observable to be data qubit 0")
    n = lambda r, i: _node(metadata, r, i)
    edges = []

    # Space edges, in every layer including the final data readout
    for r in range(R + 1):
        # Data qubit 0 is on the edge, it only touches check 0
        # This is the only edge that flips the logical, since we read the logical from data qubit 0
        edges.append(Edge(n(r, 0), BOUNDARY, p, True, "space"))
        # Data qubits in the middle sit between two checks
        for j in range(1, d - 1):
            edges.append(Edge(n(r, j - 1), n(r, j), p, False, "space"))
        # The last data qubit is on the other edge, it only touches the last check
        edges.append(Edge(n(r, d - 2), BOUNDARY, p, False, "space"))

    # Time + diagonal edges, between consecutive layers
    for r in range(R):
        # Time edges: a measurement error flips the same check in two rounds in a row
        for i in range(d - 1):
            edges.append(Edge(n(r, i), n(r + 1, i), p, False, "time"))
        # Diagonal edges: a data error in the middle of a round shows up one round late on one side
        for j in range(1, d - 1):
            edges.append(Edge(n(r, j - 1), n(r + 1, j), p, False, "diagonal"))

    return edges


#Weights
def applyCorrelations(edges: list[Edge], pij: np.ndarray,
                      floor: float = 1e-6) -> list[Edge]:
    """Give each edge the measured probability pij[u, v].
    Boundary edges keep their p since pairwiseP only works on pairs of events.
    If the measured p is 0 (shot noise) we use floor instead so the edge still works."""
    out = []
    for e in edges:
        #Boundary edges only touch one event, so pij has nothing to say about them
        if e.v is BOUNDARY:
            out.append(e)
        #Every other edge takes the measured probability between its two events
        else:
            out.append(replace(e, p=max(float(pij[e.u, e.v]), floor)))
    return out


def _weight(p):
    #Keep p away from 0 and 0.5 so the log doesn't blow up
    p = min(max(p, 1e-12), 0.5 - 1e-12)
    #More likely errors get smaller weights, so the matcher prefers them
    return math.log((1 - p) / p)


def makeMatching(metadata, edges: list[Edge] | None = None):
    """Build the pymatching graph (uses buildEdges(metadata) if no edges are given)."""
    import pymatching

    #Use the default edges if none were given
    edges = edges if edges is not None else buildEdges(metadata)

    #Add every edge to pymatching, marking the ones that flip the logical with fault id 0
    m = pymatching.Matching()
    for e in edges:
        faults = {0} if e.flipsLogical else set()
        if e.v is BOUNDARY:
            m.add_boundary_edge(e.u, fault_ids=faults, weight=_weight(e.p),
                                error_probability=e.p, merge_strategy="independent")
        else:
            m.add_edge(e.u, e.v, fault_ids=faults, weight=_weight(e.p),
                       error_probability=e.p, merge_strategy="independent")

    # Every event must be a node, even if no edge touched it
    nEvents = (metadata["rounds"] + 1) * _nChecks(metadata)
    if m.num_detectors < nEvents:
        raise ValueError("matching graph is missing detection events")
    return m


def decode(memory, metadata, pij: np.ndarray | None = None,
           edges: list[Edge] | None = None) -> dict:
    """Decode a list of shots (from Aer or from hardware).

    pij   - measured pairwiseP matrix to use for the weights (take it from
            a different run than the one we're decoding)
    edges - our own edge list, e.g. from weights.py (if given, pij is ignored)

    Returns logical_error_rate, std_err, shots, failures, raw_error_rate
    (majority vote, or the bare qubit) and corrected (the answer for each shot)."""
    # The value we should measure if nothing went wrong
    expected = metadata["expected_logical"]
    code = metadata.get("code")

    #Unencoded: nothing to decode, the measured bit is the answer
    if code == "unencoded":
        values = np.array([int(s.split()[0][-1]) for s in memory], dtype=np.uint8)
        return _summary(values, values, expected)

    if code != "repetition":
        raise ValueError(f"no decoder for code {code!r} yet")

    #Get the final data qubits from every shot
    results = np.array([splitShot(s, metadata)[1] for s in memory], dtype=np.uint8)
    d = metadata["distance"]

    #Majority vote on the data, to compare the decoder against
    majority = (results.sum(axis=1) > d / 2).astype(np.uint8)

    #Build the matching graph, using the measured probabilities if we have them
    if edges is None:
        edges = buildEdges(metadata)
        if pij is not None:
            edges = applyCorrelations(edges, pij)

    #Find which checks changed between rounds
    events = detectionEvents(memory, metadata)

    #The matcher predicts whether data qubit 0 ended up flipped
    flips = makeMatching(metadata, edges).decode_batch(events)[:, 0]

    #Undo the predicted flip to get the corrected logical value
    corrected = results[:, 0] ^ flips.astype(np.uint8)
    return _summary(corrected, majority, expected)


def _summary(corrected, raw, expected):
    #Count the shots that ended on the wrong logical value
    shots = len(corrected)
    failures = int((corrected != expected).sum())
    rate = failures / shots if shots else float("nan")

    #Format the result, the std_err is the binomial error bar on the rate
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

    #Compare the matching decoder with a simple majority vote for each distance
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
