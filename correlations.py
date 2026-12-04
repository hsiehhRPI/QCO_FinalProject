"""
The goal is to measure which errors happen together, straight from the
syndrome data, so the simulator and the decoder can both use the same numbers.

    detection event - a check whose value changed since the previous round
        (round 0 is compared with 0, the last round with the checks
        recomputed from the final data). No errors -> every event is 0;
        one error flips one or two events.
    p_ij - probability of an error that flips both event i and event j,
        from how much more often they fire together than chance:

        p_ij = 1/2 - 1/2 sqrt(1 - 4(<xi xj> - <xi><xj>) / (1 - 2<xi> - 2<xj> + 4<xi xj>))

Used by noise.fit_crosstalk (match the simulator to hardware) and by the
learned decoder weights in decode.py (Q3).

Typical use:

    events = correlations.detectionEvents(memory, qc.metadata)
    pij = correlations.pairwiseP(events)
"""

import numpy as np

from circuits import splitShot


# detection events
def detectionEvents(memory, metadata) -> np.ndarray:
    """Memory strings of a repetition-code run -> events[shot, k],
    k = round * nChecks + check. Rounds 0..R-1 are the ancillas,
    round R is the final data."""
    if metadata.get("code") != "repetition":
        raise ValueError("detectionEvents only knows the repetition code layout")
    checks = metadata["checks"]
    rows = []
    for shot in memory:
        syn, res = splitShot(shot, metadata)
        final = [res[a] ^ res[b] for a, b in checks]
        rounds = syn + [final]
        prev = [0] * len(checks)
        ev = []
        for cur in rounds:
            ev += [c ^ p for c, p in zip(cur, prev)]
            prev = cur
        rows.append(ev)
    return np.array(rows, dtype=np.uint8)


# pairwise error probabilities
def pairwiseP(events: np.ndarray) -> np.ndarray:
    """p_ij for every pair of events (diagonal = 0). Pairs where the
    estimate is undefined or negative (shot noise) come out as 0."""
    x = events.astype(float)
    n = x.shape[0]
    m = x.mean(axis=0)
    xx = (x.T @ x) / n
    num = xx - np.outer(m, m)
    den = 1 - 2 * m[:, None] - 2 * m[None, :] + 4 * xx
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = 1 - 4 * num / den
    inside = np.where(np.isfinite(inside), np.clip(inside, 0.0, 1.0), 1.0)
    p = 0.5 - 0.5 * np.sqrt(inside)
    np.fill_diagonal(p, 0.0)
    return p
