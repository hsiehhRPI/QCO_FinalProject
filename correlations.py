"""Measuring which errors happen together, straight from the syndrome data.
The simulator and the decoder both use these numbers.

    detection event - a check that changed since the last round. Round 0 is
        compared with 0, and the last round uses the checks recomputed from
        the final data. With no errors every event is 0, and one error
        flips one or two events.
    p_ij - probability of an error that flips both event i and event j,
        based on how much more often they fire together than by chance:

        p_ij = 1/2 - 1/2 sqrt(1 - 4(<xi xj> - <xi><xj>) / (1 - 2<xi> - 2<xj> + 4<xi xj>))

noise.fit_crosstalk uses this to match the simulator to hardware, and
decode.py uses it for the measured edge weights (Q3).

How to use it:

    events = correlations.detectionEvents(memory, qc.metadata)
    pij = correlations.pairwiseP(events)
"""

import numpy as np

from circuits import splitShot

# Detection events
def detectionEvents(memory, metadata) -> np.ndarray:
    """Turn repetition code shots into a table events[shot, k],
    where k = round * nChecks + check. Rounds 0 to R-1 come from the
    ancillas and round R comes from the final data."""
    # This function only understands the repetition code's bit layout
    if metadata.get("code") != "repetition":
        raise ValueError("detectionEvents only knows the repetition code layout")
    checks = metadata["checks"]

    rows = []
    for shot in memory:
        # Split the shot into the syndrome from each round and the final data
        syn, res = splitShot(shot, metadata)

        # Recompute the checks one last time from the measured data qubits
        # (a check is the parity of the two data qubits it sits between)
        final = [res[a] ^ res[b] for a, b in checks]
        rounds = syn + [final]

        #A detection event is a check that changed since the previous round
        #Round 0 is compared with 0, since with no errors every check starts at 0
        prev = [0] * len(checks)
        ev = []
        for cur in rounds:
            ev += [c ^ p for c, p in zip(cur, prev)]
            prev = cur
        rows.append(ev)

    #One row per shot, one column per detection event
    return np.array(rows, dtype=np.uint8)

#Pairwise error probabilities
def pairwiseP(events: np.ndarray) -> np.ndarray:
    """p_ij for every pair of events (the diagonal is 0).
    If the estimate is undefined or negative (shot noise) we just set it to 0."""
    #Averages over all shots: <xi> for each event and <xi xj> for each pair
    x = events.astype(float)
    n = x.shape[0]
    m = x.mean(axis=0)
    xx = (x.T @ x) / n

    #Numerator: how much more often i and j fire together than if they were independent
    num = xx - np.outer(m, m)
    #Denominator from the formula at the top of the file
    den = 1 - 2 * m[:, None] - 2 * m[None, :] + 4 * xx

    #Some pairs divide by 0, we ignore the warnings and clean them up below
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = 1 - 4 * num / den

    #Keep the square root valid: undefined values become 1 (so p = 0),
    #and values outside [0, 1] from shot noise are clipped
    inside = np.where(np.isfinite(inside), np.clip(inside, 0.0, 1.0), 1.0)
    p = 0.5 - 0.5 * np.sqrt(inside)

    #An event paired with itself is not a real pair, so set the diagonal to 0
    np.fill_diagonal(p, 0.0)
    return p
