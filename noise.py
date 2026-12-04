"""
The goal is to split the hardware noise into separate entities so we can
switch each one on/off and see which one impacts the logical error rate the most.

    gate - depolarizing error on every 1q / 2q gate (from calibration)
    readout - bit-flip on measurement results (from calibration)
    idle - T1/T2 decay while a qubit waits (eg: data qubits waiting for the ancillas to be measured and reset)
    crosstalk - correlated errors on neighbouring qubits:

Short mid-circuit measurement/reset (measure_2 / reset_2) is modelled by
overriding the measure/reset durations because shorter durations results in less idle error.

Typical use:

    import noise
    cfg = noise.PRESETS["full"]
    counts = noise.run(transpiled, backend, cfg, shots=10_000)
"""

from dataclasses import dataclass, replace
import math
import numpy as np
from correlations import detectionEvents, pairwiseP

from qiskit import QuantumCircuit
from qiskit.circuit import Delay
from qiskit.transpiler import InstructionDurations, PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error


TWO_QUBIT_GATES = ["cx", "cz", "ecr"]
ONE_QUBIT_GATES = ["h", "x", "sx", "y", "z", "s", "sdg"]


@dataclass(frozen=True)
class NoiseConfig:
    gate: bool = True          # depolarizing error on every 1q / 2q gate
    readout: bool = True       # measurement bit-flips
    idle: bool = True          # T1/T2 while waiting
    crosstalk: bool = True     # correlated errors on neighbours

    scale: float = 1.0
    uniform_p: float | None = None

    # Correlated-noise weights - arbitrary guesses for now
    p_zz_spectator: float = 1e-3   # per (2q gate, neighbouring spectator)
    p_meas_dephase: float = 2e-3   # per (measurement, neighbouring qubit)

    # Use the backend's measure_2 / reset_2 durations for measure / reset
    # (falls back to the normal ones on qubits or backends that lack them).
    mid_circuit_ops: bool = False

    # Manual duration overrides in seconds (win over mid_circuit_ops)
    measure_duration: float | None = None
    reset_duration: float | None = None


PRESETS = {
    "ideal":      NoiseConfig(gate=False, readout=False, idle=False, crosstalk=False),
    "gate_only":  NoiseConfig(gate=True,  readout=False, idle=False, crosstalk=False),
    "readout_only": NoiseConfig(gate=False, readout=True, idle=False, crosstalk=False),
    "idle_only":  NoiseConfig(gate=False, readout=False, idle=True,  crosstalk=False),
    "crosstalk_only": NoiseConfig(gate=False, readout=False, idle=False, crosstalk=True),
    "independent": NoiseConfig(crosstalk=False),   # everything except correlated noise
    "full":       NoiseConfig(),
    # measure_2 / reset_2 durations taken from the backend's calibration
    "full_short_meas": NoiseConfig(mid_circuit_ops=True),
}


# helpers to look up calibration data
def _native_2q_name(target):
    for name in ("ecr", "cz", "cx"):
        if name in target.operation_names:
            return name
    raise ValueError("Backend has no ecr/cz/cx gate")

def _prop(target, name, qubits):
    """InstructionProperties for (name, qubits), trying both orders for pairs."""
    if name not in target.operation_names:
        return None
    props = target[name]
    for q in (tuple(qubits), tuple(reversed(qubits))):
        if q in props and props[q] is not None:
            return props[q]
    return None

def _error(target, name, qubits, default=0.0):
    p = _prop(target, name, qubits)
    return p.error if p is not None and p.error is not None else default

def _duration(target, name, qubits, default=0.0):
    p = _prop(target, name, qubits)
    return p.duration if p is not None and p.duration is not None else default

def _neighbours(backend):
    """{qubit: set(neighbours)}"""
    nbrs = {q: set() for q in range(backend.num_qubits)}
    for a, b in backend.coupling_map.get_edges():
        nbrs[a].add(b)
        nbrs[b].add(a)
    return nbrs

def _pairs(backend):
    return {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}

def _depol_param(avg_infidelity, n_qubits):
    """average gate infidelity r = lambda * (d-1)/d, d = 2^n."""
    d = 2 ** n_qubits
    return min(avg_infidelity * d / (d - 1), 1.0)


# gate + readout noise (Aer NoiseModel)
def build_noise_model(backend, cfg: NoiseConfig) -> NoiseModel:
    target = backend.target
    nm = NoiseModel(basis_gates=list(set(TWO_QUBIT_GATES + ONE_QUBIT_GATES
                                         + ["measure", "reset", "delay"])))

    if cfg.gate:
        native2 = _native_2q_name(target)
        for a, b in _pairs(backend):
            r = cfg.uniform_p if cfg.uniform_p is not None else _error(target, native2, (a, b))
            lam = _depol_param(r * cfg.scale, 2)
            if lam > 0:
                err = depolarizing_error(lam, 2)
                for g in TWO_QUBIT_GATES:
                    nm.add_quantum_error(err, g, [a, b])
                    nm.add_quantum_error(err, g, [b, a])

        for q in range(backend.num_qubits):
            r = cfg.uniform_p / 10 if cfg.uniform_p is not None else _error(target, "sx", (q,))
            lam = _depol_param(r * cfg.scale, 1)
            if lam > 0:
                nm.add_quantum_error(depolarizing_error(lam, 1), ONE_QUBIT_GATES, [q])

    if cfg.readout:
        for q in range(backend.num_qubits):
            p = cfg.uniform_p if cfg.uniform_p is not None else _error(target, "measure", (q,))
            p = min(p * cfg.scale, 0.5)
            if p > 0:
                nm.add_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]), [q])

    return nm


# scheduling: insert explicit delays wherever a qubit is idle
def instruction_durations(backend, cfg: NoiseConfig) -> InstructionDurations:
    """Durations for every instruction the noise model knows about"""
    target = backend.target
    dt = backend.dt
    native2 = _native_2q_name(target)

    def to_dt(seconds):
        return int(round(seconds / dt))

    if cfg.mid_circuit_ops:
        missing = [n for n in ("measure_2", "reset_2") if n not in target.operation_names]
        if missing:
            import warnings
            warnings.warn(f"{backend.name} has no {', '.join(missing)}; "
                          "using the normal duration instead")

    entries = []
    for a, b in _pairs(backend):
        d2 = to_dt(_duration(target, native2, (a, b)))
        for g in TWO_QUBIT_GATES:
            entries += [(g, (a, b), d2), (g, (b, a), d2)]

    for q in range(backend.num_qubits):
        d1 = to_dt(_duration(target, "sx", (q,)))
        # h is ~ rz . sx . rz on hardware; rz is free, so h costs one sx
        for g in ONE_QUBIT_GATES:
            entries.append((g, (q,), d1))
        entries.append(("rz", (q,), 0))

        meas = _duration(target, "measure", (q,))
        rst = _duration(target, "reset", (q,), default=meas)
        if cfg.mid_circuit_ops:
            meas = _duration(target, "measure_2", (q,), default=meas)
            rst = _duration(target, "reset_2", (q,), default=rst)
        if cfg.measure_duration is not None:
            meas = cfg.measure_duration
        if cfg.reset_duration is not None:
            rst = cfg.reset_duration
        entries.append(("measure", (q,), to_dt(meas)))
        entries.append(("reset", (q,), to_dt(rst)))

    return InstructionDurations(entries, dt=dt)


def schedule(circuit: QuantumCircuit, backend, cfg: NoiseConfig) -> QuantumCircuit:
    """ALAP-schedule the circuit and fill idle periods with Delay instructions."""
    durations = instruction_durations(backend, cfg)
    pm = PassManager([ALAPScheduleAnalysis(durations), PadDelay(durations=durations)])
    scheduled = pm.run(circuit)
    return _drop_unused_delays(scheduled)


def _drop_unused_delays(circuit: QuantumCircuit) -> QuantumCircuit:
    """Remove delays on physical qubits the code never touches, so they don't
    get noise and the simulator can ignore them."""
    used = set()
    for inst in circuit.data:
        if inst.operation.name not in ("delay", "barrier"):
            used.update(circuit.find_bit(q).index for q in inst.qubits)
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        if inst.operation.name == "delay" and \
                not all(circuit.find_bit(q).index in used for q in inst.qubits):
            continue
        out.append(inst)
    return out


# idle + crosstalk noise
def _idle_error(t, t1, t2):
    """Pauli-twirled amplitude + phase damping for an idle of length t"""
    t2 = min(t2, 2 * t1)
    px = py = (1 - math.exp(-t / t1)) / 4
    pz = max((1 - math.exp(-t / t2)) / 2 - px, 0.0)
    return px, py, pz


def add_circuit_noise(circuit: QuantumCircuit, backend, cfg: NoiseConfig) -> QuantumCircuit:
    """Walk a scheduled circuit and append Pauli errors for
    idle periods (after each Delay) and crosstalk (after 2q gates/measures)"""
    target = backend.target
    nbrs = _neighbours(backend)
    dt = backend.dt
    used = {circuit.find_bit(q).index for inst in circuit.data
            if inst.operation.name not in ("delay", "barrier") for q in inst.qubits}

    out = circuit.copy_empty_like()
    qubit = lambda i: circuit.qubits[i]

    for inst in circuit.data:
        op = inst.operation
        idx = [circuit.find_bit(q).index for q in inst.qubits]

        # Measurement-induced dephasing goes before the measure on the
        # neighbours (they dephase whilst the readout resonator is driven).
        if cfg.crosstalk and op.name == "measure":
            p = min(cfg.p_meas_dephase * cfg.scale, 0.5)
            for s in nbrs[idx[0]] & used:
                out.append(pauli_error([("Z", p), ("I", 1 - p)]), [qubit(s)])

        out.append(inst)

        if cfg.idle and isinstance(op, Delay) and op.duration > 0:
            q = idx[0]
            props = target.qubit_properties[q] if target.qubit_properties else None
            t1 = getattr(props, "t1", None)
            t2 = getattr(props, "t2", None)
            if cfg.uniform_p is not None or not t1 or not t2:
                t1 = t1 or 100e-6
                t2 = t2 or 100e-6
            t = op.duration * dt if op.unit == "dt" else op.duration
            px, py, pz = (min(x * cfg.scale, 1 / 3) for x in _idle_error(t, t1, t2))
            if px + py + pz > 0:
                out.append(pauli_error([("X", px), ("Y", py), ("Z", pz),
                                        ("I", 1 - px - py - pz)]), [qubit(q)])

        if cfg.crosstalk and len(idx) == 2 and op.name in TWO_QUBIT_GATES:
            # ZZ coupling between each gate qubit and its idle neighbours
            p = min(cfg.p_zz_spectator * cfg.scale, 0.5)
            for g in idx:
                for s in (nbrs[g] - set(idx)) & used:
                    out.append(pauli_error([("ZZ", p), ("II", 1 - p)]),
                               [qubit(g), qubit(s)])
    return out


# running
def prepare(circuit: QuantumCircuit, backend, cfg: NoiseConfig):
    """(noisy_circuit, noise_model) for AerSimulator."""
    noisy = circuit
    if cfg.idle or cfg.crosstalk:
        noisy = schedule(circuit, backend, cfg) if cfg.idle else circuit
        noisy = add_circuit_noise(noisy, backend, cfg)
    return noisy, build_noise_model(backend, cfg)


def run(circuit: QuantumCircuit, backend, cfg: NoiseConfig, shots=10_000,
        seed=None, memory=False):
    """Simulate a transpiled circuit under cfg."""
    noisy, nm = prepare(circuit, backend, cfg)
    sim = AerSimulator(method="stabilizer", noise_model=nm, seed_simulator=seed)
    result = sim.run(noisy, shots=shots, memory=memory).result()
    return result.get_memory() if memory else result.get_counts()


# crosstalk fitting
def _crosstalk_cfg(base, x):
    return replace(base, crosstalk=True, p_zz_spectator=float(x[0]),
                   p_meas_dephase=float(x[1]))


def _nnls2(J, r):
    """min ||J d - r|| over d >= 0, for a 2-column J"""
    best = (np.zeros(2), float(r @ r))
    cands = [np.linalg.lstsq(J, r, rcond=None)[0]]
    for k in (0, 1):
        d = np.zeros(2)
        col = J[:, k]
        d[k] = (col @ r) / (col @ col) if col @ col > 0 else 0.0
        cands.append(d)
    for d in cands:
        if (d >= 0).all():
            res = J @ d - r
            if res @ res < best[1]:
                best = (d, float(res @ res))
    return best[0]


def fit_crosstalk(experiments, backend, base: NoiseConfig = PRESETS["full"],
                  probe=(1e-2, 1e-2), shots=50_000, seed=1, iterations=1):
    """Find p_zz_spectator / p_meas_dephase so the simulator's error
    correlations match the hardware's.

    experiments: list of (transpiled_circuit, hardware_memory). The circuits
        must be repetition codes (metadata is read from the circuit) and
        hardware_memory is in Aer get_memory() format. Give both a ZZ and an
        XX run: measurement dephasing hits data qubits as Z errors, which the
        ZZ code cannot see, so a ZZ run alone leaves p_meas_dephase unfit.

    Gate / readout / idle stay at their calibration values (from `base`);
    only the two crosstalk numbers move. We compare p_ij
    (correlations.pairwiseP) for every pair of detection events.

    For small error rates p_ij moves linearly with the crosstalk strengths
    (independent mechanisms add), so instead of a grid search we simulate
    at x, x + probe_zz and x + probe_meas, take the slopes and solve a
    2-parameter non-negative least squares. 3 simulations per experiment
    per iteration; a second iteration re-linearises around the answer.

    Returns a dict: p_zz_spectator, p_meas_dephase, loss (sum of squared
    p_ij differences at the fit), loss_no_crosstalk (same with crosstalk
    off: how much crosstalk improves the match) and config (a NoiseConfig).
    """

    def flat(circ, mem):
        p = pairwiseP(detectionEvents(mem, circ.metadata))
        return p[np.triu_indices_from(p, 1)]

    target = np.concatenate([flat(c, m) for c, m in experiments])

    def sim_p(x):
        cfg = _crosstalk_cfg(base, x)
        return np.concatenate([
            flat(c, run(c, backend, cfg, shots=shots, seed=seed, memory=True))
            for c, _ in experiments])

    x = np.zeros(2)
    p_zero = None
    for _ in range(iterations):
        p0 = sim_p(x)
        if p_zero is None:
            p_zero = p0
        J = np.column_stack([(sim_p(x + [probe[0], 0]) - p0) / probe[0],
                             (sim_p(x + [0, probe[1]]) - p0) / probe[1]])
        # p(y) ~ p0 + J (y - x); solve for the new point y >= 0
        x = _nnls2(J, target - p0 + J @ x)

    p_fit = sim_p(x)
    return {
        "p_zz_spectator": float(x[0]),
        "p_meas_dephase": float(x[1]),
        "loss": float(((p_fit - target) ** 2).sum()),
        "loss_no_crosstalk": float(((p_zero - target) ** 2).sum()),
        "config": _crosstalk_cfg(base, x),
    }


# quick check: every preset on a d=3 surface code
if __name__ == "__main__":
    import surfaceCode as sc
    import layout

    backend = layout.backend()
    circ = sc.makeRotatedSC(3, 2, "0")
    transpiled = layout.transpileForHardware(
        backend, circ, layout.mapSurfaceCodev1(backend, circ), 1)

    for name, cfg in PRESETS.items():
        counts = run(transpiled, backend, cfg, shots=2000, seed=1)
        top = max(counts, key=counts.get)
        print(f"{name:16s} distinct outcomes={len(counts):5d}  "
              f"most common={counts[top] / 2000:.3f}")
