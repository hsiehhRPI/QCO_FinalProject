"""Our noise model, split into pieces we can turn on and off one at a time,
so we can see which kind of noise hurts the logical error rate the most.

    gate      - depolarizing error on every 1q and 2q gate (from calibration)
    readout   - measurement result gets flipped (from calibration)
    idle      - T1/T2 decay while a qubit is waiting
    crosstalk - correlated errors on neighbouring qubits

For the faster measure_2/reset_2 we just use shorter measure/reset times,
since less time measuring means less idle error on everything else.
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

    #Multiply every error rate by scale, or replace the calibration with uniform_p
    scale: float = 1.0
    uniform_p: float | None = None

    #Correlated-noise weights - arbitrary guesses for now
    p_zz_spectator: float = 1e-3   # per (2q gate, neighbouring spectator)
    p_meas_dephase: float = 2e-3   # per (measurement, neighbouring qubit)

    #Uses measure_2 / reset_2 durations
    # and falls back to the normal ones on qubits or backends that lack them
    mid_circuit_ops: bool = False

    # Manual duration overrides on mid_circuit_ops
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
    #measure_2 / reset_2 durations taken from the backend's calibration
    "full_short_meas": NoiseConfig(mid_circuit_ops=True),
}


#Helpers to look up calibration data
def _native_2q_name(target):
    #Find which two-qubit gate the backend actually uses
    for name in ("ecr", "cz", "cx"):
        if name in target.operation_names:
            return name
    raise ValueError("Backend has no ecr/cz/cx gate")

def _prop(target, name, qubits):
    """Calibration data for one instruction on these qubits (or None)."""
    if name not in target.operation_names:
        return None
    props = target[name]
    #A two-qubit gate may only be calibrated in one direction, so try both
    for q in (tuple(qubits), tuple(reversed(qubits))):
        if q in props and props[q] is not None:
            return props[q]
    return None

def _error(target, name, qubits, default=0.0):
    #Error rate of an instruction, or default if the backend doesn't report one
    p = _prop(target, name, qubits)
    return p.error if p is not None and p.error is not None else default

def _duration(target, name, qubits, default=0.0):
    #Duration of an instruction in seconds, or default if the backend doesn't report one
    p = _prop(target, name, qubits)
    return p.duration if p is not None and p.duration is not None else default

def _neighbours(backend):
    """Dict of qubit -> set of the qubits it's connected to."""
    #Go through every coupler on the chip and record both qubits as neighbours
    nbrs = {q: set() for q in range(backend.num_qubits)}
    for a, b in backend.coupling_map.get_edges():
        nbrs[a].add(b)
        nbrs[b].add(a)
    return nbrs

def _pairs(backend):
    #Every coupled pair once, ignoring direction
    return {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}

def _depol_param(avg_infidelity, n_qubits):
    """The backend gives r, Aer wants lambda: r = lambda * (d-1)/d with d = 2^n."""
    #Convert the error the backend reports into the parameter Aer's depolarizing error expects
    d = 2 ** n_qubits
    return min(avg_infidelity * d / (d - 1), 1.0)


#Gate + readout noise (Aer NoiseModel)
def build_noise_model(backend, cfg: NoiseConfig) -> NoiseModel:
    target = backend.target
    nm = NoiseModel(basis_gates=list(set(TWO_QUBIT_GATES + ONE_QUBIT_GATES
                                         + ["measure", "reset", "delay"])))

    if cfg.gate:
        #Two-qubit gates: one depolarizing error per coupled pair, from that pair's calibration
        native2 = _native_2q_name(target)
        for a, b in _pairs(backend):
            r = cfg.uniform_p if cfg.uniform_p is not None else _error(target, native2, (a, b))
            lam = _depol_param(r * cfg.scale, 2)
            if lam > 0:
                err = depolarizing_error(lam, 2)
                #Add it in both directions so it applies however the gate is written
                for g in TWO_QUBIT_GATES:
                    nm.add_quantum_error(err, g, [a, b])
                    nm.add_quantum_error(err, g, [b, a])

        #One-qubit gates: use the sx error for every single-qubit gate
        #(with uniform_p, single-qubit gates are taken as 10x better than two-qubit ones)
        for q in range(backend.num_qubits):
            r = cfg.uniform_p / 10 if cfg.uniform_p is not None else _error(target, "sx", (q,))
            lam = _depol_param(r * cfg.scale, 1)
            if lam > 0:
                nm.add_quantum_error(depolarizing_error(lam, 1), ONE_QUBIT_GATES, [q])

    if cfg.readout:
        #Readout: each measurement reports the wrong bit with probability p
        for q in range(backend.num_qubits):
            p = cfg.uniform_p if cfg.uniform_p is not None else _error(target, "measure", (q,))
            p = min(p * cfg.scale, 0.5)
            if p > 0:
                nm.add_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]), [q])

    return nm


#Scheduling: insert explicit delays wherever a qubit is idle
def instruction_durations(backend, cfg: NoiseConfig) -> InstructionDurations:
    """How long every instruction takes, from the backend calibration."""
    target = backend.target
    dt = backend.dt
    native2 = _native_2q_name(target)

    #Convert seconds into the backend's time unit dt
    def to_dt(seconds):
        return int(round(seconds / dt))

    #Warn if we asked for the short measurements but the backend doesn't have them
    if cfg.mid_circuit_ops:
        missing = [n for n in ("measure_2", "reset_2") if n not in target.operation_names]
        if missing:
            import warnings
            warnings.warn(f"{backend.name} has no {', '.join(missing)}; "
                          "using the normal duration instead")

    entries = []
    #Two-qubit gates: every gate name gets the native gate's duration, in both directions
    for a, b in _pairs(backend):
        d2 = to_dt(_duration(target, native2, (a, b)))
        for g in TWO_QUBIT_GATES:
            entries += [(g, (a, b), d2), (g, (b, a), d2)]

    for q in range(backend.num_qubits):
        #One-qubit gates
        d1 = to_dt(_duration(target, "sx", (q,)))
        #h is ~ rz . sx . rz on hardware; rz is free, so h costs one sx
        for g in ONE_QUBIT_GATES:
            entries.append((g, (q,), d1))
        entries.append(("rz", (q,), 0))

        #Measure and reset, using the short versions or manual overrides if asked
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
    """Schedule the circuit and put delays wherever a qubit is waiting."""
    #Work out when each instruction runs (as late as possible), then fill the gaps with delays
    durations = instruction_durations(backend, cfg)
    pm = PassManager([ALAPScheduleAnalysis(durations), PadDelay(durations=durations)])
    scheduled = pm.run(circuit)
    return _drop_unused_delays(scheduled)


def _drop_unused_delays(circuit: QuantumCircuit) -> QuantumCircuit:
    """Remove delays on qubits the code never uses, so they don't get noise
    and the simulator doesn't have to track them."""
    #Find the qubits that do something other than wait
    used = set()
    for inst in circuit.data:
        if inst.operation.name not in ("delay", "barrier"):
            used.update(circuit.find_bit(q).index for q in inst.qubits)

    #Copy the circuit, skipping delays on qubits we never used
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        if inst.operation.name == "delay" and \
                not all(circuit.find_bit(q).index in used for q in inst.qubits):
            continue
        out.append(inst)
    return out


#Idle + crosstalk noise
def _idle_error(t, t1, t2):
    """X, Y, Z error probabilities from T1/T2 for waiting a time t."""
    #T2 can't be longer than 2*T1 physically
    t2 = min(t2, 2 * t1)
    #T1 decay shows up as X and Y errors
    px = py = (1 - math.exp(-t / t1)) / 4
    #Whatever dephasing T1 doesn't already explain shows up as Z errors
    pz = max((1 - math.exp(-t / t2)) / 2 - px, 0.0)
    return px, py, pz


def add_circuit_noise(circuit: QuantumCircuit, backend, cfg: NoiseConfig) -> QuantumCircuit:
    """Go through the scheduled circuit and add Pauli errors for idling
    (after each delay) and crosstalk (around 2q gates and measurements)."""
    target = backend.target
    nbrs = _neighbours(backend)
    dt = backend.dt

    #Only qubits the circuit actually uses get crosstalk errors
    used = {circuit.find_bit(q).index for inst in circuit.data
            if inst.operation.name not in ("delay", "barrier") for q in inst.qubits}

    #Build a new circuit, copying each instruction and adding errors around it
    out = circuit.copy_empty_like()
    qubit = lambda i: circuit.qubits[i]

    for inst in circuit.data:
        op = inst.operation
        idx = [circuit.find_bit(q).index for q in inst.qubits]

        #Measuring a qubit dephases its neighbours, so add Z errors on them before the measure
        if cfg.crosstalk and op.name == "measure":
            p = min(cfg.p_meas_dephase * cfg.scale, 0.5)
            for s in nbrs[idx[0]] & used:
                out.append(pauli_error([("Z", p), ("I", 1 - p)]), [qubit(s)])

        out.append(inst)

        #Idle noise: after each delay, add the T1/T2 error for that much waiting
        if cfg.idle and isinstance(op, Delay) and op.duration > 0:
            q = idx[0]
            #Look up this qubit's T1 and T2
            props = target.qubit_properties[q] if target.qubit_properties else None
            t1 = getattr(props, "t1", None)
            t2 = getattr(props, "t2", None)
            #Fall back to 100 us if the backend doesn't report them
            if cfg.uniform_p is not None or not t1 or not t2:
                t1 = t1 or 100e-6
                t2 = t2 or 100e-6
            #Delay length in seconds
            t = op.duration * dt if op.unit == "dt" else op.duration
            px, py, pz = (min(x * cfg.scale, 1 / 3) for x in _idle_error(t, t1, t2))
            if px + py + pz > 0:
                out.append(pauli_error([("X", px), ("Y", py), ("Z", pz),
                                        ("I", 1 - px - py - pz)]), [qubit(q)])

        if cfg.crosstalk and len(idx) == 2 and op.name in TWO_QUBIT_GATES:
            #ZZ coupling between each gate qubit and its idle neighbours
            p = min(cfg.p_zz_spectator * cfg.scale, 0.5)
            for g in idx:
                for s in (nbrs[g] - set(idx)) & used:
                    out.append(pauli_error([("ZZ", p), ("II", 1 - p)]),
                               [qubit(g), qubit(s)])
    return out


#Running
def prepare(circuit: QuantumCircuit, backend, cfg: NoiseConfig):
    """Returns (noisy circuit, noise model) ready for AerSimulator."""
    noisy = circuit
    #Idle and crosstalk errors are added to the circuit itself
    #Idle noise needs the delays from scheduling, crosstalk does not
    if cfg.idle or cfg.crosstalk:
        noisy = schedule(circuit, backend, cfg) if cfg.idle else circuit
        noisy = add_circuit_noise(noisy, backend, cfg)
    #Gate and readout errors go in the Aer noise model
    return noisy, build_noise_model(backend, cfg)


def run(circuit: QuantumCircuit, backend, cfg: NoiseConfig, shots=10_000,
        seed=None, memory=False):
    """Simulate a transpiled circuit with the noise turned on in cfg."""
    noisy, nm = prepare(circuit, backend, cfg)
    #All our errors are Paulis, so the fast stabilizer simulator works even on 41 qubits
    sim = AerSimulator(method="stabilizer", noise_model=nm, seed_simulator=seed)
    result = sim.run(noisy, shots=shots, memory=memory).result()
    #memory=True gives every shot separately (needed by the decoder), otherwise just counts
    return result.get_memory() if memory else result.get_counts()


#Crosstalk fitting
def _crosstalk_cfg(base, x):
    #Copy the base config with crosstalk on and the two strengths set to x
    return replace(base, crosstalk=True, p_zz_spectator=float(x[0]),
                   p_meas_dephase=float(x[1]))


def _nnls2(J, r):
    """Least squares for 2 unknowns, but neither one can be negative."""
    #Start from d = 0 as the fallback answer
    best = (np.zeros(2), float(r @ r))
    #Candidates: the normal least squares answer, and using only one column at a time
    cands = [np.linalg.lstsq(J, r, rcond=None)[0]]
    for k in (0, 1):
        d = np.zeros(2)
        col = J[:, k]
        d[k] = (col @ r) / (col @ col) if col @ col > 0 else 0.0
        cands.append(d)
    #Keep the best candidate that has no negative values
    for d in cands:
        if (d >= 0).all():
            res = J @ d - r
            if res @ res < best[1]:
                best = (d, float(res @ res))
    return best[0]


def fit_crosstalk(experiments, backend, base: NoiseConfig = PRESETS["full"],
                  probe=(1e-2, 1e-2), shots=50_000, seed=1, iterations=1):
    """Fit the two crosstalk strengths (p_zz_spectator, p_meas_dephase) so the
    simulator's error correlations (p_ij) match the hardware's.

    experiments is a list of (transpiled repetition code, hardware shots).
    Give it both a ZZ and an XX run: measurement dephasing causes Z errors,
    which the ZZ code can't see, so with only ZZ we can't fit p_meas_dephase.

    Gate, readout and idle noise stay at the calibration values, only the
    crosstalk changes. For small errors p_ij changes about linearly with the
    crosstalk, so instead of a grid search we nudge each strength a bit,
    measure the slopes, and solve a small least squares problem.

    Returns p_zz_spectator, p_meas_dephase, loss (how far off the fit is),
    loss_no_crosstalk (how far off it is with no crosstalk) and config.
    """

    #Turn one run into a flat list of p_ij, one entry per pair of events
    def flat(circ, mem):
        p = pairwiseP(detectionEvents(mem, circ.metadata))
        return p[np.triu_indices_from(p, 1)]

    #The hardware numbers we want the simulator to match
    target = np.concatenate([flat(c, m) for c, m in experiments])

    #Simulate every experiment with crosstalk strengths x and get the same flat list
    def sim_p(x):
        cfg = _crosstalk_cfg(base, x)
        return np.concatenate([
            flat(c, run(c, backend, cfg, shots=shots, seed=seed, memory=True))
            for c, _ in experiments])

    #Start with no crosstalk
    x = np.zeros(2)
    p_zero = None
    for _ in range(iterations):
        p0 = sim_p(x)
        #Remember the no-crosstalk result so we can report how much the fit helped
        if p_zero is None:
            p_zero = p0
        #Nudge each strength by its probe to see how much the p_ij move (the slopes)
        J = np.column_stack([(sim_p(x + [probe[0], 0]) - p0) / probe[0],
                             (sim_p(x + [0, probe[1]]) - p0) / probe[1]])
        #p(y) ~ p0 + J (y - x); solve for the new point y >= 0
        x = _nnls2(J, target - p0 + J @ x)

    #Simulate once more at the answer to see how well it matches
    p_fit = sim_p(x)
    return {
        "p_zz_spectator": float(x[0]),
        "p_meas_dephase": float(x[1]),
        "loss": float(((p_fit - target) ** 2).sum()),
        "loss_no_crosstalk": float(((p_zero - target) ** 2).sum()),
        "config": _crosstalk_cfg(base, x),
    }


#Quick test: run a d=3 surface code under every preset
if __name__ == "__main__":
    import surfaceCode as sc
    import layout

    #Build a d=3 surface code and map it onto the chip
    backend = layout.backend()
    circ = sc.makeRotatedSC(3, 2, "0")
    transpiled = layout.transpileForHardware(
        backend, circ, layout.mapSurfaceCodev1(backend, circ), 1)

    #Run it under each preset and see how spread out the outcomes get
    for name, cfg in PRESETS.items():
        counts = run(transpiled, backend, cfg, shots=2000, seed=1)
        top = max(counts, key=counts.get)
        print(f"{name:16s} distinct outcomes={len(counts):5d}  "
              f"most common={counts[top] / 2000:.3f}")
