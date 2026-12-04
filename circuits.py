"""
The goal is to build the experiment circuits that aren't surface codes.

    repetition code - d data qubits + d-1 ancillas
        check="ZZ"  bit-flip code, protects |0> / |1> (catches X errors)
        check="XX"  phase-flip code, protects |+> / |-> (catches Z errors,
                    i.e. the T2 dephasing idle data qubits suffer)
    unencoded - one physical qubit that waits as long as a code run takes

Every circuit carries a metadata dict (which bits are syndromes/logical) 
so decode.py never has to guess the bit layout.

Typical use:

    import circuits
    qc = circuits.makeRepetitionCode(5, numRounds=3, initState="0", check="ZZ")
    t = transpile(qc, backend=backend)          # metadata survives transpile
    base = circuits.makeUnencoded(circuits.circuitDuration(t, backend))
"""

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

VALID_INIT = {"ZZ": ("0", "1"), "XX": ("+", "-")}


# repetition code
def makeRepetitionCode(distance: int, numRounds: int, initState: str = "0",
                       check: str = "ZZ") -> QuantumCircuit:
    """Repetition code on 2*distance - 1 qubits (d=3 -> 5, d=21 -> 41)."""
    if distance < 2:
        raise ValueError("distance must be >= 2")
    if numRounds < 1:
        raise ValueError("numRounds must be >= 1")
    if check not in VALID_INIT:
        raise ValueError('check must be "ZZ" or "XX"')
    if initState not in VALID_INIT[check]:
        raise ValueError(f'{check} code can only protect states {VALID_INIT[check]}')

    data = QuantumRegister(distance, "data")
    anc = QuantumRegister(distance - 1, "anc")
    syn = [ClassicalRegister(distance - 1, f"syn_r{r}") for r in range(numRounds)]
    result = ClassicalRegister(distance, "result")
    qc = QuantumCircuit(data, anc, *syn, result)

    # prepare the logical state: the logical flip acts on every data qubit
    if initState in ("1", "-"):
        qc.x(data)
    if check == "XX":
        qc.h(data)
    qc.barrier()

    # syndrome rounds: ancilla i checks data i and data i+1.
    # Each CX layer runs in parallel, so a round is only 2 CX layers +
    # measure + reset, which keeps the data qubits' idle time short.
    for r in range(numRounds):
        if r > 0:
            qc.reset(anc)        # ancillas already start in |0> in round 0
        if check == "XX":
            qc.h(anc)
        for i in range(distance - 1):
            _checkGate(qc, check, data[i], anc[i])
        for i in range(distance - 1):
            _checkGate(qc, check, data[i + 1], anc[i])
        if check == "XX":
            qc.h(anc)
        qc.measure(anc, syn[r])
        qc.barrier()

    # read out the data in the basis the code protects
    if check == "XX":
        qc.h(data)
    qc.measure(data, result)

    qc.metadata = {
        "code": "repetition",
        "check": check,
        "distance": distance,
        "rounds": numRounds,
        "initState": initState,
        "expected_logical": 1 if initState in ("1", "-") else 0,   # value with no errors
        "checks": [[i, i + 1] for i in range(distance - 1)],        # data pair per syndrome bit
        "logical_data_qubits": [0],     # any one data qubit works; the decoder corrects it
        "syndrome_registers": [f"syn_r{r}" for r in range(numRounds)],
        "result_register": "result",
        "num_qubits": 2 * distance - 1,
    }
    return qc


def _checkGate(qc, check, dataQubit, ancQubit):
    if check == "ZZ":
        qc.cx(dataQubit, ancQubit)       # copies the data's Z value onto the ancilla
    else:
        qc.cx(ancQubit, dataQubit)       # ancilla in |+> picks up the data's X value


# unencoded baseline
def makeUnencoded(duration_dt: int, initState: str = "0") -> QuantumCircuit:
    """One physical qubit: prepare, wait duration_dt (units of backend.dt), measure."""
    if initState not in ("0", "1", "+", "-"):
        raise ValueError('initState must be one of "0", "1", "+", "-"')
    qc = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(1, "result"))
    if initState in ("1", "-"):
        qc.x(0)
    if initState in ("+", "-"):
        qc.h(0)
    if duration_dt > 0:
        qc.delay(int(duration_dt), 0, unit="dt")
    if initState in ("+", "-"):
        qc.h(0)
    qc.measure(0, 0)
    qc.metadata = {
        "code": "unencoded",
        "initState": initState,
        "expected_logical": 1 if initState in ("1", "-") else 0,
        "duration_dt": int(duration_dt),
        "result_register": "result",
        "syndrome_registers": [],
        "num_qubits": 1,
    }
    return qc


def circuitDuration(transpiled: QuantumCircuit, backend, cfg=None) -> int:
    """Run time of a transpiled circuit in dt, using noise.py's durations
    (so measure_2 / reset_2 overrides carry over)."""
    import noise
    cfg = cfg or noise.NoiseConfig()
    durations = noise.instruction_durations(backend, cfg)
    scheduled = noise.schedule(transpiled, backend, cfg)
    # every active wire lasts the whole circuit, so the longest wire is the circuit duration
    perQubit = {}
    for inst in scheduled.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        qs = tuple(scheduled.find_bit(q).index for q in inst.qubits)
        if name == "delay":
            d = inst.operation.duration
        else:
            d = durations.get(name, list(qs), unit="dt")
        for q in qs:
            perQubit[q] = perQubit.get(q, 0) + d
    return int(max(perQubit.values())) if perQubit else 0


def useMidCircuitOps(backend, transpiled: QuantumCircuit) -> QuantumCircuit:
    """Swap mid-circuit (non-final) measure/reset for the backend's faster
    measure_2/reset_2. Only for the copy sent to hardware: Aer and noise.py
    don't know these instructions, so simulate the unconverted circuit with
    noise.PRESETS["full_short_meas"] instead. Final measurements stay plain."""
    from qiskit.transpiler import PassManager
    from qiskit_ibm_runtime.transpiler.passes import (
        ConvertToMidCircuitMeasure, ConvertToMidCircuitResetAndMeasure)
    names = backend.target.operation_names
    if "measure_2" not in names:
        raise ValueError(f"{backend.name} has no measure_2")
    if "reset_2" in names:
        convert = ConvertToMidCircuitResetAndMeasure(backend.target)
    else:
        convert = ConvertToMidCircuitMeasure(backend.target)   # resets stay plain
    out = PassManager([convert]).run(transpiled)
    out.metadata = transpiled.metadata
    return out


# reading results
def splitShot(shot: str, metadata: dict):
    """One memory string -> (syndromes, result), bit 0 first.
    syndromes[r][i] = check i in round r."""
    regs = shot.split()
    regs.reverse()                                   # back to creation order
    nSyn = len(metadata["syndrome_registers"])
    syndromes = [[int(b) for b in reversed(regs[r])] for r in range(nSyn)]
    result = [int(b) for b in reversed(regs[nSyn])]
    return syndromes, result


if __name__ == "__main__":
    import warnings
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeNighthawk
    import noise

    warnings.filterwarnings("ignore")
    backend = FakeNighthawk()
    shots = 2000

    print("Raw logical error (majority vote on final data, no decoder yet)")
    for check, init in (("ZZ", "0"), ("XX", "+")):
        for d in (3, 5, 7, 11, 21):
            qc = makeRepetitionCode(d, numRounds=3, initState=init, check=check)
            t = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=1)
            for preset in ("ideal", "full"):
                mem = noise.run(t, backend, noise.PRESETS[preset], shots=shots,
                                seed=1, memory=True)
                fails = 0
                for s in mem:
                    syn, res = splitShot(s, qc.metadata)
                    vote = int(sum(res) > d / 2)
                    fails += vote != qc.metadata["expected_logical"]
                print(f"  {check} |{init}> d={d:2d} ({2*d-1:2d} qubits) "
                      f"{preset:5s}: {fails / shots:.4f}")

        # unencoded qubit waiting as long as the d=3 code takes
        qc3 = makeRepetitionCode(3, 3, init, check)
        dur = circuitDuration(transpile(qc3, backend=backend, optimization_level=1,
                                        seed_transpiler=1), backend)
        u = transpile(makeUnencoded(dur, init), backend=backend, optimization_level=1,
                      seed_transpiler=1)
        mem = noise.run(u, backend, noise.PRESETS["full"], shots=shots, seed=1, memory=True)
        fails = sum(int(s.split()[0]) != (1 if init in ("1", "-") else 0) for s in mem)
        print(f"  unencoded |{init}> waiting {dur * backend.dt * 1e6:.2f} us  full : "
              f"{fails / shots:.4f}")
