"""Our circuits that aren't surface codes: the repetition code and an unencoded qubit.

Repetition code: d data qubits with d-1 ancillas in between.
    ZZ checks = bit-flip code, protects |0> and |1> (catches X errors)
    XX checks = phase-flip code, protects |+> and |-> (catches Z errors,
                which is the T2 dephasing that idle qubits get)
Unencoded: one qubit that just waits as long as the code takes, to compare against.

Each circuit saves a metadata dict saying which bits are which,
so decode.py doesn't have to guess.
"""

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

# Which logical states each type of repetition code can protect
# ZZ checks catch bit flips, XX checks catch phase flips
VALID_INIT = {"ZZ": ("0", "1"), "XX": ("+", "-")}


def makeRepetitionCode(distance: int, numRounds: int, initState: str = "0",
                       check: str = "ZZ") -> QuantumCircuit:
    """Repetition code on 2*distance - 1 qubits (d=3 uses 5, d=7 uses 13)."""
    #Make sure the inputs make sense
    if distance < 2:
        raise ValueError("distance must be >= 2")
    if numRounds < 1:
        raise ValueError("numRounds must be >= 1")
    if check not in VALID_INIT:
        raise ValueError('check must be "ZZ" or "XX"')
    if initState not in VALID_INIT[check]:
        raise ValueError(f'{check} code can only protect states {VALID_INIT[check]}')

    #Establish qubits: d data qubits, with one ancilla sitting between each neighbouring pair
    data = QuantumRegister(distance, "data")
    anc = QuantumRegister(distance - 1, "anc")

    #We need 1 register per round for the syndromes, and 1 for the final data readout
    syn = [ClassicalRegister(distance - 1, f"syn_r{r}") for r in range(numRounds)]
    result = ClassicalRegister(distance, "result")

    #Create the circuit
    qc = QuantumCircuit(data, anc, *syn, result)

    #Prepare the logical state: the logical flip acts on every data qubit
    if initState in ("1", "-"):
        qc.x(data)
    #For the phase-flip code, move every data qubit into the +/- basis
    if check == "XX":
        qc.h(data)
    qc.barrier()

    # Syndrome rounds: ancilla i checks data qubits i and i+1
    # All the CXs in a layer run at the same time, so each round is just
    # 2 CX layers + measure + reset (keeps the idle time on the data short)
    for r in range(numRounds):
        if r > 0:
            qc.reset(anc)        # ancillas reset

        #Put the ancillas in superposition for the XX checks
        if check == "XX":
            qc.h(anc)

        #CX 1 - each ancilla talks to the data qubit on its left
        for i in range(distance - 1):
            _checkGate(qc, check, data[i], anc[i])
        #CX 2 - each ancilla talks to the data qubit on its right
        for i in range(distance - 1):
            _checkGate(qc, check, data[i + 1], anc[i])

        #Undo the H so we measure the ancilla in the normal Z basis
        if check == "XX":
            qc.h(anc)

        qc.measure(anc, syn[r])
        qc.barrier()

    #Read out the data in the basis the code protects
    if check == "XX":
        qc.h(data)
    qc.measure(data, result)

    #Store the information the decoder needs to read the bitstrings
    qc.metadata = {
        "code": "repetition",
        "check": check,
        "distance": distance,
        "rounds": numRounds,
        "initState": initState,
        "expected_logical": 1 if initState in ("1", "-") else 0,   # no errors
        "checks": [[i, i + 1] for i in range(distance - 1)],        # data pair per syndrome bit
        "logical_data_qubits": [0],     # any one data qubit works; the decoder corrects it
        "syndrome_registers": [f"syn_r{r}" for r in range(numRounds)],
        "result_register": "result",
        "num_qubits": 2 * distance - 1,
    }
    return qc


def _checkGate(qc, check, dataQubit, ancQubit):
    #The direction of the CX decides whether we check Z (bit flips) or X (phase flips)
    if check == "ZZ":
        qc.cx(dataQubit, ancQubit)       
    else:
        qc.cx(ancQubit, dataQubit)       


#Unencoded baseline
def makeUnencoded(duration_dt: int, initState: str = "0") -> QuantumCircuit:
    """One physical qubit: prepare, wait duration_dt (units of backend.dt), measure."""
    #Check that the inputs make sense
    if initState not in ("0", "1", "+", "-"):
        raise ValueError('initState must be one of "0", "1", "+", "-"')

    qc = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(1, "result"))

    #Prepare the initial state
    if initState in ("1", "-"):
        qc.x(0)
    if initState in ("+", "-"):
        qc.h(0)

    #Let the qubit wait as long as the code circuit takes, for fair comparison
    if duration_dt > 0:
        qc.delay(int(duration_dt), 0, unit="dt")

    #Return to computational basis and measure
    if initState in ("+", "-"):
        qc.h(0)
    qc.measure(0, 0)

    #Same metadata format as the repetition code, so decode.py can handle both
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
    """How long a transpiled circuit takes, in units of dt.
    Uses the durations from noise.py so measure_2/reset_2 are counted too."""
    import noise

    #Get the duration of every instruction, then schedule the circuit with idle delays filled in
    cfg = cfg or noise.NoiseConfig()
    durations = noise.instruction_durations(backend, cfg)
    scheduled = noise.schedule(transpiled, backend, cfg)

    #Every active wire lasts the whole circuit, so the longest wire is the circuit duration
    #Add up the time spent on each qubit
    perQubit = {}
    for inst in scheduled.data:
        name = inst.operation.name
        #Barriers take no time
        if name == "barrier":
            continue
        qs = tuple(scheduled.find_bit(q).index for q in inst.qubits)
        #Delays carry their own duration, everything else is looked up
        if name == "delay":
            d = inst.operation.duration
        else:
            d = durations.get(name, list(qs), unit="dt")
        for q in qs:
            perQubit[q] = perQubit.get(q, 0) + d

    #The longest qubit is how long the whole circuit takes
    return int(max(perQubit.values())) if perQubit else 0


def useMidCircuitOps(backend, transpiled: QuantumCircuit) -> QuantumCircuit:
    """Swap the mid-circuit measure/reset for the faster measure_2/reset_2.

    Only use this on the copy we send to hardware. Aer and noise.py don't
    know measure_2/reset_2, so to simulate it use the normal circuit with
    noise.PRESETS["full_short_meas"]. The final measurements aren't changed."""
    from qiskit.transpiler import PassManager
    from qiskit_ibm_runtime.transpiler.passes import (
        ConvertToMidCircuitMeasure, ConvertToMidCircuitResetAndMeasure)

    #Check whether the backend supports the faster mid-circuit operations
    names = backend.target.operation_names
    if "measure_2" not in names:
        raise ValueError(f"{backend.name} has no measure_2")

    #Use the faster reset as well if the backend has it
    if "reset_2" in names:
        convert = ConvertToMidCircuitResetAndMeasure(backend.target)
    else:
        convert = ConvertToMidCircuitMeasure(backend.target)   # resets stay plain

    #Run the conversion pass, and copy the metadata over so the decoder still works
    out = PassManager([convert]).run(transpiled)
    out.metadata = transpiled.metadata
    return out


#Reading results
def splitShot(shot: str, metadata: dict):
    """Split one shot into (syndromes, result), with bit 0 first.
    syndromes[r][i] is check i in round r."""
    regs = shot.split()
    regs.reverse()

    #The first registers are the syndromes (one per round), the last one is the data
    #Each register's bits are also printed backwards, so reverse them too
    nSyn = len(metadata["syndrome_registers"])
    syndromes = [[int(b) for b in reversed(regs[r])] for r in range(nSyn)]
    result = [int(b) for b in reversed(regs[nSyn])]
    return syndromes, result


#Running on hardware
def toMemory(data, circuit: QuantumCircuit) -> list[str]:
    """Turn SamplerV2 results into the same shot strings Aer gives,
    so splitShot, decode and correlations work on hardware data too."""
    #SamplerV2 gives one BitArray per classical register, named after it
    names = [c.name for c in circuit.cregs]
    perReg = [getattr(data, n).get_bitstrings() for n in names]
    #Each register's bits are already in Qiskit order (bit 0 on the right)
    #Aer puts the last register first with spaces in between, so we do the same
    return [" ".join(reversed(shot)) for shot in zip(*perReg)]


def transpileFor(backend, qc: QuantumCircuit, seed=1) -> QuantumCircuit:
    """Transpile the same way for every experiment.
    Level 1 finds a layout with no SWAPs (level 0 adds SWAPs, 2 and 3 didn't help),
    and the fixed seed means we get the same physical qubits every time.
    Simulate this same circuit with noise.run so sim and hardware use the same qubits."""
    from qiskit import transpile
    t = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=seed)
    t.metadata = qc.metadata
    return t


def runHardware(circuitList, backend, shots=5000, memory=True, mitigation=False,
                midCircuitOps=False, seed=1, jobLog=None, returnJobId=False):
    """Run one circuit or a list of circuits on hardware with SamplerV2.

    Works like noise.run: memory=True gives every shot, otherwise counts.
    A list gets sent as one job and the results come back in the same order.
    We turn off twirling and dynamical decoupling so the decoder sees the
    raw hardware noise (mitigation=True keeps IBM's defaults).
    jobLog - file to write the job id to as soon as it's submitted, so if
             waiting crashes we can still get the results later with the id.
    returnJobId - also return the job id, as (results, job_id)."""
    from qiskit_ibm_runtime import SamplerV2

    #Let it take a single circuit too, we just wrap it in a list
    single = isinstance(circuitList, QuantumCircuit)
    if single:
        circuitList = [circuitList]

    #Transpile anything that isn't on the device yet (no layout means not transpiled)
    circuitList = [qc if qc.layout is not None else transpileFor(backend, qc, seed)
                   for qc in circuitList]
    if midCircuitOps:
        circuitList = [useMidCircuitOps(backend, qc) for qc in circuitList]

    #Turn off the error suppression so we see the real noise
    sampler = SamplerV2(mode=backend)
    if not mitigation:
        sampler.options.dynamical_decoupling.enable = False
        sampler.options.twirling.enable_gates = False
        sampler.options.twirling.enable_measure = False

    #Send everything as one job and wait for it
    job = sampler.run(circuitList, shots=shots)
    print(f"Submitted job {job.job_id()} to {backend.name}, waiting for results...")

    #Write the job id down before waiting, waiting overnight can crash (expired login)
    if jobLog:
        import os
        from datetime import datetime
        os.makedirs(os.path.dirname(jobLog) or ".", exist_ok=True)
        with open(jobLog, "a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {job.job_id()} "
                    f"{backend.name} {len(circuitList)} circuits x {shots} shots\n")

    out = resultToMemory(job.result(), circuitList, memory)
    out = out[0] if single else out
    return (out, job.job_id()) if returnJobId else out


def resultToMemory(result, circuitList, memory=True):
    """Turn a SamplerV2 result into shot strings (or counts) for each circuit.
    circuitList has to be in the same order the circuits were submitted."""
    #Convert each result to shot strings, or count them up if we only want counts
    out = []
    for qc, pub in zip(circuitList, result):
        mem = toMemory(pub.data, qc)
        if memory:
            out.append(mem)
        else:
            counts = {}
            for s in mem:
                counts[s] = counts.get(s, 0) + 1
            out.append(counts)
    return out


if __name__ == "__main__":
    import warnings
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeNighthawk
    import noise

    warnings.filterwarnings("ignore")
    backend = FakeNighthawk()
    shots = 2000

    #Compare the codes with and without noise, using a simple majority vote on the data
    print("Raw logical error (majority vote on final data, no decoder yet)")
    for check, init in (("ZZ", "0"), ("XX", "+")):
        for d in (3, 5, 7, 11, 21):
            qc = makeRepetitionCode(d, numRounds=3, initState=init, check=check)
            t = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=1)
            for preset in ("ideal", "full"):
                mem = noise.run(t, backend, noise.PRESETS[preset], shots=shots,
                                seed=1, memory=True)
                #Count how many shots the majority vote got wrong
                fails = 0
                for s in mem:
                    syn, res = splitShot(s, qc.metadata)
                    vote = int(sum(res) > d / 2)
                    fails += vote != qc.metadata["expected_logical"]
                print(f"  {check} |{init}> d={d:2d} ({2*d-1:2d} qubits) "
                      f"{preset:5s}: {fails / shots:.4f}")

        #Unencoded qubit waiting as long as the d=3 code takes
        qc3 = makeRepetitionCode(3, 3, init, check)
        dur = circuitDuration(transpile(qc3, backend=backend, optimization_level=1,
                                        seed_transpiler=1), backend)
        u = transpile(makeUnencoded(dur, init), backend=backend, optimization_level=1,
                      seed_transpiler=1)
        mem = noise.run(u, backend, noise.PRESETS["full"], shots=shots, seed=1, memory=True)
        fails = sum(int(s.split()[0]) != (1 if init in ("1", "-") else 0) for s in mem)
        print(f"  unencoded |{init}> waiting {dur * backend.dt * 1e6:.2f} us  full : "
              f"{fails / shots:.4f}")
