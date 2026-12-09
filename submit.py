"""Submitting and saving the repetition code experiments.

Builds the bit-flip (ZZ, |0>) and phase-flip (XX, |+>) codes for each
distance, plus an unencoded qubit for each one (same physical qubit as the
code's data qubit 0, waiting as long as the code takes), sends them all as
one job, saves the raw shots to data/raw/ and prints the decoded logical
error rates.

    python submit.py                            # real hardware (ibm_rensselaer)
    python submit.py --fake                     # dry run on FakeNighthawk (local, free)
    python submit.py --distances 3 5 --rounds 2 --shots 2000
    python submit.py --job-id <id>              # download a job that already ran

Every job id is written to data/raw/jobs.log as soon as it's submitted.
"""

import argparse
import json
import os
from datetime import datetime

import circuits
import decode

# The two codes we run
CODES = (("ZZ", "0"), ("XX", "+"))

# Every submitted job id gets written here right away
JOB_LOG = os.path.join("data", "raw", "jobs.log")


def getBackend(name="ibm_rensselaer", fake=False):
    # Fake device runs locally, so we don't need an account or use up our time
    if fake:
        from qiskit_ibm_runtime.fake_provider import FakeNighthawk
        return FakeNighthawk()

    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService().backend(name)


def buildCircuits(backend, distances, rounds, seed=1, midCircuit=False):
    #Build and transpile every code now, so we know which qubits each one uses
    codes = []
    for check, init in CODES:
        for d in distances:
            qc = circuits.makeRepetitionCode(d, numRounds=rounds, initState=init, check=check)
            codes.append(circuits.transpileFor(backend, qc, seed))

    #One unencoded qubit per code to compare against
    baselines = [buildUnencoded(backend, t, seed, midCircuit) for t in codes]
    return codes + baselines


def buildUnencoded(backend, code, seed=1, midCircuit=False):
    """Unencoded qubit that waits as long as the code circuit takes.
    It runs on the code's data qubit 0, so both see the same T1/T2."""
    import noise
    from qiskit import transpile

    #Time the code with the same measure/reset we'll actually send
    cfg = noise.PRESETS["full_short_meas"] if midCircuit else None
    dur = circuits.circuitDuration(code, backend, cfg)

    #The hardware wants delays in multiples of its granularity, so round up
    g = backend.target.granularity
    dur = -(-dur // g) * g

    #Data qubit 0 is the first virtual qubit of the code
    m = code.metadata
    phys = code.layout.final_index_layout()[0]
    qc = circuits.makeUnencoded(dur, m["initState"])
    t = transpile(qc, backend=backend, optimization_level=1,
                  initial_layout=[phys], seed_transpiler=seed)

    #Remember which code this one is the baseline for
    t.metadata = {**qc.metadata, "check": m["check"], "distance": m["distance"]}
    return t


def save(path, backend, shots, metadatas, qubits, memories, args, jobId=None):
    #One entry per circuit: what it was, which qubits it ran on, every shot
    runs = []
    for m, phys, mem in zip(metadatas, qubits, memories):
        runs.append({
            "metadata": m,
            "physical_qubits": phys,
            "memory": mem,
        })
    record = {
        "backend": backend.name,
        "job_id": jobId,
        "shots": shots,
        "rounds": args.rounds,
        "mid_circuit_ops": args.mid_circuit,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "runs": runs,
    }
    # Make the folder if it isn't there yet, then write it out
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2)


def physicalQubits(qc):
    #Where each of the circuit's own qubits ended up on the chip
    return list(qc.layout.final_index_layout())


def fetch(jobId, local):
    """Get the shots of a job that already ran, plus the qubits each circuit used.

    local is the same circuit list built again on this computer. We need it for
    the register names and metadata. The physical qubits come from the circuits
    IBM stored with the job, because transpiling again today could pick different
    qubits if the calibration changed since we submitted."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    job = QiskitRuntimeService().job(jobId)
    print(f"Job {jobId} on {job.backend().name}: {job.status()}")

    #The circuits that actually ran, in the order we sent them
    try:
        sent = [item.circuit for item in job.inputs["quantum_program"].items]
    except Exception as e:
        raise RuntimeError(f"couldn't read the job's circuits back ({e})") from e
    if len(sent) != len(local):
        raise RuntimeError(f"job has {len(sent)} circuits but we built {len(local)}, "
                           "use the same --distances/--rounds as the original run")

    qubits = []
    for i, (s, t) in enumerate(zip(sent, local)):
        #Make sure circuit i in the job is the same experiment as our circuit i
        if [c.name for c in s.cregs] != [c.name for c in t.cregs]:
            raise RuntimeError(f"circuit {i} has different registers than ours")
        if s.metadata and any(s.metadata.get(k) != t.metadata.get(k)
                              for k in ("code", "check", "distance", "initState")):
            raise RuntimeError(f"circuit {i} metadata {s.metadata} doesn't match ours")

        if s.layout is not None:
            qubits.append(physicalQubits(s))
        else:
            #No layout stored, so only trust ours if it uses the exact same qubits
            used = sorted({s.find_bit(q).index for inst in s.data for q in inst.qubits})
            mine = physicalQubits(t)
            if sorted(mine) != used:
                raise RuntimeError(f"circuit {i} ran on qubits {used}, ours would use {mine}")
            qubits.append(mine)

    memories = circuits.resultToMemory(job.result(), local)
    return job.backend(), qubits, memories


def load(path):
    """Load a saved run as a list of (metadata, memory) to pass to decode.decode."""
    with open(path) as f:
        record = json.load(f)
    return [(r["metadata"], r["memory"]) for r in record["runs"]]


def main():
    p = argparse.ArgumentParser(description="Run the repetition codes on hardware.")
    p.add_argument("--backend", default="ibm_rensselaer", help="device name (default: ibm_rensselaer)")
    p.add_argument("--fake", action="store_true", help="dry run on FakeNighthawk")
    p.add_argument("--shots", type=int, default=5000)
    p.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--mid-circuit", action="store_true",
                   help="use the backend's faster measure_2/reset_2")
    p.add_argument("--job-id", help="don't submit, just download this finished job "
                   "(give the same --distances/--rounds/--shots/--mid-circuit as the original run)")
    args = p.parse_args()

    backend = getBackend(args.backend, args.fake)
    transpiled = buildCircuits(backend, args.distances, args.rounds, midCircuit=args.mid_circuit)

    if args.job_id:
        # Already ran, just download it
        jobId = args.job_id
        backend, qubits, memories = fetch(jobId, transpiled)
    else:
        print(f"{len(transpiled)} circuits x {args.shots} shots on {backend.name}")
        # One job for everything, results come back in the same order
        memories, jobId = circuits.runHardware(transpiled, backend, shots=args.shots,
                                               midCircuitOps=args.mid_circuit,
                                               jobLog=JOB_LOG, returnJobId=True)
        qubits = [physicalQubits(t) for t in transpiled]

    # Save the raw shots before anything else can go wrong
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "fake" if args.fake else "hw"
    path = os.path.join("data", "raw", f"repetition_{tag}_{backend.name}_{stamp}.json")
    save(path, backend, args.shots, [t.metadata for t in transpiled], qubits,
         memories, args, jobId)
    print(f"Saved raw shots to {path}")

    # Decode each run and compare against a majority vote and the unencoded qubit
    print("Logical error rate: matching decoder vs majority vote")
    for t, mem in zip(transpiled, memories):
        m = t.metadata
        res = decode.decode(mem, m)
        if m["code"] == "unencoded":
            print(f"  unencoded |{m['initState']}> for {m['check']} d={m['distance']:2d}  "
                  f"waited {m['duration_dt'] * backend.dt * 1e6:.2f} us   "
                  f"{res['logical_error_rate']:.4f} +/- {res['std_err']:.4f}")
        else:
            print(f"  {m['check']} |{m['initState']}> d={m['distance']:2d}  decoded "
                  f"{res['logical_error_rate']:.4f} +/- {res['std_err']:.4f}   "
                  f"majority {res['raw_error_rate']:.4f}")


if __name__ == "__main__":
    main()
