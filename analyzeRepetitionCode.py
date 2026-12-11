'''
This file analyzes the repetition code results under three experimental conditions:
1. Noiseless Aer Simulation
2. Noisy Aer Simulation (every noise preset in noise.py, on FakeNighthawk)
3. Hardware Result (the saved job in data/raw/)

Each condition has 12 circuits:
ZZ checks, initState = "0", d = 3, 5, 7
XX checks, initState = "+", d = 3, 5, 7
plus an unencoded qubit for each one, waiting as long as that code takes
'''
import argparse
import glob
import json
import os
import warnings

from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeNighthawk

import circuits
import decode
import noise


def circuitName(m):
    """Short name for a circuit, like ZZ3_0 or U_XX5_plus for its unencoded baseline."""
    state = "plus" if m["initState"] == "+" else m["initState"]
    name = f"{m['check']}{m['distance']}_{state}"
    return name if m["code"] == "repetition" else f"U_{name}"


def describe(m, phys):
    #What the circuit is, so each entry makes sense on its own
    entry = {"type": m["code"], "check": m["check"], "distance": m["distance"],
             "initState": m["initState"], "physical_qubits": phys}
    if m["code"] == "unencoded":
        entry["wait_dt"] = m["duration_dt"]
    return entry


def logicalErrors(memory, m):
    """Decode the shots and count the logical errors, with and without the decoder."""
    res = decode.decode(memory, m)
    out = {
        "numErr": res["failures"],
        "logErrRate": res["logical_error_rate"],
        "stdErr": res["std_err"],
    }
    #The unencoded qubit has nothing to decode, so the majority vote would just repeat it
    if m["code"] == "repetition":
        out["numErrMajority"] = round(res["raw_error_rate"] * res["shots"])
        out["majorityErrRate"] = res["raw_error_rate"]
    return out


def rebuild(record, backend):
    """Build the hardware circuits again, on the same physical qubits they ran on."""
    out = []
    for r in record["runs"]:
        m = r["metadata"]
        #Same circuit as the job, the unencoded one waits exactly as long as on hardware
        if m["code"] == "unencoded":
            qc = circuits.makeUnencoded(m["duration_dt"], m["initState"])
        else:
            qc = circuits.makeRepetitionCode(m["distance"], numRounds=m["rounds"],
                                             initState=m["initState"], check=m["check"])
        #Put it on the hardware qubits, if FakeNighthawk has the same connections
        try:
            t = transpile(qc, backend=backend, optimization_level=1,
                          initial_layout=r["physical_qubits"], seed_transpiler=1)
        except Exception:
            print(f"  {circuitName(m)}: hardware qubits don't fit FakeNighthawk, "
                  "using its own layout")
            t = circuits.transpileFor(backend, qc)
        t.metadata = m
        out.append(t)
    return out


def save(path, data):
    #Make the folder if it isn't there yet, then write it out
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {path}")


# measure_2 / reset_2 times on ibm_rensselaer (we checked on 2026-12-09)
# FakeNighthawk doesn't have them, so we have to put them in by hand
MEAS2_DURATION = 1.38e-6
RESET2_DURATION = 1.412e-6


def presetsFor(record):
    """Noise presets to simulate. A measure_2 run also gets full with rensselaer's shorter times."""
    presets = dict(noise.PRESETS)
    if record.get("mid_circuit_ops"):
        #This also shortens the final data measure, which stays a normal measure on hardware
        presets["full_meas2"] = noise.NoiseConfig(measure_duration=MEAS2_DURATION,
                                                  reset_duration=RESET2_DURATION)
    return presets


def pickTag(record, tag=None):
    #measure_2 runs get a tag automatically, so they can't overwrite the original analysis
    if tag is None and record.get("mid_circuit_ops"):
        return "meas2"
    return tag


def outPath(name, tag=None):
    #Tagged runs get their own files,
    return f"analysis/repetition_{tag}_{name}.json" if tag else f"analysis/repetition_{name}.json"


if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description="Logical error rates for the repetition code.")
    p.add_argument("hardware_file", nargs="?", help="saved hardware run (default: newest in data/raw/)")
    p.add_argument("--tag", help="add this to the output file names (measure_2 runs get 'meas2')")
    args = p.parse_args()

    #Use the file given, or the newest hardware run
    hwPath = args.hardware_file or sorted(glob.glob("data/raw/repetition_hw_*.json"))[-1]
    with open(hwPath) as f:
        record = json.load(f)
    shots = record["shots"]
    tag = pickTag(record, args.tag)
    print(f"Hardware file: {hwPath} ({shots} shots)")

    backend = FakeNighthawk()
    transpiled = rebuild(record, backend)
    qubits = [r["physical_qubits"] for r in record["runs"]]
    header = {"shots": shots, "rounds": record["rounds"], "hardware_file": hwPath,
              "job_id": record.get("job_id")}

    # Noiseless Aer Simulation, should give 0 logical errors everywhere
    sim = AerSimulator(method="stabilizer", seed_simulator=1)
    noiseless = {"simulation": "NoiselessAer", **header}
    shotAnalysis = {}
    for t, phys in zip(transpiled, qubits):
        m = t.metadata
        memory = sim.run(t, shots=shots, memory=True).result().get_memory()
        result = describe(m, phys)
        result["logicalErrors"] = logicalErrors(memory, m)
        shotAnalysis[circuitName(m)] = result
    noiseless[f"{shots}"] = shotAnalysis
    save(outPath("noiselessAer", tag), noiseless)

    print("\n Noiseless Simulation Complete, starting Noisy Aer Simulation \n")

    # Noisy Aer Simulation, one entry per circuit per noise preset
    # Uses IBM FakeNighthawk's calibration through noise.py
    noisy = {"simulation": "NoisyAer", **header}
    shotAnalysis = {}
    for t, phys in zip(transpiled, qubits):
        m = t.metadata
        for preset, cfg in presetsFor(record).items():
            memory = noise.run(t, backend, cfg, shots=shots, seed=1, memory=True)
            #A new dict every time, so each preset keeps its own numbers
            result = describe(m, phys)
            result["NoiseType"] = preset
            result["logicalErrors"] = logicalErrors(memory, m)
            shotAnalysis[f"{circuitName(m)}_{preset}"] = result
        print(f"  {circuitName(m)} done")
    noisy[f"{shots}"] = shotAnalysis
    save(outPath("noisyAer", tag), noisy)

    print("\n Noisy Simulation Complete, starting Hardware analysis \n")

    # Hardware result analysis, straight from the saved shots
    hardware = {"simulation": "Hardware", "backend": record["backend"], **header}
    shotAnalysis = {}
    for r in record["runs"]:
        m = r["metadata"]
        result = describe(m, r["physical_qubits"])
        result["logicalErrors"] = logicalErrors(r["memory"], m)
        shotAnalysis[circuitName(m)] = result
    hardware[f"{shots}"] = shotAnalysis
    save(outPath("Hardware", tag), hardware)

    #Quick summary so we don't have to open the files
    print(f"\n{'circuit':14s} {'noiseless':>10s} {'noisy(full)':>12s} {'hardware':>10s}")
    for name, hw in hardware[f"{shots}"].items():
        nl = noiseless[f"{shots}"][name]["logicalErrors"]["logErrRate"]
        ny = noisy[f"{shots}"][f"{name}_full"]["logicalErrors"]["logErrRate"]
        print(f"{name:14s} {nl:10.4f} {ny:12.4f} {hw['logicalErrors']['logErrRate']:10.4f}")
