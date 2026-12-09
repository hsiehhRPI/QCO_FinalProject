'''
This file analyzes the result obtained from three experimental conditions:
1.) Noiseless Aer Simulation
2.) Noisy Aer Simulation
3.) Hardware Result

Each simulation contains 8 circuits, which are:
Rotated, d = 3, initState = "0"
Rotated, d = 3, initState = "+"
Rotated, d = 5, initState = "0"
Rotated, d = 5, initState = "+"
Unrotated, d = 3, initState = "0"
Unrotated, d = 3, initState = "+"
Unrotated, d = 5, initState = "0"
Unrotated, d = 5, initState = "+"

We analyze them under 3 different shot conditions: 512, 1024, and 2048
'''
import surfaceCode as sc
from qiskit_aer import AerSimulator
import decodeWithPyMatching as dpm
import parseSurfaceCodeOutput as parse
import layout
import noise
from qiskit_ibm_runtime.fake_provider import FakeNighthawk
import json

if __name__ == '__main__':
    #1.) Noiseless Aer Simulation, assume physical error rate = 0.02
    physError = 0.05
    states = ["0", "+", "0", "+"]
    distances = [3, 3, 5, 5]
    sim = AerSimulator()
    shots = [512, 1024, 2048]
    
    noiselessAer = {"simulation":"NoiselessAer", "PhysicalErr": physError}
    for j in range(len(shots)):
        shotAnalysis = {}
        for i in range(4):
            rotResult = {"type":"rotated", "distance":distances[i], "initState":states[i]}
            #Get the logical operator and parity check matrix for pymatching
            pC1 = dpm.createParityCheck(distances[i], "rotated")
            #Construct the matrix
            circuit = sc.makeRotatedSC(distances[i], 1, initState=states[i])
            #Run with AerSimulator and get the result
            counts = sim.run(circuit, shots=shots[j]).result().get_counts()
            #Calculate error rate with PyMatching MWPM
            logicalErrors = dpm.decodeError(counts, pC1[0], pC1[1], pC1[2], pC1[3], shots[j], physError)
            rotResult["logicalErrors"] = logicalErrors
            print(logicalErrors)
            shotAnalysis[f"R{distances[i]}_{states[i]}"] = rotResult

            #Do the same for unrotated circuits
            #Get the logical operator and parity check matrix for pymatching
            unrotResult = {"type":"unrotated", "distance":distances[i], "initState":states[i]}
            pC2 = dpm.createParityCheck(distances[i], "unrotated")
            circuit2 = sc.makeUnrotatedSC(distances[i], 1, initState=states[i])
            #Run with AerSimulator and get the result
            counts2 = sim.run(circuit2, shots=shots[j]).result().get_counts()
            #Calculate error rate with PyMatching MWPM
            logicalErrors2 = dpm.decodeError(counts2, pC2[0], pC2[1], pC2[2], pC2[3], shots[j], physError)
            unrotResult["logicalErrors"] = logicalErrors2
            print(logicalErrors2)
            shotAnalysis[f"U{distances[i]}_{states[i]}"] = unrotResult
        noiselessAer[f"{shots[j]}"] = shotAnalysis
    parse.write_results("analysis/noiselessAer.json", noiselessAer)
    
    print("\n\n\n Noiseless Simulation Complete, starting Noisy Aer Simulation \n\n\n")
    
    #2.) Noisy Aer Simulation
    #Uses IBM FakeNighthawk as backend
    backend = FakeNighthawk()
    noisyAer = {"simulation":"NoisyAer", "PhysicalErr": physError}
    #Construct the circuit
    for j in range(len(shots)):
        shotAnalysis = {}
        for i in range(4):
            #Construct rotated circuit
            rCircuit = sc.makeRotatedSC(distances[i], 1, initState=states[i])
            #Transpile circuit to fit the backend, use layout mapping function in layout.py
            isa_rcirc = layout.transpileForHardware(
                backend, rCircuit, layout.mapSurfaceCodev1(backend, rCircuit), 1)
            pC1 = dpm.createParityCheck(distances[i], "rotated")
            rotResult = {"type":"rotated", "distance":distances[i], "initState":states[i]}

            #Do the same for unrotated circuit
            uCircuit = sc.makeUnrotatedSC(distances[i], 1, initState=states[i])
            isa_ucirc = layout.transpileForHardware(
                backend, uCircuit, layout.mapSurfaceCodev1(backend, uCircuit), 1)
            pC2 = dpm.createParityCheck(distances[i], "unrotated")
            unrotResult = {"type":"unrotated", "distance":distances[i], "initState":states[i]}
            #Run the noise simulations
            for name, cfg in noise.PRESETS.items():
                #For rotated circuit, run the simulation
                rcounts = noise.run(isa_rcirc, backend, cfg, shots=shots[j], seed=1)
                #Decode the result
                rotLogErr = dpm.decodeError(rcounts, pC1[0], pC1[1], pC1[2], pC1[3], shots[j], physError)
                rotResult["NoiseType"] = name
                rotResult["logicalErrors"] = rotLogErr

                #The same for unrotated circuit,
                ucounts = noise.run(isa_ucirc, backend, cfg, shots=shots[j], seed=1)
                # Decode the result
                unrotLogErr = dpm.decodeError(ucounts, pC2[0], pC2[1], pC2[2], pC2[3], shots[j], physError)
                unrotResult["NoiseType"] = name
                unrotResult["logicalErrors"] = unrotLogErr
                shotAnalysis[f"R{distances[i]}_{states[i]}_{name}"] = rotResult
                shotAnalysis[f"U{distances[i]}_{states[i]}_{name}"] = unrotResult
        noisyAer[f"{shots[j]}"] = shotAnalysis
    parse.write_results("analysis/noisyAer.json", noisyAer)
    

    #3.) Hardware result analysis
    hardware={"simulation":"Hardware", "PhysicalErr": physError}

    circuitNames = [
        "RSCD3_0",
        "RSCD3_plus",
        "RSCD5_0",
        "RSCD5_plus",
        "USCD3_0",
        "USCD3_plus",
        "USCD5_0",
        "USCD5_plus"
    ]
    for i in range(len(shots)):
        #Get the bitstring recorded from hardware result json
        shot = {}
        with open(f"surfaceCode_hardware{shots[i]}.json", "r", encoding="utf-8") as file:
            data = json.load(file)
        #Format it into usable format for decode function
        for j in range(8):
            if j < 4:
                decodeResult = {"type":"rotated", "distance": distances[j], "initState": states[j]}
                pc = dpm.createParityCheck(distances[j], "rotated")

            else:
                decodeResult = {"type":"unrotated", "distance": distances[j-4], "initState": states[j-4]}
                pc = dpm.createParityCheck(distances[j-4], "unrotated")

            allBitStrings = data[circuitNames[j]]["fullBitStrings"]
            result = {}
            for k in range (len(allBitStrings)):
                result[allBitStrings[k]] = allBitStrings[k]
            logicError = dpm.decodeError(result, pc[0], pc[1], pc[2], pc[3], shots[i], physError)
            decodeResult["logicalErrors"] = logicError
            shot[circuitNames[j]] = decodeResult
        hardware[f"{shots[i]}"] = shot
    parse.write_results("analysis/Hardware.json", hardware)






