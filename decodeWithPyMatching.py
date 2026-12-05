'''
This file contains the functions that set up circuits in surfaceCode.py 
for minimum weight perfect matching using pyMatching

createParityCheck() creates matrices used in pyMatching for decoding the measured syndromes
decodeError() decodes errors using pyMatching

Expected behavior for the decode function(In noiseless environment):
Surface code with initial state = |0>,  Z error rate should be 0, X error rate fluctuates
Surface code with initial state = |+>,  X error rate should be 0, Z error rate fluctuates
'''

import pymatching
import surfaceCode as sc
import numpy as np
from qiskit_aer import AerSimulator

def createParityCheck(distance:int, type:str):
    #Calls grid and format them into suitable parity check matrices
    #This function will return one for z and one for x as well as their logical operators
    if type == "rotated":
        grid = sc.getXGridZGrid(distance, distance)
        ancillaSize = (distance * distance - 1) // 2
        rowSize = distance * distance
        zMatrix = np.zeros((ancillaSize, rowSize), dtype=np.uint8)
        xMatrix = np.zeros((ancillaSize, rowSize), dtype=np.uint8)
        idx = 0
        #Initialize for the weight 4 stabilizers
        for i in range(len(grid['zGrid'])):
            for j in range(len(grid['zGrid'][i])):
                zMatrix[idx, grid['zGrid'][i][j]] = 1
                xMatrix[idx, grid['xGrid'][i][j]] = 1
            idx += 1

        for i in range(len(grid['zTop'])):
            for j in range(len(grid['zTop'][i])):
                zMatrix[idx, grid['zTop'][i][j]] = 1
                xMatrix[idx, grid['xLeft'][i][j]] = 1
            idx += 1

        for i in range(len(grid['zBottom'])):
            for j in range(len(grid['zBottom'][i])):
                zMatrix[idx, grid['zBottom'][i][j]] = 1
                xMatrix[idx, grid['xRight'][i][j]] = 1
            idx += 1

        #Find the logical operators. For logical operator x, it is along the top, while z is along left side
        logical_x = np.zeros((1, rowSize), dtype=np.uint8)
        for i in range(distance):
            logical_x[0][i] = 1
        logical_z = np.zeros((1, rowSize), dtype=np.uint8)
        for i in range(distance):
            logical_z[0][i * distance] = 1
        return [zMatrix, xMatrix, logical_z, logical_x]
    elif type == "unrotated":
        grid = sc.unrotatedGridV2(distance)
        rowSize = distance*(distance - 1)
        colSize = distance**2 + (distance - 1)**2

        zMatrix = np.zeros((rowSize, colSize), dtype=np.uint8)
        xMatrix = np.zeros((rowSize, colSize), dtype=np.uint8)

        idx = 0

        # Initialize for the weight 4 stabilizers
        for i in range(len(grid['zGrid'])):
            for j in range(len(grid['zGrid'][i])):
                zMatrix[idx, grid['zGrid'][i][j]] = 1
                xMatrix[idx, grid['xGrid'][i][j]] = 1
            idx += 1

        for i in range(len(grid['zTop'])):
            for j in range(len(grid['zTop'][i])):
                zMatrix[idx, grid['zTop'][i][j]] = 1
                xMatrix[idx, grid['xLeft'][i][j]] = 1
            idx += 1

        for i in range(len(grid['zBottom'])):
            for j in range(len(grid['zBottom'][i])):
                zMatrix[idx, grid['zBottom'][i][j]] = 1
                xMatrix[idx, grid['xRight'][i][j]] = 1
            idx += 1

        #The same as rotated, get logical operators
        logical_x = np.zeros((1, colSize), dtype=np.uint8)
        for i in range(distance):
            logical_x[0][i] = 1
        logical_z = np.zeros((1, colSize), dtype=np.uint8)
        for i in range(distance):
            logical_z[0][i * distance] = 1
        return [zMatrix, xMatrix, logical_z, logical_x]
    else:
        raise ValueError("Type must be either 'rotated' or 'unrotated'")

def decodeError(result,  zParityCheck, xParityCheck, logicZ, logicX, shots, p):
    for outcome, count in result.items():
        #Extract the different outcomes measured
        #The order of the bit strings is reversed of the order that it is measured
        #We measured in the order zAncilla -> xAncilla -> data in surface code circuit
        #The order of bitstring is data -> x -> z
        #dataStr, synXStr, synZStr = outcome.split(" ")

        #The code may be ran for many rounds, which we are unaware of
        #We will extract the syndrome measured from the last round
        parsed = outcome.split(" ")
        dataStr = parsed[0]
        synXStr = parsed[-2]
        synZStr = parsed[-1]

        #Convert the data from string to integer
        dataBits = np.array([int(i) for i in dataStr[::-1]], dtype=np.uint8)
        synXBits = np.array([int(i) for i in synXStr[::-1]], dtype=np.uint8)
        synZBits = np.array([int(i) for i in synZStr[::-1]], dtype=np.uint8)

        #We need 2 decoders, one for x and 1 for z
        #Calculate the weight, feed it to pymatching for minimum weight perfect matching
        weight = np.log((1 - p) / p)
        xweights = np.full(xParityCheck.shape[1], weight)
        zweights = np.full(zParityCheck.shape[1], weight)

        matchZ = pymatching.Matching.from_check_matrix(
            zParityCheck,
            weights=zweights,
            faults_matrix=logicZ,
            use_virtual_boundary_node=True
        )
        matchX = pymatching.Matching.from_check_matrix(
            xParityCheck,
            weights=xweights,
            faults_matrix=logicX,
            use_virtual_boundary_node=True)

        #Extract virtual syndrome from data qubit
        vSynZ = (synZBits + zParityCheck @ dataBits) % 2
        vSynX = (synXBits + xParityCheck @ dataBits) % 2

        #Combine virtual and measured syndrome to full syndrome before pymatching decode
        fullZSyn = np.vstack([synZBits % 2, vSynZ])
        fullXSyn = np.vstack([synXBits % 2, vSynX])

        predZFlips = matchZ.decode_batch(fullZSyn)
        predXFlips = matchX.decode_batch(fullXSyn)

        #Extract pymatching result, calculate error rate for x and z
        obsZ = (dataBits @ logicZ.T) % 2
        obsX = (dataBits @ logicX.T) % 2

        logZErr = np.any(predZFlips != obsZ, axis=1)
        logXErr = np.any(predXFlips != obsX, axis=1)

        #Calculate the number of error detected and error rate
        numZErr = np.sum(logZErr)
        numXErr = np.sum(logXErr)

        logZErrRate = numZErr / shots
        logXErrRate = numXErr / shots

        print(f"The number of z bit flip errors detected: {numZErr}")
        print(f"The number of x bit flip errors detected: {numXErr}")

        print(f"Logical Z error rate, from z syndromes: {logZErrRate}")
        print(f"Logical X error rate, from x syndromes: {logXErrRate}")

        res = {}
        res['numZErr'] = numZErr
        res['numXErr'] = numXErr
        res['logZErrRate'] = logZErrRate
        res['logXErrRate'] = logXErrRate

        return res

if __name__ == '__main__':
    pC1 = createParityCheck(3, "rotated")
    circuit = sc.makeRotatedSC(3, 1, initState="+")
    sim = AerSimulator()
    counts = sim.run(circuit, shots=200).result().get_counts()
    logicalErrors = decodeError(counts, pC1[0], pC1[1], pC1[2], pC1[3], 200, 0.02)
    print("Rotated parity checks")
    print(pC1[0])
    print(pC1[1])
    print(pC1[2])
    print(pC1[3])
    print("-"*20)

    print(logicalErrors)

    pC2 = createParityCheck(3, "unrotated")
    print("Unrotated parity checks")
    print(pC2[0])
    print(pC2[1])
    print(pC2[2])
    print(pC2[3])
    print("-"*20)

    circuit2 = sc.makeUnrotatedSC(3, 1, initState="+")
    counts2 = sim.run(circuit2, shots=200).result().get_counts()
    logicalErrors2 = decodeError(counts2, pC2[0], pC2[1], pC2[2], pC2[3], 200, 0.02)
    print(logicalErrors2)




