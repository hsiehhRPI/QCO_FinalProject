from turtle import distance

import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit_aer import Aer, AerSimulator
import matplotlib
import pymatching

'''
Possible resources that could be helpful
Surface code implementation:
    https://github.com/shraggy/qiskit_surface_codes-1/tree/master/surface_code
What is surface code?
    https://quantumopsschool.com/blog/surface-code/
Pymatching:
    https://github.com/oscarhiggott/PyMatching
Constructing Rotated Surface Code:
    https://github.com/qiskit-community/qiskit-qec/discussions/60
    https://quantumzeitgeist.com/what-is-the-surface-code/
Toric code:
 https://quantum.cloud.ibm.com/learning/en/courses/foundations-of-quantum-error-correction/quantum-code-constructions/toric-code

'''

#This function is from assignment 13 for mapping physical qubits
def nightHawkGrid(rows: int, cols: int) -> list[list[tuple[int, int]]]:
    # Get the layers
    l0 = []
    l1 = []
    l2 = []
    l3 = []
    # Find the grid edges, ensure there's no duplicates
    # This is so complicated
    numQubits = rows * cols
    for i in range(rows):
        for j in range(cols):
            curQubit = i * cols + j
            if j % 2 == 0 and curQubit + 1 < (i + 1) * cols:
                l0.append((curQubit, curQubit + 1))
            elif curQubit + 1 < (i + 1) * cols:
                l1.append((curQubit, curQubit + 1))

            if i % 2 == 0 and curQubit + cols < numQubits:
                l2.append((curQubit, curQubit + cols))
            elif curQubit + cols < numQubits:
                l3.append((curQubit, curQubit + cols))
    return [l0, l1, l2, l3]

def getXGridZGrid(rows: int, cols: int):
    #Collects the different grids for
    xPatch = []
    zPatch = []
    zTopEdge = []
    zBottomEdge = []
    xLeftEdge = []
    xRightEdge = []

    for i in range(rows-1):
        for j in range(cols-1):
            idx = i * cols + j
            if idx % 2 == 0:
                #This is a z patch
                zPatch.append([idx, idx+1, idx+cols, idx+cols+1])
                # Sometimes an edge may be shared with another grid
                # We only need to keep track of the vertical ones
                #Left edges
                if i % 2 == 0 and j == 0:
                    xLeftEdge.append([idx, idx + cols])
                #Right edges
                if i % 2 != 0 and j % 2 != 0 and j + 2 == cols:
                    xRightEdge.append([idx+1, idx + cols+1])
            else:
                #This is an x patch
                xPatch.append([idx, idx+1, idx+cols, idx+cols+1])
                # Sometimes an edge may be shared with another grid
                # We only need to keep track of the horizontal ones
                #Top edges
                if i == 0 and j % 2 != 0:
                    zTopEdge.append([idx, idx+1])
                # Right edges
                if i % 2 != 0 and j % 2 == 0 and i+2 == rows:
                    zBottomEdge.append([idx + cols, idx + cols + 1])
    ret = {}
    ret['xGrid'] = xPatch
    ret['zGrid'] = zPatch
    ret['zTop'] = zTopEdge
    ret['zBottom'] = zBottomEdge
    ret['xLeft'] = xLeftEdge
    ret['xRight'] = xRightEdge
    return ret

def readSCStabilizerInfo(fileName: str):
    #Read from a file for stabilizer information used for surface code initialization
    xPatch = []
    zPatch = []
    raise NotImplementedError

#Using the grid above, we construct the surface code
#Constructing rotated surface code
def makeRotatedSC(distance:int, numRounds:int, initState:str="0"):
    #The distance must be an integer >= 3
    if distance % 2 == 0 or distance < 3:
        raise ValueError('Distance must be an odd integer >= 3')
    planarGrid = getXGridZGrid(rows=distance, cols=distance)

    #Establish qubits
    gridRegister = QuantumRegister(distance * distance)
    xAncSize = len(planarGrid['xGrid']) + len(planarGrid['xLeft']) + len(planarGrid['xRight'])
    zAncSize = len(planarGrid['zGrid']) + len(planarGrid['zTop']) + len(planarGrid['zBottom'])
    xAncilla = QuantumRegister(xAncSize)
    zAncilla = QuantumRegister(zAncSize)

    #Classical registers for storing the result
    #We need 1 qubit for measurement per stabilizer
    syndrome_bits = [ClassicalRegister(xAncSize+zAncSize, f"round_{r}") for r in range(numRounds)]
    result_bits = ClassicalRegister(distance*distance, "result")

    #Create the circuit, defaults to init state is 0
    circuit = QuantumCircuit(gridRegister, zAncilla, xAncilla, *syndrome_bits, result_bits)
    #Excite the qubit to + state if input init state is +
    if initState == "+":
        circuit.h(gridRegister)
    circuit.barrier()

    #Establish stabilizers based on the grids & edges constructed
    xStable = []
    idx = 0
    for i in range(len(planarGrid['xGrid'])):
        xStable.append((idx, planarGrid['xGrid'][i]))
        idx += 1
    for i in range(len(planarGrid['xLeft'])):
        xStable.append((idx, planarGrid['xLeft'][i]))
        idx += 1
    for i in range(len(planarGrid['xRight'])):
        xStable.append((idx, planarGrid['xRight'][i]))
        idx += 1

    idx = 0
    zStable = []
    for i in range(len(planarGrid['zGrid'])):
        zStable.append((idx, planarGrid['zGrid'][i]))
        idx += 1
    for i in range(len(planarGrid['zTop'])):
        zStable.append((idx, planarGrid['zTop'][i]))
        idx += 1
    for i in range(len(planarGrid['zBottom'])):
        zStable.append((idx, planarGrid['zBottom'][i]))
        idx += 1

    for i in range(numRounds):
        circuit.reset(zAncilla)
        circuit.reset(xAncilla)

        #Put xAncilla into superposition
        circuit.h(xAncilla)

        #Entangle z stabilizers
        for idx, stabilizer in zStable:
            for j in stabilizer:
                circuit.cx(gridRegister[j], zAncilla[idx])

        #Entangle x stabilizers
        for idx, stabilizer in xStable:
            for j in stabilizer:
                circuit.cx(xAncilla[idx], gridRegister[j])
        #Convert back to computational basis because H^2 = I
        circuit.h(xAncilla)

        for k in range(xAncSize):
            circuit.measure(zAncilla[k], syndrome_bits[i][k])
            circuit.measure(xAncilla[k], syndrome_bits[i][k+xAncSize])
        circuit.barrier()

    #Return to computational position after being in superposition
    if initState == "+":
        circuit.h(gridRegister)
    circuit.measure(gridRegister, result_bits)
    return circuit
    #raise NotImplementedError

def makeUnrotatedSC(distance, numRounds,initState:str="0"):
    #Establish the qubits we need
    numQubits = (distance * distance) - (2 * distance) + 1
    gridRegister = QuantumRegister(numQubits)
    ancillaSize = distance * (distance -1)
    zAncilla = QuantumRegister(ancillaSize)
    xAncilla = QuantumRegister(ancillaSize)

    #Classical registers
    xSyndrome = [ClassicalRegister(ancillaSize, f"round_{r}") for r in range(numRounds)]
    zSyndrome = [ClassicalRegister(ancillaSize, f"round_{r}") for r in range(numRounds)]
    result_bits = ClassicalRegister(numQubits, "result")

    #Construct the circuit
    circuit = QuantumCircuit(gridRegister, zAncilla, xAncilla, *zSyndrome, *xSyndrome, result_bits)

    #If initState != "0", create the init states
    #WIP: This is only for distance = 3 for now, need to extend to other distance
    if initState == "1":
        # Logical X_L = X_0 * X_1 * X_2 (top row across smooth boundaries)
        circuit.x([0, 1, 2])
    elif initState == "+":
        circuit.h(gridRegister)
    elif initState == "-":
        circuit.x([0, 1, 2])
        circuit.h(gridRegister)
    circuit.barrier()

    #Get stabilizer information
    #WIP: Find a way to calculate the stabilizers more reliably
    


    #raise NotImplementedError

if __name__ == '__main__':
    circuit = makeRotatedSC(3, 2, initState="0")
    sim = AerSimulator()
    counts = sim.run(circuit, shots=200).result().get_counts()
    print("Outcome: ")
    for outcome, count in list(counts.items())[:5]:
        print(f"Outcome: {outcome}, count: {count}")
