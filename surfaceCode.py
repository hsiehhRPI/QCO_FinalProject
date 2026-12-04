from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit_aer import Aer, AerSimulator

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

    #Format the output
    ret = {}
    ret['xGrid'] = xPatch
    ret['zGrid'] = zPatch
    ret['zTop'] = zTopEdge
    ret['zBottom'] = zBottomEdge
    ret['xLeft'] = xLeftEdge
    ret['xRight'] = xRightEdge
    return ret

def unrotatedGrid(distance):
    #The qubits will be organized on a (2 * distance -1) x (2 * distance - 1) grid
    #On even rows, the qubits are on even columns, and the exact opposite on odd rows
    #So each qubit index will be (even, even) or (odd, odd) on the grid

    #Stabilizer locations, these are defined by 4 neighboring qubits
    xPatch = []
    zPatch = []

    #Stabilizer locations, defined by 3 neighboring qubits
    #(i.e. these are on the edge of the grid)
    xLeft = []      #Neighboring the left edge of the grid
    xRight = []     #Neighboring the right edge of the grid
    zTop = []       #Neighboring the top edge of the grid
    zBottom = []    #Neighboring the bottom edge of the grid

    '''
    This is how this grid is ordered
    Distance = 3 example
    0   1   2
      3   4
    5   6   7
      8   9
    10  11  12
    '''

    idx = -1
    sideLen = 2 * distance - 1
    for i in range(sideLen):
        for j in range(sideLen):
            if i % 2 == 0 and j % 2 != 0:
                #This is a z stabilizer
                if i == 0:
                    #Borders top edge, defined by 3 points
                    zTop.append([idx, idx + 1, idx + distance])
                elif i == sideLen-1:
                    #Borders bottom edge, defined by 3 points
                    zBottom.append([idx - distance +1 , idx, idx+1])
                else:
                    zPatch.append([idx - distance + 1, idx, idx + 1, idx + distance])
                    #Internal, defined by 4 points

            elif i % 2 != 0 and j % 2 == 0:
                #This is an x stabilizer
                if j == 0:
                    #Borders left edge, defined by 3 points
                    xLeft.append([idx - distance + 1, idx + 1, idx + distance])
                elif j == sideLen-1:
                    #Borders right edge, defined by 3 points
                    xRight.append([idx - distance + 1, idx, idx + distance])
                else:
                    #Internal, defined by 4 points
                    xPatch.append([idx - distance + 1, idx, idx + 1, idx + distance])
            else:
                #We just passed by a qubit, increment the current qubit number
                idx += 1

    #Format the result
    ret = {}
    ret['xGrid'] = xPatch
    ret['zGrid'] = zPatch
    ret['zTop'] = zTop
    ret['zBottom'] = zBottom
    ret['xLeft'] = xLeft
    ret['xRight'] = xRight
    return ret

def unrotatedGridV2(distance:int):
    xPatch = []
    zPatch = []
    xLeft = []
    xRight = []
    zTop = []
    zBottom = []

    '''
        For a distance = 3 example, this is how the qubits are numbered
        0   1   2
          9   10
        3   4   5
          11  12
        6   7   8
    '''
    dSquared = distance**2

    for i in range(distance):
        for j in range(distance):
            idx = i * distance + j
            #Deal with the stabilizers on the edges first
            if i == 0 and idx + 1 < distance:
                zTop.append([idx, idx + 1,dSquared + j])
            if j == 0 and idx + distance < dSquared:
                xLeft.append([idx, idx + distance, dSquared+i*(distance-1)])
            if i == distance - 1 and idx + 1 < dSquared:
                zBottom.append([idx, idx + 1, dSquared + (distance-1)*(i-1) + j])
            if j == distance - 1 and idx + distance < dSquared:
                xRight.append([idx, idx + distance, (dSquared + (distance-1) * i + (j - 1))])
            #The interior stabilizers(weight = 4)
            #Check if the point is interior
            if j != 0  and j != distance-1 and idx + distance < dSquared:
                #X grid stabilizer
                xPatch.append([idx, idx + distance, dSquared+i*(distance-1)+(j-1), dSquared+i*(distance-1)+j])
            if i != 0 and i != distance-1 and idx + 1 < distance * (i+1):
                #Z grid stabilizer
                zPatch.append([idx, idx+1, dSquared+(i-1)*(distance-1)+j, dSquared+i*(distance-1)+j])

    # Format the result
    ret = {}
    ret['xGrid'] = xPatch
    ret['zGrid'] = zPatch
    ret['zTop'] = zTop
    ret['zBottom'] = zBottom
    ret['xLeft'] = xLeft
    ret['xRight'] = xRight
    return ret


#Using the grid above, we construct the surface code
#Constructing rotated surface code
def makeRotatedSC(distance:int, numRounds:int, initState:str="0"):
    #The distance must be an integer >= 3
    if distance % 2 == 0 or distance < 3:
        raise ValueError('Distance must be an odd integer >= 3')
    planarGrid = getXGridZGrid(rows=distance, cols=distance)

    #Establish qubits
    gridRegister = QuantumRegister(distance * distance, name="dataQubit")
    xAncSize = len(planarGrid['xGrid']) + len(planarGrid['xLeft']) + len(planarGrid['xRight'])
    zAncSize = len(planarGrid['zGrid']) + len(planarGrid['zTop']) + len(planarGrid['zBottom'])
    print(xAncSize, zAncSize)
    xAncilla = QuantumRegister(xAncSize, name="xAncilla")
    zAncilla = QuantumRegister(zAncSize, name="zAncilla")

    #Classical registers for storing the result
    #We need 1 qubit for measurement per stabilizer
    #syndrome_bits = [ClassicalRegister(xAncSize+zAncSize, f"round_{r}") for r in range(numRounds)]
    zSyn = [ClassicalRegister(zAncSize, name=f"syn_z_r{r}") for r in range(numRounds)]
    xSyn = [ClassicalRegister(xAncSize, name=f"syn_x_r{r}") for r in range(numRounds)]

    result_bits = ClassicalRegister(distance*distance, "result")

    #Create the circuit, defaults to init state is 0
    circuit = QuantumCircuit(gridRegister, zAncilla, xAncilla, *zSyn, *xSyn, result_bits)

    if initState == "1":
        # Get the qubits situated on the top row
        topQubits = []
        for i in range(distance):
            topQubits.append(i*distance)
        circuit.x(topQubits)
    elif initState == "+":
        circuit.h(gridRegister)
    elif initState == "-":
        topQubits = []
        for i in range(distance):
            topQubits.append(i)
        circuit.x(topQubits)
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

    #We are going to barrier so that the gates does not get changed when transpiled
    for i in range(numRounds):
        circuit.reset(zAncilla)
        circuit.reset(xAncilla)
        circuit.barrier()

        # Put xAncilla into superposition
        circuit.h(xAncilla)
        circuit.barrier()

        #Entangle z stabilizers
        for idx, stabilizer in zStable:
            for j in stabilizer:
                circuit.cx(gridRegister[j], zAncilla[idx])
            circuit.barrier()

        #Entangle x stabilizers
        for idx, stabilizer in xStable:
            for j in stabilizer:
                circuit.cx(xAncilla[idx], gridRegister[j])
            circuit.barrier()
        #Convert back to computational basis because H^2 = I
        circuit.h(xAncilla)
        circuit.barrier()

        circuit.measure(zAncilla, zSyn[i])
        circuit.measure(xAncilla, xSyn[i])

    #Return to computational position after being in superposition
    if initState == "+" or initState == "-":
        circuit.h(gridRegister)
    circuit.measure(gridRegister, result_bits)
    return circuit
    #raise NotImplementedError

def makeUnrotatedSC(distance, numRounds,initState:str="0"):
    #Establish the qubits we need
    numQubits = distance**2 + (distance-1)**2
    gridRegister = QuantumRegister(numQubits, name="dataQubits")
    ancillaSize = distance * (distance -1)
    zAncilla = QuantumRegister(ancillaSize, name="zAncilla")
    xAncilla = QuantumRegister(ancillaSize, name="xAncilla")

    #Classical registers
    xSyndrome = [ClassicalRegister(ancillaSize, f"xsym_round_{r}") for r in range(numRounds)]
    zSyndrome = [ClassicalRegister(ancillaSize, f"zsym_round_{r}") for r in range(numRounds)]
    result_bits = ClassicalRegister(numQubits, "result")

    #Construct the circuit
    circuit = QuantumCircuit(gridRegister, zAncilla, xAncilla, *zSyndrome, *xSyndrome, result_bits)

    if initState == "1":
        #Get the qubits situated on the top row
        topQubits = []
        for i in range(numQubits):
            topQubits.append(i)
        circuit.x(topQubits)
    elif initState == "+":
        circuit.h(gridRegister)
    elif initState == "-":
        topQubits = []
        for i in range(numQubits):
            topQubits.append(i)
        circuit.x(topQubits)
        circuit.h(gridRegister)
    circuit.barrier()

    #Get stabilizer information
    #uGrid = unrotatedGrid(distance)
    uGrid = unrotatedGridV2(distance)

    zStable = []
    for i in uGrid['zTop']:
        zStable.append(i)
    for i in uGrid['zGrid']:
        zStable.append(i)
    for i in uGrid['zBottom']:
        zStable.append(i)

    xStable = []
    for i in uGrid['xLeft']:
        xStable.append(i)
    for i in uGrid['xGrid']:
        xStable.append(i)
    for i in uGrid['xRight']:
        xStable.append(i)

    for i in range(numRounds):
        circuit.reset(zAncilla)
        circuit.reset(xAncilla)
        circuit.barrier()

        #Put x ancilla qubits in super position
        circuit.h(xAncilla)
        circuit.barrier()

        #Insert the gates
        for idx, stabilizer in enumerate(zStable):
            for q in stabilizer:
                circuit.cx(gridRegister[q], zAncilla[idx])
            circuit.barrier()

        for idx, stabilizer in enumerate(xStable):
            for q in stabilizer:
                circuit.cx(xAncilla[idx], gridRegister[q])
            circuit.barrier()

        #Return to original position
        circuit.h(xAncilla)
        circuit.barrier()

        #Measure the syndrome
        circuit.measure(zAncilla, zSyndrome[i])
        circuit.measure(xAncilla, xSyndrome[i])

    # Return to computational position after being in superposition
    if initState == "+" or initState == "-":
        circuit.h(gridRegister)
    circuit.measure(gridRegister, result_bits)

    return circuit
    #raise NotImplementedError

if __name__ == '__main__':
    circuit = makeRotatedSC(5, 1, initState="+")
    sim = AerSimulator()
    counts = sim.run(circuit, shots=1).result().get_counts()
    print("Outcome: ")
    for outcome, count in list(counts.items())[:5]:
        print(f"Outcome: {outcome}, count: {count}")

    grid = unrotatedGrid(5)

    circuit2 = makeUnrotatedSC(5, 1, initState="+")
    sim = AerSimulator()
    counts = sim.run(circuit2, shots=1).result().get_counts()
    for outcome, count in list(counts.items())[:5]:
        print(f"Outcome: {outcome}, count: {count}")

    print(unrotatedGridV2(3))
    ''' 
    grid = unrotatedGridV2(3)
    print(grid)
    grid2 = unrotatedGridV2(5)
    print(grid2)

    oldGrid = unrotatedGrid(3)
    print(oldGrid)
    '''
