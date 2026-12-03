from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.passes.layout import vf2_layout
import networkx as nx
import surfaceCode as sc
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ApplyLayout, EnlargeWithAncilla, FullAncillaAllocation, VF2Layout
'''Remove later'''
from qiskit_ibm_runtime.fake_provider import FakeNighthawk
'''------------'''
DEVICE_COLS = 10     # Nighthawk: 120 qubits on a 12 x 10 grid (taken from assignment 7)

'''Remove later'''
def backend():
    return FakeNighthawk()
'''------------'''
def mapSurfaceCodev1(backend, circuit:QuantumCircuit):
    #Map the circuits we created to the physical qubits on NightHawk
    #Use VF2Layout to help us find the correct mapping without explicitly declaring
    #which specific physical qubits to use
    #PROBLEM: UNSURE WHETHER THIS WOULD WORK FOR SURE OR NOT

    #Use the lattice layout of nighthawk chip
    nighthawkGrid = CouplingMap.from_grid(10, 12, bidirectional=True)

    #Call vf2Layout
    target = backend.target
    vf2 = VF2Layout(coupling_map=nighthawkGrid,
                    target=target,
                    strict_direction=False,
                    max_trials=500,
                    seed=42,
    )

    #Run pass manager to find if such layout exists
    passManager = PassManager([vf2])
    passManager.run(circuit)

    #Get the layout, check if vf2 found any valid mapping
    layout = passManager.property_set.get("layout")
    if layout is None:
        raise Exception("No layout found by vf2layout")
    return layout

def transpileForHardware(backend, circuit:QuantumCircuit, layout, opLev):
    transpiled = transpile(circuit, backend=backend,
                           initial_layout=layout,
                           basis_gates=['cx', 'h', 'reset', 'measure'],
                           routing_method="none",
                           optimization_level=opLev)

    #Verify if there are any swaps, if so, raise value error
    opCount = circuit.count_ops()
    tranpiled_counts = transpiled.count_ops()

    if "swap" in tranpiled_counts:
        raise ValueError("Transpiled circuit should not have SWAP gates")

    #Check if the number of 2 qubit gate is the same as the circuit before transpilation
    if opCount['cx'] != tranpiled_counts['cx']:
        raise ValueError("Transpiled circuit has different number of CX gates from original circuit")
    if opCount['h'] != tranpiled_counts['h']:
        raise ValueError("Transpiled circuit has different number of h gates from original circuit")

    #It seems like the circuit is fine, return the transpiled circuit
    return transpiled


if "__main__" == __name__:
    print("Testing layout functions")
    circuit = sc.makeRotatedSC(3, 2, "0")
    print("Circuit created")
    layout = mapSurfaceCodev1(backend(), circuit)
    transpiled1 = transpileForHardware(backend(), circuit, layout, 1)
    print("Done")
    circuit2 = sc.makeUnrotatedSC(3, 2, "0")
    print("Circuit created")
    layout2 = mapSurfaceCodev1(backend(), circuit2)
    transpiled2 = transpileForHardware(backend(), circuit2, layout2, 1)
