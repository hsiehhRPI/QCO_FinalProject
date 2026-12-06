from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
import layout
from qiskit_ibm_runtime.fake_provider import FakeNighthawk
import surfaceCode as sc
import parseSurfaceCodeOutput as parse

if __name__ == '__main__':
    print("Running hardware job")
    #backend = QiskitRuntimeService().backend("ibm_rensselaer")
    backend = FakeNighthawk()

    #Rotated surface code, distance = 3, initial state |0>
    RSCD3_0 = sc.makeRotatedSC(3, 1, "0")
    RSCD3_0Layout = layout.mapSurfaceCodev1(backend, RSCD3_0)
    isa_RSCD3_0 = layout.transpileForHardware(backend=backend, circuit=RSCD3_0, layout=RSCD3_0Layout, opLev=1)

    #Rotated surface code, distance = 3, initial state |+>
    RSCD3_plus = sc.makeRotatedSC(3, 1, "+")
    RCSD_plusLayout = layout.mapSurfaceCodev1(backend, RSCD3_plus)
    isa_RSCD3_plus = layout.transpileForHardware(backend=backend,circuit= RSCD3_plus, layout=RCSD_plusLayout, opLev=1)

    #Rotated surface code, distance = 5, initial state |0>
    RSCD5_0 = sc.makeRotatedSC(5, 1, "0")
    RSCD5_0Layout = layout.mapSurfaceCodev1(backend, RSCD5_0)
    isa_RSCD5_0 = layout.transpileForHardware(backend=backend, circuit=RSCD5_0, layout=RSCD5_0Layout, opLev=1)

    #Rotated surface code, distance = 5, initial state |+>
    RSCD5_plus = sc.makeRotatedSC(5, 1, "+")
    RSCD5_plusLayout = layout.mapSurfaceCodev1(backend, RSCD5_plus)
    isa_RSCD5_plus = layout.transpileForHardware(backend=backend, circuit=RSCD5_plus, layout=RSCD5_plusLayout, opLev=1)

    #Unrotated surface code, distance = 3, initial state |0>
    USCD3_0 = sc.makeUnrotatedSC(3, 1, "0")
    USCD3_0Layout = layout.mapSurfaceCodev1(backend, USCD3_0)
    isa_USCD3_0 = layout.transpileForHardware(backend=backend, circuit=USCD3_0, layout=USCD3_0Layout, opLev=1)

    #Unrotated surface code, distance = 3, initial state |+>
    USCD3_plus = sc.makeUnrotatedSC(3, 1, "+")
    USCD3_plusLayout = layout.mapSurfaceCodev1(backend, USCD3_plus)
    isa_USCD3_plus = layout.transpileForHardware(backend=backend, circuit=USCD3_plus, layout=USCD3_plusLayout, opLev=1)

    #Unrotated surface code, distance = 5, initial state |0>
    USCD5_0 = sc.makeUnrotatedSC(5, 1, "0")
    USCD5_0Layout = layout.mapSurfaceCodev1(backend, USCD5_0)
    isa_USCD5_0 = layout.transpileForHardware(backend=backend, circuit=USCD5_0, layout=USCD5_0Layout, opLev=1)

    #Unrotated surface code, distance = 5, initial state |+>
    USCD5_plus = sc.makeUnrotatedSC(5, 1, "+")
    USCD5_plusLayout = layout.mapSurfaceCodev1(backend, USCD5_plus)
    isa_USCD5_plus = layout.transpileForHardware(backend=backend, circuit=USCD5_plus, layout=USCD5_plusLayout, opLev=1)

    #All the circuit names, we will run them in this order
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


    '''--------- SHOT = 512 --------'''
    #Set up sampler, we run the largest circuit first probably
    #Start with shot = 512
    sampler = Sampler(mode=backend)
    shots = 512
    job = sampler.run([(isa_RSCD3_0, None, shots),
                       (isa_RSCD3_plus, None, shots),
                       (isa_RSCD5_0, None, shots),
                       (isa_RSCD5_plus, None, shots),
                       (isa_USCD3_0, None, shots),
                       (isa_USCD3_plus, None, shots),
                       (isa_USCD5_0, None, shots),
                       (isa_USCD5_plus, None, shots),
                       ])

    #Retrieve the result
    res = job.result()

    # Record the job id
    job_id = job.job_id()
    print(job_id)

    #Format the result
    forJSON = {"backend": backend.name, "job_id":job_id, "shots":shots}
    parse.formatJSONContent(res, forJSON, circuitNames)
    parse.write_results(f"results/surfaceCode_hardware{shots}.json", forJSON)

    '''--------- SHOT = 1024 --------'''
    sampler = Sampler(mode=backend)
    shots = 1024
    job = sampler.run([(isa_RSCD3_0, None, shots),
                       (isa_RSCD3_plus, None, shots),
                       (isa_RSCD5_0, None, shots),
                       (isa_RSCD5_plus, None, shots),
                       (isa_USCD3_0, None, shots),
                       (isa_USCD3_plus, None, shots),
                       (isa_USCD5_0, None, shots),
                       (isa_USCD5_plus, None, shots),
                       ])

    # Retrieve the result
    res = job.result()

    # Record the job id
    job_id = job.job_id()
    print(job_id)

    # Format the result
    forJSON = {"backend": backend.name, "job_id": job_id, "shots": shots}
    parse.formatJSONContent(res, forJSON, circuitNames)
    parse.write_results(f"results/surfaceCode_hardware{shots}.json", forJSON)


    '''--------- SHOT = 2048 --------'''
    # Shot = 2048

    sampler = Sampler(mode=backend)
    shots = 2048
    job = sampler.run([(isa_RSCD3_0, None, shots),
                       (isa_RSCD3_plus, None, shots),
                       (isa_RSCD5_0, None, shots),
                       (isa_RSCD5_plus, None, shots),
                       (isa_USCD3_0, None, shots),
                       (isa_USCD3_plus, None, shots),
                       (isa_USCD5_0, None, shots),
                       (isa_USCD5_plus, None, shots),
                       ])

    # Retrieve the result
    res = job.result()

    # Record the job id
    job_id = job.job_id()
    print(job_id)

    # Format the result
    forJSON = {"backend": backend.name, "job_id": job_id, "shots": shots}
    parse.formatJSONContent(res, forJSON, circuitNames)
    parse.write_results(f"results/surfaceCode_hardware{shots}.json", forJSON)
