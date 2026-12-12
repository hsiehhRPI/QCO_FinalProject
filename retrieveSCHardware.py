#
# Retrieve a finished job from the ibm_rensselaer and print results
# python retrieve.py
#
import parseSurfaceCodeOutput as parse
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import FakeNighthawk

# Load your runtime credentials and select a backend
service = QiskitRuntimeService()
backend = service.backend("ibm_rensselaer")

props_dict = backend.properties().to_dict()

#
# Insert Job ID from ghz.py
#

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

'''CHANGE THIS EVERY TIME'''
job_id = "INSERT JOB ID HERE"
shots = "INSERT NUMBER OF SHOTS"
'''----------------------'''

job = service.job(job_id)

# Retrieve the result
res = job.result()

# Format the result
forJSON = {"backend": backend.name, "job_id": job_id, "shots": shots}
parse.formatJSONContent(res, forJSON, circuitNames)
parse.write_results(f"results/surfaceCode_hardware{shots}.json", forJSON)
