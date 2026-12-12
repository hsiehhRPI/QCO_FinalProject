# QCO_FinalProject


## Repository structure

```
QCO_FinalProject/
├── layout.py                    # Nighthawk grid layout + qubit picking (shared, Fifi)
├── noise.py                     # noise model split into presets (gate, readout, idle, crosstalk; Meher)
│
│   # Surface code (Fifi)
├── surfaceCode.py               # rotated / unrotated surface code circuits
├── decodeWithPyMatching.py      # parity check matrices + PyMatching decoder for the surface code
├── surfaceCodeHardware.py       # submits the 3 surface code hardware jobs
├── retrieveSCHardware.py        # downloads a finished hardware job by job id
├── parseSurfaceCodeOutput.py    # formats results and saves them as JSON
├── analyzeSurfaceCode.py        # noiseless Aer vs noisy Aer vs hardware
├── makeSurfaceCodeFigures.py    # surface code figures
├── scHardwareResult/            # raw surface code hardware results (512 / 1024 / 2048 shots)
│
│   # Repetition code (Meher)
├── circuits.py                  # repetition code + unencoded qubit circuits
├── submit.py                    # builds, submits, and saves repetition code jobs 
├── decode.py                    # matching graph + PyMatching decoder for the repetition code
├── correlations.py              # detection events and p_ij
├── analyzeRepetitionCode.py     # noiseless Aer vs noisy Aer presets vs hardware
├── analyzeCorrelations.py       # p_ij from hardware vs noisy Aer
├── makeRepetitionFigures.py     # repetition code figures
├── data/raw/                    # saved repetition code shots + jobs.log
│
├── analysis/                    # analyzed results JSON files for both codes
├── report/figures/              # figures used in the report
└── tests/
    └── test_midcircuit.py       # tests for measure_2 / reset_2 support
```

# Correlated Errors and Decoder Performance on IBM Nighthawk 

## Access CCI
Log in to CCI via a CCI account through landing pad, ssh to dcsfen01
cd to scratch/

Export the proxy via these command, see lab02 file for more information


## Environment and required Python Packages

Use the course environment with NumPy, Qiskit, Qiskit Aer, Qiskit IBM Runtime, Matplotlib, PyMatching. 
The venv tested on CCI was Python 3.12.15, Qiskit 2.5.2, Aer 0.17.0, and Runtime 0.47.0.

```sh
conda create --name qecDecodeSCRC --override-channels -c conda-forge \
  python=3.12 qiskit=2.5.2 qiskit-ibm-runtime=0.47.0 \
  'numpy>=2,<3' 'scipy>=1.14' psutil matplotlib pytest pip
conda activate qecDecodeSCRC
python -m pip install --only-binary=:all: --no-deps 'qiskit-aer==0.17.0'
python -m pip check

#Install pymatching
pip install pymatching --upgrade
```

## Surface Code Experiment
Submit hardware jobs: 3 jobs will be submitted by running this command
The job id and number of shots will be outputted to terminal, keep track of them, copy it to somewhere safe
If this is not recorded, they are also accessible on IBM Quantum Platform
```sh
python surfaceCodeHardware.py
```

Retrieve hardware jobs
Use the following commandline to access the retrieve file to get the result
``` commandline
vim retrieveSCHardware.py
```

Wait for the job to finish, you can see the status of the job on IBM Quantum Platform via your IBM Quantum account.
In retrieveSCHardware.py, you should see the following section:

    '''CHANGE THIS EVERY TIME'''
    job_id = "INSERT JOB ID HERE"
    shots = "INSERT NUMBER OF SHOT "
    '''----------------------'''
Paste in corresponding number of shots and run the command

```sh
python retrieveSCHardware.py
```

Repeat this process for all 3 hardware jobs. The retrieved result will be stored in results/


Run Analysis (DO NOT run the analysis before submitting quantum job and retrieving the result)
```sh
python analyzeSurfaceCode.py
```
The final result will be stored in analysis/
The analyzed result will be in 3 separate json files: noiselessAer.json, Hardware.json, and noisyAer.json


## Repetition Code Experiment
Use the same environment as above but it was also tested locally with Qiskit 2.6.3, Aer 0.18.4, Runtime 0.52.1 and PyMatching 2.4.0.
Hardware runs need an IBM Quantum account saved with `QiskitRuntimeService.save_account(...)`.

Dry run (local, free): check everything end to end on FakeNighthawk before using hardware time
```sh
python submit.py --fake
```

Submit hardware job: 1 job with 12 circuits will be submitted to ibm_rensselaer by running this command
(defaults: d = 3, 5, 7, 3 rounds, 5000 shots). `--mid-circuit` uses the faster measure_2/reset_2
```sh
python submit.py --mid-circuit
```
The job id is printed to terminal and also written to data/raw/jobs.log.
When the job finishes, the raw shots are saved in data/raw/ as repetition_hw_ibm_rensselaer_[date]_[time].json

If the script was stopped before the job finished, download it with the job id instead of submitting again
(give the same --distances/--rounds/--shots/--mid-circuit as the original run)
```sh
python submit.py --mid-circuit --job-id <job id>
```

Run Analysis (DO NOT run the analysis before the hardware job is finished and saved)
Both scripts use the newest file in data/raw/ unless you pass one in. measure_2 runs get the meas2 tag automatically
```sh
python analyzeRepetitionCode.py data/raw/repetition_hw_ibm_rensselaer_[date]_[time].json
python analyzeCorrelations.py data/raw/repetition_hw_ibm_rensselaer_[date]_[time].json
```
The final results are stored in analysis/
The analyzed result will be in 4 separate json files: repetition_meas2_noiselessAer.json, repetition_meas2_noisyAer.json, repetition_meas2_Hardware.json, and repetition_meas2_correlations.json

Make figures
```sh
python makeRepetitionFigures.py
```
The figures will be stored in report/figures/: rep_hardware_vs_distance.png, rep_noise_ablation.png, and rep_correlation_heatmaps.png

Main result: the report uses the 9th December 2026 measure_2 run
(job `dccsqe0290vc73964eg0`, 12 circuits x 5000 shots, 3 rounds, data/raw/repetition_hw_ibm_rensselaer_20261209_165158.json).
The December 6 and 7 runs in data/raw/ are earlier runs that used the standard measure.
