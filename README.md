# QCO_FinalProject


Proposed repository structure:

QCO_FinalProject/
  src/
    surfaceCode.py    # Fifi
    layout.py         # Fifi
    circuits.py       # Meher
    submit.py      
    parse.py       
    noise.py         # Meher
    weights.py       # Fifi
    decode.py        # Meher
    analysis.py    
  data/
    raw/       
    processed/  
  tests


  Writing explanations - Meher

# Correlated Errors and Decoder Performance on IBM Nighthawk #

## Access CCI
Log in to CCI via a CCI account through landing pad, ssh to dcsfen01
cd to scratch/

Export the proxy via these command, see lab02 file for more information

##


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


## Repetition code workflow (Meher)

### Setup
Python 3.12 with qiskit 2.6, qiskit-aer 0.18, qiskit-ibm-runtime 0.52, pymatching 2.4,
numpy, scipy and matplotlib. Hardware runs need an IBM Quantum account saved
`QiskitRuntimeService.save_account(...)`.

### Steps
1. **Dry run (local, free).** Check everything end to end on FakeNighthawk:
   ```
   python submit.py --fake
   ```
2. **Hardware run** on ibm_rensselaer (defaults: d = 3 5 7, 3 rounds, 5000 shots):
   ```
   python submit.py --mid-circuit        # uses measure_2/reset_2
   ```
3. **Analysis.** Each script uses the newest file in `data/raw/`:
   ```
   python analyzeRepetitionCode.py data/raw/repetition_hw_ibm_rensselaer_[date]_[time].json --tag meas2
   python analyzeCorrelations.py   data/raw/repetition_hw_ibm_rensselaer_20261209_165158.json --tag meas2
   ```
   This writes `analysis/repetition_meas2_{noiselessAer,noisyAer,Hardware,correlations}.json`.
4. **Figures:**
   ```
   python makeRepetitionFigures.py
   ```
   This makes `rep_hardware_vs_distance.png`, `rep_noise_ablation.png` and `rep_correlation_heatmaps.png`.

### Main result
The report uses the 9 December 2026 measure_2 run
(job `dccsqe0290vc73964eg0`, 12 circuits × 5000 shots, 3 rounds).
The December 6 and 7 runs in `data/raw/` are earlier runs that used the standard measure.
