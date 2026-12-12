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