# Quantum ADMET

A repository for QCS-ADME: Quantum Circuit Search for Drug Property Prediction with Imbalanced Data and Regression Adaptation


### 1. Environment Setup

Following the Elivagar README to properly install Elivagar first, then replace the torchquantum in the environment with the torchquantum/ in this repo.

### 2. Basic Usage

#### Generate Candidate Circuits
```bash
cd Elivagar
python3 generate_device_aware_circuits.py --dataset <dataset_name> --device_name ibm_rensselaer
```

#### Compute Representational Capacity (Classification)
```bash
python3 compute_rep_cap.py \
    --dataset <dataset_name> \
    --num_qubits 7 \
    --num_meas_qubits 1 \
    --num_samples_per_class 16 \
    --num_param_samples 32 \
    --circs_dir <path_to_circuits> \
    --encoding_type angle
```

#### Compute Regression Representational Capacity
```bash
python3 compute_reg_rep_cap.py \
    --dataset <dataset_name> \
    --num_qubits 7 \
    --num_meas_qubits 1 \
    --num_samples 32 \
    --num_param_samples 32 \
    --circs_dir <path_to_circuits> \
    --encoding_type angle \
    --sigma 1.0
```

#### Run Circuit Inference
```bash
python3 circuit_inference.py \
    --dataset <dataset_name> \
    --num_qubits 7 \
    --device_name ibm_rensselaer \
    --num_shots 2048 \
    --encoding_type angle \
    --circs_dir <path_to_circuits>
```

### 3. Example Scripts

The repository includes several example scripts in the `scripts/` directory:

- **Classification tasks**: `scripts/pampa/repcap_rensselaer.sh`
- **Regression tasks**: `scripts/pampa/reg_repcap_example.sh` 
- **Circuit evaluation**: `scripts/qcs-adme/eval_rensselaer.sh`


