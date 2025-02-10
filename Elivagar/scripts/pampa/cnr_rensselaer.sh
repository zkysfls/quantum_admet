#!/bin/bash

python3 compute_clifford_nr.py \
    --dataset caco2 \
    --num_circs 2500 \
    --num_qubits 7 \
    --num_cdcs 32 \
    --num_shots 1024 \
    --device_name ibm_rensselaer \
    --use_qubit_mapping \
    --save_cnr_scores \
    --encoding_type angle \
    --num_data_reps 1 \
    --circs_dir ../../experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/caco2 \
    --dataset_file_extension npy \
    --is_regression True