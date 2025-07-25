#!/bin/bash

python3 generate_device_aware_circuits.py \
    --target_dataset caco2 \
    --num_circs 2500 \
    --device_name ibm_rensselaer \
    --save_dir ../../experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/caco2 \
    --temp 0.5 \
    --add_rotations \
    --num_qubits 7 \
    --num_params 32 \
    --num_embeds 128 \
    --param_focus 2.0 \
    --num_trial_mappings 200 \
    --num_meas_qubits 1