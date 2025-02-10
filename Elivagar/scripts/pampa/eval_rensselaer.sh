#!/bin/bash

python3 circuit_inference.py \
--dataset caco2 \
--num_circs 2500 \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 5 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--circs_dir ../../experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/caco2/search_10_ibm_rensselaer \
--results_save_dir noise_sim \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial \
--use_qubit_mapping \
--qubit_mapping_filename qubit_mapping.txt \
--is_regression true