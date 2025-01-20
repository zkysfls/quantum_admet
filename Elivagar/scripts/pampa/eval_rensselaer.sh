#!/bin/bash

python3 circuit_inference.py \
--dataset caco2 \
--num_circs 250 \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 1 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--circs_dir ./experiments/caco2/elivagar_balance_0114/search_1_ibm_rensselaer \
--num_test_samples 120 \
--results_save_dir noise_sim \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial \
--use_qubit_mapping \
--qubit_mapping_filename qubit_mapping.txt \
--is_regression true