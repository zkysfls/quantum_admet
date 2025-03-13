#!/bin/bash

python3 train_elivagar_circuits.py \
--dataset ames \
--circs_dir '/home/zhengk5/experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/AMES' \
--device_name ibm_rensselaer \
--encoding_type angle \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_data_reps 1 \
--noise_importance 0.25 \
--num_data_for_rep_cap 32 \
--num_params_for_rep_cap 32 \
--num_cdcs 32 \
--num_circs 2500 \
--num_candidates_per_circ 10 \
--num_epochs 200 \
--batch_size 256 \
--learning_rate 0.01 \
--dataset_file_extension npy