#!/bin/bash

python3 compute_rep_cap.py \
--dataset caco2 \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 250 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ./experiments/pampa/32_params_7_qubits/ibm_rensselaer/elivagar_balance_0103 \
--imbalance True
