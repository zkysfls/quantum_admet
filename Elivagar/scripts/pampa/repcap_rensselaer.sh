#!/bin/bash

python3 compute_rep_cap.py \
--dataset ames \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir /home/zhengk5/experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/AMES \
--imbalance True
