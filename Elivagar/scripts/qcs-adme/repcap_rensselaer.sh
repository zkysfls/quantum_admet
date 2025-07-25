#!/bin/bash

python3 compute_rep_cap.py \
--dataset bbb_martins \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir /home/zhengk5/experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/BBB_Martins \
--imbalance True



python3 compute_rep_cap.py \
--dataset bioavailability_ma \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir /home/zhengk5/experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/bioavailability \
--imbalance True


python3 compute_rep_cap.py \
--dataset cyp2c9_substrate_carbonmangels \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir /home/zhengk5/experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/CYP2C9_Substrate_CarbonMangels \
--imbalance True




python3 compute_rep_cap.py \
--dataset cyp2c9_veith \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/CYP2C9_Veith \
--imbalance True





python3 compute_rep_cap.py \
--dataset cyp2d6_substrate_carbonmangels \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/CYP2D6_Substrate_CarbonMangels \
--imbalance True








python3 compute_rep_cap.py \
--dataset cyp2d6_veith \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/CYP2D6_Veith \
--imbalance True








python3 compute_rep_cap.py \
--dataset cyp3a4_veith \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/CYP3A4_Veith \
--imbalance True











python3 compute_rep_cap.py \
--dataset dili \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/DILI \
--imbalance False






python3 compute_rep_cap.py \
--dataset herg \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/hERG \
--imbalance True











python3 compute_rep_cap.py \
--dataset hia_hou \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/HIA_Hou \
--imbalance True










python3 compute_rep_cap.py \
--dataset pgp_broccatelli \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples_per_class 16 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--save_matrices \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/Pgp_Broccatelli \
--imbalance False




python3 compute_reg_rep_cap.py \
--dataset clearance_hepatocyte_az \
--num_qubits 7 \
--num_meas_qubits 1 \
--num_samples 32 \
--num_param_samples 32 \
--num_data_reps 1 \
--num_circs 2500 \
--dataset_file_extension npy \
--encoding_type angle \
--circs_dir ../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/Clearance_Hepatocyte_AZ \
--sigma 1.0