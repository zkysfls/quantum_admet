#!/bin/bash

python3 circuit_inference.py \
--dataset ames \
--num_circs 2500 \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 5 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--circs_dir /home/zhengk5/experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/AMES/search_10_ibm_rensselaer \
--results_save_dir noise_sim \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial \
--use_qubit_mapping \
--qubit_mapping_filename qubit_mapping.txt \
--is_regression False



python3 circuit_inference.py \
--dataset pgp_broccatelli \
--num_circs 25 \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 5 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--circs_dir ./experiments/pgp_broccatelli \
--results_save_dir noise_sim \
--file_type 'npy'






python3 circuit_inference.py \
--dataset bbb_martins \
--num_circs 250 \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 5 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--circs_dir /home/zhengk5/new_qcs/bbb_martins/search_1_ibm_rensselaer \
--results_save_dir noise_sim_real_qc \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial \
--use_qubit_mapping \
--qubit_mapping_filename qubit_mapping.txt \
--is_regression False \
--use_real_backend \
--ibm_token 'ANONYMOUS_IBM_TOKEN' \
--ibm_instance 'ANONYMOUS_IBM_INSTANCE'




python3 circuit_inference.py \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 1 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--results_save_dir noise_sim_top_trials \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial  \
--is_regression \
--ibm_token 'ANONYMOUS_IBM_TOKEN' \
--ibm_instance 'ANONYMOUS_IBM_INSTANCE' \
--dataset clearance_hepatocyte_az \
--circs_dir /home/zhengk5/new_qcs/clearance_hepatocyte_az/search_1_ibm_rensselaer \
--use_real_backend \
--trial_ids 7 50 37 59 196 29 90 215 194 9 96 99 48 68 228 222 236 42 136 177 209 201 219 23 91


python3 circuit_inference.py \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 1 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--results_save_dir noise_sim_top_trials \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial  \
--is_regression \
--ibm_token 'ANONYMOUS_IBM_TOKEN' \
--ibm_instance 'ANONYMOUS_IBM_INSTANCE' \
--dataset clearance_microsome_az \
--circs_dir /home/zhengk5/new_qcs/clearance_microsome_az/search_1_ibm_rensselaer \
--use_real_backend \
--trial_ids 31 157 121 76 72 88 59 129 238 56 44 174 41 36 160 244 118 37 231 213 51 218 96 10 20



python3 circuit_inference.py \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 1 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--results_save_dir noise_sim_top_trials \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial  \
--ibm_token 'ANONYMOUS_IBM_TOKEN' \
--ibm_instance 'ANONYMOUS_IBM_INSTANCE' \
--dataset bioavailability_ma \
--circs_dir /home/zhengk5/new_qcs/bioavailability_ma/search_1_ibm_rensselaer \
--use_real_backend \
--trial_ids 238 190 18 139 114 113 226 55 207 52 111 223 112 165 32 247 135 92 101 206 24 61 53 243 28




python3 circuit_inference.py \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 1 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--results_save_dir noise_sim_top_trials \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial  \
--use_qubit_mapping \
--ibm_token 'ANONYMOUS_IBM_TOKEN' \
--ibm_instance 'ANONYMOUS_IBM_INSTANCE' \
--dataset cyp2c9_substrate_carbonmangels \
--circs_dir /home/zhengk5/new_qcs/cyp2c9_substrate_carbonmangels/search_1_ibm_rensselaer \
--use_real_backend \
--trial_ids 32 7 55 26 248 152 163 84 78 249 235 160 232 151 194 230 114 17 53 145 126 28 5 42 97








python3 circuit_inference.py \
--num_qubits 7 \
--num_data_reps 1 \
--num_meas_qubits 1 \
--num_runs_per_circ 1 \
--encoding_type angle \
--device_name ibm_rensselaer \
--num_shots 2048 \
--pick_best \
--results_save_dir noise_sim_top_trials \
--transpiler_opt_level 1 \
--file_type 'npy' \
--circ_prefix trial  \
--use_qubit_mapping \
--ibm_token 'ANONYMOUS_IBM_TOKEN' \
--ibm_instance 'ANONYMOUS_IBM_INSTANCE' \
--dataset cyp2d6_substrate_carbonmangels \
--circs_dir /home/zhengk5/new_qcs/cyp2d6_substrate_carbonmangels/search_1_ibm_rensselaer \
--use_real_backend \
--trial_ids 89 202 157 131 6


