import os
import numpy as np


from elivagar.circuits.device_aware import (
    generate_device_aware_gate_circ
)

from elivagar.metric_computation.compute_clifford_nr import (
    compute_clifford_nr_for_circuits
)

from elivagar.metric_computation.compute_rep_cap import (
    compute_rep_cap_for_circuits
)

from elivagar.training.train_circuits_from_predictors import (
    train_elivagar_circuits
)

from importlib import reload

import elivagar.circuits.create_circuit
import elivagar.metric_computation.compute_clifford_nr
import elivagar.metric_computation.compute_rep_cap
import elivagar.circuits.device_aware

reload(elivagar.circuits.create_circuit)
reload(elivagar.metric_computation.compute_clifford_nr)
reload(elivagar.metric_computation.compute_rep_cap)
reload(elivagar.circuits.device_aware)

num_qubits = 7
num_meas_qubits = 1
num_params = 32
num_embeds = 128

num_circs = 250
add_rotations = True
param_focus = 2.0
num_trial_mappings = 200
temp = 0.25

from qiskit_ibm_runtime import QiskitRuntimeService
 
service = QiskitRuntimeService(channel="ibm_quantum", instance="rpi-rensselaer/general/general", token="56c59028c454571ffabe46350270b3c21aab39072ea933dddc8836de91d0d15b00b20c7082b86fd3dd0f210ead79d6341d16807493b6cd19a209f3f19b66b64b")
 
backend = service.backends()[0]
print(backend)

circuits_save_folder = './candidate_circuits_pampa_7_32_128'
device_name = 'ibm_rensselaer'
num_clifford_replicas = 32
num_shots = 2048
compute_actual_fidelity = False
num_trial_parameters = 128
dataset = 'pampa'
encoding_type = 'angle'
num_data_reps = 1
use_qubit_mapping = True
save_cnr_scores = True
circ_index_offset = 0
dataset_file_extension = 'npy'
use_real_backend = True
use_qiskit = True
circ_prefix = 'circ'
num_classes = 2
num_samples_per_class = 16
num_param_samples = 32
save_matrices = True


compute_clifford_nr_for_circuits(
    circuits_save_folder, num_circs, device_name, num_qubits,
    num_clifford_replicas, num_shots, compute_actual_fidelity, num_trial_parameters,
    dataset, encoding_type, num_data_reps,
    None, use_qiskit, None, None, use_qubit_mapping, save_cnr_scores,  
    None, circ_index_offset, dataset_file_extension,
    use_real_backend
)



compute_rep_cap_for_circuits(
    circuits_save_folder, num_circs, circ_prefix, num_qubits, 
    num_meas_qubits, dataset, num_classes,
    num_samples_per_class,
    num_param_samples, encoding_type, 
    num_data_reps, save_matrices,
    dataset_file_extension
)


num_epochs = 200
batch_size = 256
num_data_for_rep_cap = 32
num_params_for_rep_cap = 32
num_cdcs = 32
num_candidates_per_circ = 250
num_runs_per_circ = 5
noise_importance = 0.25
save_dir = './trained_circuit_pampa_7_32_128'
learning_rate = 0.01

train_elivagar_circuits(
    circuits_save_folder, dataset, encoding_type, 
    num_data_reps, device_name, num_epochs, batch_size,
    num_qubits, num_meas_qubits,
    num_data_for_rep_cap, num_params_for_rep_cap,
    num_cdcs, num_candidates_per_circ,
    num_circs, num_runs_per_circ, noise_importance,
    save_dir, learning_rate, dataset_file_extension
)
