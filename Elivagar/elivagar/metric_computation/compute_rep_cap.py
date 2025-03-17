import numpy as np
import os
import pennylane as qml
import torch
import sys
from qutip import Qobj

from elivagar.circuits.arbitrary import get_circ_params
from elivagar.circuits.create_circuit import create_gate_circ, TQCirc
from elivagar.circuits.human_design import generate_human_design_circ
from elivagar.utils.datasets import load_dataset

np.set_printoptions(threshold=sys.maxsize)
def set_tq_circ_params(circ, params_list):
    with torch.no_grad():
        for i in range(len(circ.var_gates)):
            circ.var_gates[i].params[0][0] = params_list[i]
    
    return


def calculate_class_weights(labels):
    """
    Calculate weights inversely proportional to class frequencies.
    Higher weight for minority class, lower for majority class.
    """
    unique, counts = np.unique(labels, return_counts=True)
    n_samples = len(labels)
    n_classes = len(unique)
    
    # Calculate weights: n_samples / (n_classes * class_count)
    weights = {
        label: n_samples / (n_classes * count) 
        for label, count in zip(unique, counts)
    }
    
    print(f"Class distribution: {dict(zip(unique, counts))}")
    print(f"Class weights: {weights}")
    
    return weights


def compute_reduced_similarity(circ, data, num_qubits, meas_qubits, labels=None, class_weights=None):
    """
    Compute weighted similarity between quantum states.
    Labels should be a 1D numpy array, and class_weights should be a dictionary {label: weight}
    """
    num_data = len(data)
    traces = []
    circ_dms = []
    circ_fids = np.zeros((num_data, num_data))
    
    circ(data)
    out_states = circ.device.states.detach().numpy().reshape(num_data, -1)
    
    if len(meas_qubits) < num_qubits:
        for i in range(num_data):
            density_matrix = np.matmul(np.conj(out_states[i:i + 1].T), out_states[i:i+1])
            out_qobj = Qobj(density_matrix, dims=[[2] * num_qubits] * 2)
            circ_dm = out_qobj.ptrace(meas_qubits).full()
            
            traces.append(np.trace(circ_dm))
            circ_dms.append(circ_dm.data)
        
        for s1 in range(num_data):
            for s2 in range(s1 + 1, num_data):
                trace_1 = traces[s1]
                trace_2 = traces[s2]
                fid_trace = np.trace(np.matmul(circ_dms[s1], circ_dms[s2]))
                
                curr_score = ((fid_trace) ** 2 / (trace_1 * trace_2)).real
               
                circ_fids[s1, s2] = curr_score
                circ_fids[s2, s1] = curr_score
    else:
        for s1 in range(num_data):
            for s2 in range(s1 + 1, num_data):
                curr_score = np.abs(np.power(np.dot(np.conj(out_states[s1]).T, out_states[s2]), 2))
                
                circ_fids[s1, s2] = curr_score
                circ_fids[s2, s1] = curr_score
    
    np.fill_diagonal(circ_fids, 1)
    # print(circ_fids)
    return circ_fids


def compute_rep_cap(circ_dir, num_qubits, num_meas_qubits, data, labels, ideal_matrix, 
                   num_param_samples, num_classes, save_circ_mat, class_weights=None):
    """
    Compute representational capacity with class weighting.
    """
    # Create importance matrix based on class weights
    if class_weights is not None:
        importance_matrix = np.ones_like(ideal_matrix)
        
        # Find minority class indices
        minority_label = max(class_weights, key=class_weights.get)
        print("Minority label:", minority_label)
        minority_indices = np.where(labels == minority_label)[0]
        # Scale down weights to avoid numerical instability
        weight_scale = class_weights[minority_label]
        # Scale minority class interactions by their weight
        for i in minority_indices:
            importance_matrix[i,:] *= weight_scale
            importance_matrix[:,i] *= weight_scale
            
        importance_matrix = np.multiply(importance_matrix, (1 - ideal_matrix))
        importance_matrix += ideal_matrix
    else:
        # Original balanced case
        importance_matrix = 1 - ideal_matrix
        importance_matrix /= (num_classes - 1)
        importance_matrix += ideal_matrix
    #print(importance_matrix)
    # Rest of the function remains similar...
    circ_gates, gate_params, inputs_bounds, weights_bounds = get_circ_params(circ_dir)
    meas_qubits = [i for i in range(num_meas_qubits)]
    circ = TQCirc(circ_gates, gate_params, inputs_bounds, weights_bounds, num_qubits)
    
    num_data = data.shape[0]
    params = 2 * np.pi * np.random.sample((num_param_samples, weights_bounds[-1]))
    circ_mean_thres_mat = np.zeros((num_data, num_data))
    
    rep_cap_dir = os.path.join(circ_dir, 'rep_cap')
    curr_rep_cap_dir = os.path.join(rep_cap_dir, f'{num_data}_{num_param_samples}')
        
    if not os.path.exists(curr_rep_cap_dir):
        os.makedirs(curr_rep_cap_dir)
    
    np.savetxt(os.path.join(curr_rep_cap_dir, 'params.txt'), params) 


    # Calculate similarity matrices for different parameter settings
    for i in range(num_param_samples):
        set_tq_circ_params(circ, params[i])
        curr_mat = compute_reduced_similarity(circ, data, num_qubits, meas_qubits, 
                                           labels, class_weights)
        
        # Calculate threshold
        if class_weights is not None:
            threshold = np.average(curr_mat, weights=importance_matrix, axis=None)
        else:
            threshold = (np.sum(curr_mat) - num_data) / (num_data * (num_data - 1))
            
        thres_mat = curr_mat > threshold
        circ_mean_thres_mat += thres_mat / num_param_samples
    
    # Calculate final rep cap score
    diff_thres_mean_mat = ideal_matrix - circ_mean_thres_mat
    scaled_diff_thres_mean_mat = np.multiply(diff_thres_mean_mat, importance_matrix)
    rep_cap = 1 - (np.sum(np.power(scaled_diff_thres_mean_mat, 2)) / (2 * np.sum(ideal_matrix)))
    
    print(rep_cap)
    
    np.savetxt(os.path.join(curr_rep_cap_dir, 'score.txt'), [rep_cap])
    
    if save_circ_mat:
        np.savetxt(os.path.join(curr_rep_cap_dir, 'thres_mat.txt'), circ_mean_thres_mat)
    
    return rep_cap
    

def compute_rep_cap_for_circuits(circs_dir, num_circs, circ_prefix, num_qubits, num_meas_qubits, dataset_name, num_classes,
                                 sel_samples_per_class, num_param_samples, encoding_type, 
                                 num_data_reps, save_circ_mats=False, file_type='txt', imbalance=False):
    """
    Compute representational capacity for a group of circuits in the same folder.
    Currently only handles balanced datasets - need to update to handle unbalanced datasets as well.
    """
    x_train, y_train, x_test, y_test = load_dataset(dataset_name, encoding_type, num_data_reps, file_type)
    num_samples_per_class = len(x_train) // num_classes
    num_sel_samples = num_classes * sel_samples_per_class
    ideal = np.zeros((num_sel_samples, num_sel_samples))
    
    if len(y_train.shape) == 1:
        y_train = y_train.reshape(-1, 1)
    
    unique_labels = np.unique(y_train, axis=0)
    
    print(unique_labels, y_train.shape)
    
    if imbalance:
        class_weights = calculate_class_weights(y_train)
        # print("Class weights:", class_weights)
    for i in range(num_classes):
        start_index = i * sel_samples_per_class
        end_index = (i + 1) * sel_samples_per_class
        
        ideal[start_index:end_index, start_index:end_index] = 1

    sel_inds = []
    
    for i in range(num_classes):
        sel_inds.append(np.random.choice(
            np.argwhere(np.all(y_train == unique_labels[i], axis=1)).flatten(), sel_samples_per_class, False))
        
    sel_inds = np.concatenate(sel_inds)
    sel_data = x_train[sel_inds]
    sel_labels = y_train[sel_inds]
    # print(sel_labels)
    circ_rep_caps = []
    
    for i in range(num_circs):
        curr_circ_dir = os.path.join(circs_dir, circ_prefix + f'_{i + 1}')
        circ_rep_cap = compute_rep_cap(
                        curr_circ_dir, num_qubits, num_meas_qubits, sel_data, sel_labels,
                        ideal, num_param_samples, num_classes, save_circ_mats, 
                        class_weights if imbalance else None
                    )
            
        circ_rep_caps.append(circ_rep_cap)
            
    np.savetxt(os.path.join(circs_dir, f'rep_cap_scores_{num_sel_samples}_{num_param_samples}.txt'),
               circ_rep_caps)





def create_regression_ideal_matrix(y_values, sigma=1.0):
    """
    Create ideal similarity matrix for regression based on output distances
    y_values: regression targets
    sigma: bandwidth parameter to control similarity falloff
    """
    num_samples = len(y_values)
    ideal = np.zeros((num_samples, num_samples))
    
    for i in range(num_samples):
        for j in range(num_samples):
            # Gaussian similarity based on target difference
            diff = abs(y_values[i] - y_values[j])
            ideal[i,j] = np.exp(-diff**2 / (2*sigma**2))
    
    return ideal

def compute_regression_similarity(circ, data, num_qubits, meas_qubits, y_values):
    """
    Compute similarity with continuous weighting for regression
    """
    num_data = len(data)
    traces = []
    circ_dms = []
    circ_sims = np.zeros((num_data, num_data))
    
    circ(data)
    out_states = circ.device.states.detach().numpy().reshape(num_data, -1)
    
    if len(meas_qubits) < num_qubits:
        # Similar to original but with regression-specific weighting
        for i in range(num_data):
            density_matrix = np.matmul(np.conj(out_states[i:i + 1].T), out_states[i:i+1])
            out_qobj = Qobj(density_matrix, dims=[[2] * num_qubits] * 2)
            circ_dm = out_qobj.ptrace(meas_qubits).full()
            
            traces.append(np.trace(circ_dm))
            circ_dms.append(circ_dm)
        
        for s1 in range(num_data):
            for s2 in range(s1 + 1, num_data):
                trace_1 = traces[s1]
                trace_2 = traces[s2]
                fid_trace = np.trace(np.matmul(circ_dms[s1], circ_dms[s2]))
                
                # Base similarity
                curr_score = ((fid_trace) ** 2 / (trace_1 * trace_2)).real
                
                # Weight by target similarity
                target_diff = abs(y_values[s1] - y_values[s2])
                weight = np.exp(-target_diff**2 / 2)  # Gaussian weight
                curr_score *= weight
                
                circ_sims[s1, s2] = curr_score
                circ_sims[s2, s1] = curr_score
    
    np.fill_diagonal(circ_sims, 1)
    return circ_sims

def compute_regression_rep_cap(circ_dir, num_qubits, num_meas_qubits, data, y_values, 
                             num_param_samples, sigma):
    """
    Compute representational capacity for regression
    """
    ideal_matrix = create_regression_ideal_matrix(y_values, sigma)
    
    circ_gates, gate_params, inputs_bounds, weights_bounds = get_circ_params(circ_dir)
    meas_qubits = [i for i in range(num_meas_qubits)]
    circ = TQCirc(circ_gates, gate_params, inputs_bounds, weights_bounds, num_qubits)
    
    num_data = data.shape[0]
    params = 2 * np.pi * np.random.sample((num_param_samples, weights_bounds[-1]))
    circ_mean_sim_mat = np.zeros((num_data, num_data))
    
    rep_cap_dir = os.path.join(circ_dir, 'rep_cap')
    curr_rep_cap_dir = os.path.join(rep_cap_dir, f'{num_data}_{num_param_samples}')
    if not os.path.exists(curr_rep_cap_dir):
        os.makedirs(curr_rep_cap_dir)
    
    np.savetxt(os.path.join(curr_rep_cap_dir, 'params.txt'), params) 
    
    # Calculate similarity matrices for different parameter settings
    for i in range(num_param_samples):
        set_tq_circ_params(circ, params[i])
        curr_mat = compute_regression_similarity(circ, data, num_qubits, 
                                              meas_qubits, y_values)
        circ_mean_sim_mat += curr_mat / num_param_samples
    
    # Calculate MSE between ideal and actual similarity matrices
    diff_sim_mat = ideal_matrix - circ_mean_sim_mat
    rep_cap = 1 - np.mean(diff_sim_mat**2)

    np.savetxt(os.path.join(curr_rep_cap_dir, 'score.txt'), [rep_cap])
    print('Rep Cap:', rep_cap)
    
    return rep_cap

def compute_reg_rep_cap_for_circuits(circs_dir, num_circs, circ_prefix, num_qubits, num_meas_qubits, 
                                   dataset_name, num_samples, num_param_samples, encoding_type, 
                                   num_data_reps, file_type='txt', sigma=1.0):
    """
    Compute representational capacity for a group of circuits for regression tasks.
    """
    is_regression = True
    # Load regression dataset - assuming this returns x_train with features and y_train with continuous targets
    x_train, y_train, x_test, y_test = load_dataset(dataset_name, encoding_type, num_data_reps, file_type, is_regression)
    
    # Randomly select samples if needed
    if num_samples < len(x_train):
        indices = np.random.choice(len(x_train), num_samples, replace=False)
        sel_data = x_train[indices]
        sel_targets = y_train[indices]
    else:
        sel_data = x_train
        sel_targets = y_train
    
    # Compute rep cap for each circuit
    circ_rep_caps = []
    for i in range(num_circs):
        curr_circ_dir = os.path.join(circs_dir, circ_prefix + f'_{i + 1}')
        
        # Calculate rep cap for current circuit
        circ_rep_cap = compute_regression_rep_cap(
            circ_dir=curr_circ_dir,
            num_qubits=num_qubits,
            num_meas_qubits=num_meas_qubits,
            data=sel_data,
            y_values=sel_targets,
            num_param_samples=num_param_samples,
            sigma=sigma
        )
        
        circ_rep_caps.append(circ_rep_cap)
    
    # Save results
    np.savetxt(os.path.join(circs_dir, f'reg_rep_cap_scores_{num_samples}_{num_param_samples}.txt'),
               circ_rep_caps)
    
    return circ_rep_caps