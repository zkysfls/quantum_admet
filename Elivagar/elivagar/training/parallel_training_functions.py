import multiprocessing as mp
import os
import numpy as np
import torch
from functools import partial
from elivagar.circuits.arbitrary import get_circ_params
from elivagar.training.train_tq_circ_and_save import train_tq_circ_and_save_results
from elivagar.training.train_circ_np import TQMseLoss
from elivagar.utils.datasets import TorchDataset
from elivagar.metric_computation.compute_composite_scores import compute_composite_scores_for_circs

def train_circuit_task(args):
    """Individual circuit training task for multiprocessing"""
    # Unpack arguments
    trial_idx, results_dir, best_circuit_idx, base_circ_dir, train_data_loader, test_data_loader, \
    num_runs, num_epochs, num_qubits, num_meas_qubits, loss_fn, learning_rate = args

    
    # Create circuit directory
    curr_circ_dir = os.path.join(results_dir, f'trial_{trial_idx + 1}')
    if not os.path.exists(curr_circ_dir):
        os.mkdir(curr_circ_dir)
    
    # Get circuit parameters
    circ_gates, gate_params, inputs_bounds, weights_bounds = get_circ_params(
        os.path.join(base_circ_dir, f'circ_{best_circuit_idx + 1}'))
    
    # Save circuit parameters
    np.savetxt(curr_circ_dir + '/gates.txt', circ_gates, fmt="%s")
    with open(os.path.join(curr_circ_dir, 'gate_params.txt'), 'w') as f:
        for params in gate_params:
            line = str(params)
            f.write(line + '\n')
    np.savetxt(curr_circ_dir + '/inputs_bounds.txt', inputs_bounds)
    np.savetxt(curr_circ_dir + '/weights_bounds.txt', weights_bounds)
    
    # Save selection information
    np.savetxt(curr_circ_dir + '/sel_circuit_ind.txt', [best_circuit_idx])
    
    # Train the circuit
    circ_losses, circ_accs = train_tq_circ_and_save_results(
        curr_circ_dir, train_data_loader, test_data_loader, num_runs, 
        num_epochs, num_qubits, num_meas_qubits, loss_fn, learning_rate=learning_rate)
    
    return trial_idx, circ_losses, circ_accs

def parallel_train_elivagar_circuits(circ_dir, dataset, embed_type, num_data_reps, 
                                   device_name, num_epochs, batch_size, num_qubits, 
                                   num_meas_qubits, num_data_for_rep_cap, 
                                   num_params_for_rep_cap, num_cdcs, 
                                   num_candidates_per_circuit=100, num_circuits=2500, 
                                   num_runs=5, noise_importance=0.5, results_dir=None, 
                                   learning_rate=0.01, file_type='txt', 
                                   is_regression=False, num_workers=None):
    """
    Parallel version of train_elivagar_circuits that trains multiple circuits simultaneously.
    """
    
    # Set number of workers
    if num_workers is None:
        num_workers = min(mp.cpu_count(), 4)
    
    # Initialize loss function
    loss = TQMseLoss(num_meas_qubits, num_qubits)
    
    # Create datasets
    train_data = TorchDataset(dataset, embed_type, num_data_reps, 
                            reshape_labels=True, file_type=file_type, 
                            is_regression=is_regression)
    test_data = TorchDataset(dataset, embed_type, num_data_reps, False, 
                           reshape_labels=True, file_type=file_type, 
                           is_regression=is_regression)
    
    # Create data loaders
    train_data_loader = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, 
        sampler=torch.utils.data.RandomSampler(train_data))
    test_data_loader = torch.utils.data.DataLoader(
        test_data, batch_size=batch_size, 
        sampler=torch.utils.data.SequentialSampler(test_data))
    
    # Compute composite scores
    print(f"Computing composite scores for {num_circuits} circuits...")
    composite_scores, rep_cap_scores, cnr_scores = compute_composite_scores_for_circs(
        circ_dir, num_circuits, device_name, num_data_for_rep_cap, 
        num_params_for_rep_cap, num_cdcs, noise_importance)
    
    # Select circuits to train
    ordering = np.random.permutation(num_circuits)
    num_trained_circuits = num_circuits // num_candidates_per_circuit
    
    # Create results directory
    if results_dir is None:
        if device_name is not None:
            results_dir = os.path.join(circ_dir, f'search_{num_candidates_per_circuit}_{device_name}')
        else:
            results_dir = os.path.join(circ_dir, f'search_{num_candidates_per_circuit}')
    
    if not os.path.exists(results_dir):
        os.mkdir(results_dir)
    
    # Find best circuits
    training_args = []
    for i in range(num_trained_circuits):
        curr_candidate_inds = ordering[num_candidates_per_circuit*i:(i+1)*num_candidates_per_circuit]
        curr_candidate_scores = composite_scores[curr_candidate_inds]
        curr_best_circuit_ind = curr_candidate_inds[np.argmax(curr_candidate_scores)]
        
        # Save candidate info in results directory
        curr_trial_dir = os.path.join(results_dir, f'trial_{i + 1}')
        if not os.path.exists(curr_trial_dir):
            os.mkdir(curr_trial_dir)
            
        np.savetxt(curr_trial_dir + '/searched_circuit_inds.txt', curr_candidate_inds)
        np.savetxt(curr_trial_dir + '/searched_circuit_scores.txt', curr_candidate_scores)
        np.savetxt(curr_trial_dir + '/sel_circuit_score.txt', [np.max(curr_candidate_scores)])
        
        # Prepare arguments for parallel training
        training_args.append((
            i, results_dir, curr_best_circuit_ind, circ_dir, 
            train_data_loader, test_data_loader, num_runs, num_epochs, 
            num_qubits, num_meas_qubits, loss, learning_rate
        ))
    
    # Execute training in parallel
    print(f"Starting parallel training with {num_workers} workers...")
    results = []
    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(train_circuit_task, training_args)
    
    # Process results
    results.sort(key=lambda x: x[0])  # Sort by trial_idx
    trial_losses = [r[1] for r in results]
    trial_accs = [r[2] for r in results]
    
    mean_loss = np.mean(trial_losses)
    mean_acc = np.mean(trial_accs)
    
    print(f"Completed parallel training with mean loss: {mean_loss}, mean accuracy: {mean_acc}")
    return mean_loss, mean_acc