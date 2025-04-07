import os
import time
import numpy as np
import torch
from multiprocessing import Pool, cpu_count
from functools import partial
from qiskit_aer import AerSimulator
from qiskit.primitives import BackendSamplerV2
from qiskit.compiler import transpile
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats
import json
import datetime

from elivagar.circuits.arbitrary import get_circ_params
from elivagar.circuits.create_circuit import create_qiskit_circ, create_gate_circ
from elivagar.inference.inference_metrics import mse_batch_loss, mse_vec_batch_loss, batch_acc, vec_batch_acc, calculate_extended_metrics, plot_quantum_confusion_matrix, plot_quantum_pr_curve
from elivagar.inference.quantumnat import quantize_and_normalize
from elivagar.utils.datasets import load_dataset


def get_params_from_tq_model(model_dir, num_params):
    """
    Get the parameters stored in a torch quantum model.
    """
    model_data = torch.load(os.path.join(model_dir, 'model.pt'))
    model_params = np.zeros(num_params)
    
    for i in range(num_params):
        model_params[i] = model_data[f'var_gates.{i}.params'].numpy().item()
    
    return model_params


def run_qiskit_circ_batch(circuits, dev, num_meas_qubits, num_shots=1024, 
                          transpile_circ=False, basis_gates=None,
                          coupling_map=None, mode='exp', opt_level=0, 
                          qubit_mapping=None):
    """
    Run a batch of Qiskit circuits and process their results together.
    
    Args:
        circuits (list): A list of Qiskit QuantumCircuit objects to run
        dev: The Qiskit backend to run the circuits on
        num_meas_qubits (int): Number of qubits to measure
        num_shots (int): Number of shots to run each circuit
        transpile_circ (bool): Whether to transpile the circuits
        basis_gates (list): Basis gates for transpilation
        coupling_map: Coupling map for transpilation
        mode (str): Output mode ('exp' for expectation values or 'probs' for probabilities)
        opt_level (int): Optimization level for transpilation
        qubit_mapping (list): Mapping of logical to physical qubits
        
    Returns:
        list: A list of output values for each circuit
    """
    if qubit_mapping is None:
        qubit_mapping = [i for i in range(circuits[0].num_qubits)]
    
    # Transpile all circuits in batch if needed
    if transpile_circ:
        circuits = [
            transpile(circ, basis_gates=basis_gates, coupling_map=coupling_map,
                     initial_layout=list(qubit_mapping), optimization_level=opt_level)
            for circ in circuits
        ]
    
    # Run all circuits in a single batch
    sampler = BackendSamplerV2(backend=dev)
    results = sampler.run(circuits, shots=num_shots).result()
    
    outputs = []
    
    # Process each result
    for result in results:
        # Get counts from the BitArray data
        counts = result.data.c.get_counts()
        
        if mode == 'exp':
            qubit_probs = np.zeros((num_meas_qubits, 2))

            for key in counts.keys():
                for q in range(num_meas_qubits):
                    qubit_probs[q, int(key[q])] += counts[key]

            qubit_probs = qubit_probs[::-1, :] / num_shots
            exp_val = qubit_probs[:, 0] - qubit_probs[:, 1]
            outputs.append(exp_val)
        elif mode == 'probs':
            probs = np.zeros(2 ** num_meas_qubits)
            
            for key in counts.keys():
                key_bin = int(key[::-1], 2)
                probs[key_bin] = counts[key]
                
            probs /= num_shots
            outputs.append(probs)
    
    return outputs


def process_circuit_batch(batch_indices, circ_creator, x_test, curr_params, noisy_dev, 
                        num_meas_qubits, num_shots, basis_gates, coupling_map, 
                        transpile_opt_level, qubit_mapping):
    """
    Process a batch of circuits for the given indices.
    """
    # Create circuits for this batch
    batch_circuits = [circ_creator(x_test[i], curr_params) for i in batch_indices]
    
    # Run batch of circuits
    batch_results = run_qiskit_circ_batch(
        batch_circuits, noisy_dev, num_meas_qubits, num_shots,
        True, basis_gates, coupling_map, 'exp', transpile_opt_level,
        qubit_mapping
    )
    
    # Return results with indices to preserve order
    return list(zip(batch_indices, batch_results))


def batched_inference(circ_dir, device_name, num_runs, num_qubits, meas_qubits, noisy_dev, 
                      basis_gates, coupling_map, qubit_mapping, x_test, y_test, 
                      num_shots=1024, transpile_opt_level=0, batch_size=10, 
                      num_processes=None, pick_best=False, use_quantumnat=False, 
                      quantumnat_trained_dir=None, results_save_dir=None, 
                      file_suffix='', compute_noiseless=False, is_regression=False):
    """
    Perform batched and parallelized inference on test data.
    
    Args:
        circ_dir (str): Directory containing trained circuits
        device_name (str): Name of the quantum device to simulate
        num_runs (int): Number of training runs to evaluate
        num_qubits (int): Number of qubits in the circuit
        meas_qubits (list): List of qubits to measure
        noisy_dev: Noisy simulator device
        basis_gates (list): Basis gates for the device
        coupling_map: Coupling map for the device
        qubit_mapping (list): Mapping of logical to physical qubits
        x_test (np.ndarray): Test input data
        y_test (np.ndarray): Test output data
        num_shots (int): Number of shots for simulation
        transpile_opt_level (int): Optimization level for transpiler
        batch_size (int): Number of circuits to run in a batch
        num_processes (int): Number of parallel processes to use (None for auto)
        pick_best (bool): Whether to pick the best training runs
        use_quantumnat (bool): Whether to use quantumnat
        quantumnat_trained_dir (str): Directory for quantumnat models
        results_save_dir (str): Directory to save results
        file_suffix (str): Suffix for result files
        compute_noiseless (bool): Whether to compute noiseless outputs
        is_regression (bool): Whether the task is regression or classification
        
    Returns:
        tuple: Lists of losses and accuracies
    """
    # Set up directories
    if not os.path.exists(results_save_dir):
        os.makedirs(results_save_dir)
    
    device_results_save_dir = os.path.join(results_save_dir, device_name)
    if not os.path.exists(device_results_save_dir):
        os.makedirs(device_results_save_dir)
    
    # Prepare circuit
    num_meas_qubits = len(meas_qubits)
    circ_gates, gate_params, inputs_bounds, weights_bounds = get_circ_params(circ_dir)
    circ_creator = create_qiskit_circ(circ_gates, gate_params, inputs_bounds,
                                     weights_bounds, meas_qubits, num_qubits)
    
    # Set up metrics
    losses_list = []
    accs_list = []
    all_metrics = []
    all_predictions = []
    
    # Set up CPU processes
    if num_processes is None:
        num_processes = min(cpu_count(), 4)  # Limit to prevent excessive resources
    
    # Load best runs
    if use_quantumnat:
        noiseless_accs = np.genfromtxt(os.path.join(circ_dir, quantumnat_trained_dir, 'accs.txt'))
    else:
        noiseless_accs = np.genfromtxt(os.path.join(circ_dir, 'accs.txt'))
        
    if len(noiseless_accs.shape) == 0:
        noiseless_accs = np.array([noiseless_accs])
    
    # Select runs to evaluate
    if pick_best:
        ordering = np.argsort(-1 * noiseless_accs)
        chosen_run_indices = [(ordering[i], noiseless_accs[ordering[i]]) for i in range(num_runs)]
    else:
        chosen_run_indices = [(i, noiseless_accs[i]) for i in range(num_runs)]
    
    # Compute noiseless results if requested
    if compute_noiseless:
        import pennylane as qml
        pennylane_dev = qml.device('lightning.qubit', wires=num_qubits)
        curr_pennylane_circ = create_gate_circ(pennylane_dev, circ_gates, gate_params, inputs_bounds,
                                              weights_bounds, meas_qubits)
    
    # Process each run
    start_time = time.time()
    for run_index, run_noiseless_acc in chosen_run_indices:
        run_start_time = time.time()
        if use_quantumnat:
            curr_run_dir = os.path.join(circ_dir, quantumnat_trained_dir, f'run_{run_index + 1}')
        else:
            curr_run_dir = os.path.join(circ_dir, f'run_{run_index + 1}')
        
        print(f'Processing run {run_index + 1}, fetching params from {curr_run_dir}')
        curr_params = get_params_from_tq_model(curr_run_dir, weights_bounds[-1])
        
        # Divide test data into batches for parallel processing
        batch_results = []
        num_samples = len(x_test)
        
        # Create batches
        batches = []
        for i in range(0, num_samples, batch_size):
            batch_indices = list(range(i, min(i + batch_size, num_samples)))
            batches.append(batch_indices)
        
        # Process batches in parallel
        process_func = partial(
            process_circuit_batch,
            circ_creator=circ_creator,
            x_test=x_test,
            curr_params=curr_params,
            noisy_dev=noisy_dev,
            num_meas_qubits=num_meas_qubits,
            num_shots=num_shots,
            basis_gates=basis_gates,
            coupling_map=coupling_map,
            transpile_opt_level=transpile_opt_level,
            qubit_mapping=qubit_mapping
        )
        
        if num_processes > 1:
            with Pool(processes=num_processes) as pool:
                parallel_results = pool.map(process_func, batches)
                # Flatten results
                for batch_result in parallel_results:
                    batch_results.extend(batch_result)
        else:
            # Serial processing if parallel is disabled
            for batch in batches:
                batch_result = process_func(batch)
                batch_results.extend(batch_result)
        
        # Sort results by original indices
        batch_results.sort(key=lambda x: x[0])
        val_exps = np.array([result for _, result in batch_results])
        
        # Apply quantumnat if needed
        if use_quantumnat:
            val_exps = quantize_and_normalize(val_exps, curr_run_dir)
        
        # Calculate metrics
        if len(meas_qubits) > 1:
            val_exps = val_exps.reshape((len(x_test), len(meas_qubits)))
            acc = vec_batch_acc(val_exps, y_test)
            val_loss = mse_vec_batch_loss(val_exps, y_test)
        else:
            val_exps = val_exps.reshape(len(x_test))
            val_loss = mse_batch_loss(val_exps, y_test)
            acc = batch_acc(val_exps, y_test)
        
        losses_list.append(val_loss)
        accs_list.append(acc)
        all_predictions.append(val_exps)
        
        run_time = time.time() - run_start_time
        print(f'Run {run_index + 1} completed in {run_time:.2f}s | Loss: {val_loss:.4f} | Acc: {acc:.4f}')
        
        # Add visualization and additional metrics
        if is_regression:
            # Create DataFrame for plotting
            data = pd.DataFrame({
                'x': np.array(list(range(len(y_test.flatten()))) + list(range(len(val_exps.flatten())))),
                'y': np.concatenate([y_test.flatten(), val_exps.flatten()]),
                'label': ['y_test'] * len(y_test.flatten()) + ['val_exps'] * len(val_exps.flatten())
            })
            correlation, pvalue = stats.spearmanr(val_exps, y_test)
            print(f'Spearman correlation: {correlation:.4f} | p-value: {pvalue:.4f}')
            # Plot using seaborn's lmplot
            sns.lmplot(x='x', y='y', hue='label', data=data)
            plt.title('X_test vs y_test and val_exps')
            plt.xlabel('X_test')
            plt.ylabel('y')
            plt.savefig(os.path.join(device_results_save_dir, f'lmplot_{run_index+1}.png'))
            plt.close()
            
            # Save regression metrics
            np.savetxt(os.path.join(device_results_save_dir, f'reg_val_losses_inference_only{file_suffix}.txt'), losses_list)
            np.savetxt(os.path.join(device_results_save_dir, f'reg_val_spearmanr{file_suffix}.txt'), np.array([correlation]))
        else:
            # Calculate extended metrics for classification
            metrics = calculate_extended_metrics(val_exps, y_test, True, os.path.join(device_results_save_dir, f'pr_curve_{run_index+1}.png'))
            all_metrics.append(metrics)
            
            print(f'Run {run_index + 1} Metrics:')
            for metric_name, value in metrics.items():
                print(f'{metric_name}: {value:.4f}')
            
            # Save metrics and visualizations
            np.savetxt(os.path.join(device_results_save_dir, f'val_losses_inference_only{file_suffix}.txt'), losses_list)
            np.savetxt(os.path.join(device_results_save_dir, f'accs_inference_only{file_suffix}.txt'), accs_list)
            
            # Plot and save visualizations for best run
            if len(all_metrics) > 0:
                best_run_idx = np.argmax([m['accuracy'] for m in all_metrics])
                plot_quantum_confusion_matrix(
                    all_predictions[best_run_idx],
                    y_test,
                    os.path.join(device_results_save_dir, f'confusion_matrix{file_suffix}.png')
                )
                plot_quantum_pr_curve(
                    all_predictions[best_run_idx],
                    y_test,
                    os.path.join(device_results_save_dir, f'pr_curve{file_suffix}.png')
                )
            
                # Save detailed metrics to file
                with open(os.path.join(device_results_save_dir, f'detailed_metrics{file_suffix}.txt'), 'w') as f:
                    for i, metrics in enumerate(all_metrics):
                        f.write(f'Run {i+1}:\n')
                        for metric_name, value in metrics.items():
                            f.write(f'{metric_name}: {value}\n')
        
    total_time = time.time() - start_time
    print(f'Completed all runs in {total_time:.2f}s')
    
    return losses_list, accs_list


def run_batched_parallel_inference(circ_dir, circ_prefix, num_circs, num_runs, num_qubits, 
                                  meas_qubits, device_name, noise_model, basis_gates,
                                  coupling_map, dataset, embed_type, num_data_reps,
                                  num_test_samples=None, human_design=False, compute_noiseless=False,
                                  use_qubit_mapping=False, num_shots=1024, qubit_mapping_filename=None,
                                  transpile_opt_level=0, file_suffix='', file_type='npy', index_map=None, 
                                  results_save_dir='', pick_best=False, use_quantumnat=False, 
                                  quantumnat_trained_dir=None, is_regression=False,
                                  batch_size=10, num_processes=None):
    """
    Run batched and parallelized inference for TQ circuits.
    
    Args:
        circ_dir (str): Directory containing circuit folders
        circ_prefix (str): Prefix for circuit folder names
        num_circs (int): Number of circuits to evaluate
        num_runs (int): Number of training runs per circuit
        num_qubits (int): Number of qubits in the circuit
        meas_qubits (list): List of qubits to measure
        device_name (str): Name of the quantum device to simulate
        noise_model: Noise model for the device
        basis_gates (list): Basis gates for the device
        coupling_map: Coupling map for the device
        dataset (str): Dataset name
        embed_type (str): Data embedding type
        num_data_reps (int): Number of data repetitions
        num_test_samples (int): Number of test samples to use
        human_design (bool): Whether circuit is human designed
        compute_noiseless (bool): Whether to compute noiseless outputs
        use_qubit_mapping (bool): Whether to use qubit mapping
        num_shots (int): Number of shots for simulation
        qubit_mapping_filename (str): Filename for qubit mapping
        transpile_opt_level (int): Optimization level for transpiler
        file_suffix (str): Suffix for result files
        file_type (str): File type for dataset
        index_map: Map of indices for device
        results_save_dir (str): Directory to save results
        pick_best (bool): Whether to pick the best training runs
        use_quantumnat (bool): Whether to use quantumnat
        quantumnat_trained_dir (str): Directory for quantumnat models
        is_regression (bool): Whether the task is regression
        batch_size (int): Number of circuits to run in a batch
        num_processes (int): Number of parallel processes to use
    """
    print(f'dataset: {dataset} | is_regression: {is_regression}')
    # Load dataset
    x_train, y_train, x_test, y_test = load_dataset(dataset, embed_type, num_data_reps, file_type, is_regression)
    
    # Set up simulator
    noisy_dev = AerSimulator(noise_model=noise_model)
    
    # Process each circuit
    all_accs = []
    start_time = time.time()
    
    for i in range(num_circs):
        circ_start_time = time.time()
        print(f"\nProcessing circuit {i+1}/{num_circs}")
        
        # Sample test data if needed
        if num_test_samples:
            sel_inds = np.random.choice(len(x_test), num_test_samples, False)
            curr_x_test = x_test[sel_inds]
            curr_y_test = y_test[sel_inds]
        else:
            curr_x_test = x_test
            curr_y_test = y_test
        
        # Get circuit directory
        if human_design:
            curr_circ_dir = circ_dir
        else:
            curr_circ_dir = os.path.join(circ_dir, f'{circ_prefix}_{i + 1}')

        # Print the selected circuit index from sel_circuit_ind.txt
        try:
            sel_circuit_ind_path = os.path.join(curr_circ_dir, 'sel_circuit_ind.txt')
            if os.path.exists(sel_circuit_ind_path):
                sel_circuit_ind = np.genfromtxt(sel_circuit_ind_path)
                print(f"Selected circuit index for trial_{i+1}: {int(sel_circuit_ind)}")
        except Exception as e:
            print(f"Could not read selected circuit index: {e}")



        
        # Store original circuit directory
        original_circ_dir = curr_circ_dir
        curr_results_save_dir = os.path.join(curr_circ_dir, results_save_dir)
        
        # Get qubit mapping if needed
        if use_qubit_mapping:
            circ_dir_base = os.path.dirname(os.path.dirname(curr_circ_dir))
            mapping_circ_dir = os.path.join(circ_dir_base, f'circ_{i+1}')
            qubit_mapping = np.genfromtxt(os.path.join(mapping_circ_dir, qubit_mapping_filename))
        else:
            qubit_mapping = None
        
        # Run batched inference
        losses_list, accs_list = batched_inference(
            original_circ_dir, device_name, num_runs, num_qubits, meas_qubits,
            noisy_dev, basis_gates, coupling_map, qubit_mapping,
            curr_x_test, curr_y_test, num_shots, transpile_opt_level,
            batch_size, num_processes, pick_best, use_quantumnat,
            quantumnat_trained_dir, curr_results_save_dir, file_suffix,
            compute_noiseless, is_regression
        )
        
        all_accs.append(accs_list[0])
        
        circ_time = time.time() - circ_start_time
        print(f"Circuit {i+1} completed in {circ_time:.2f}s")
    
    total_time = time.time() - start_time
    top_accs = np.sort(all_accs)[max(0, len(all_accs)-5):]
    print(f"Completed all circuits in {total_time:.2f}s")
    print(f"Mean of top accuracies: {np.mean(top_accs):.4f}")
    
    return all_accs 


def run_batched_parallel_inference_with_progress(circ_dir, circ_prefix, num_circs, num_runs, num_qubits, 
                                  meas_qubits, device_name, noise_model, basis_gates,
                                  coupling_map, dataset, embed_type, num_data_reps,
                                  num_test_samples=None, human_design=False, compute_noiseless=False,
                                  use_qubit_mapping=False, num_shots=1024, qubit_mapping_filename=None,
                                  transpile_opt_level=0, file_suffix='', file_type='npy', index_map=None, 
                                  results_save_dir='', pick_best=False, use_quantumnat=False, 
                                  quantumnat_trained_dir=None, is_regression=False,
                                  batch_size=10, num_processes=None, progress_file=None):
    """
    Run batched parallel inference with progress tracking.
    Wraps run_batched_parallel_inference and adds progress tracking functionality.
    
    Additional Args:
        progress_file (str): Path to JSON file tracking processing progress
    """
    # Initialize or read progress file
    if progress_file and os.path.exists(progress_file):
        try:
            with open(progress_file, 'r') as f:
                progress = json.load(f)
            completed_trials = progress.get('completed_trials', [])
            print(f"Found progress file with {len(completed_trials)} completed trials")
        except Exception as e:
            print(f"Error reading progress file: {e}")
            completed_trials = []
    else:
        if progress_file:
            # Initialize new progress file
            progress = {
                "total_trials": num_circs,
                "completed_trials": [],
                "last_updated": datetime.datetime.now().isoformat()
            }
            with open(progress_file, 'w') as f:
                json.dump(progress, f, indent=2)
        completed_trials = []
    
    # Determine remaining trials to process
    remaining_trials = [i for i in range(num_circs) if i not in completed_trials]
    print(f"Remaining trials to process: {len(remaining_trials)}/{num_circs}")
    
    if not remaining_trials:
        print("All trials have been processed already!")
        return []
    
    # Load dataset
    x_train, y_train, x_test, y_test = load_dataset(dataset, embed_type, num_data_reps, file_type, is_regression)
    
    # Set up simulator
    noisy_dev = AerSimulator(noise_model=noise_model)
    
    # Process each remaining circuit
    all_accs = []
    start_time = time.time()
    
    for trial_idx in remaining_trials:
        circ_start_time = time.time()
        print(f"\nProcessing circuit {trial_idx+1}/{num_circs}")
        
        # Sample test data if needed
        if num_test_samples:
            sel_inds = np.random.choice(len(x_test), num_test_samples, False)
            curr_x_test = x_test[sel_inds]
            curr_y_test = y_test[sel_inds]
        else:
            curr_x_test = x_test
            curr_y_test = y_test
        
        # Get circuit directory
        if human_design:
            curr_circ_dir = circ_dir
        else:
            curr_circ_dir = os.path.join(circ_dir, f'{circ_prefix}_{trial_idx + 1}')

        # Print selected circuit index
        try:
            sel_circuit_ind_path = os.path.join(curr_circ_dir, 'sel_circuit_ind.txt')
            if os.path.exists(sel_circuit_ind_path):
                sel_circuit_ind = np.genfromtxt(sel_circuit_ind_path)
                print(f"Selected circuit index for trial_{trial_idx+1}: {int(sel_circuit_ind)}")
        except Exception as e:
            print(f"Could not read selected circuit index: {e}")
        
        # Store original circuit directory
        original_circ_dir = curr_circ_dir
        curr_results_save_dir = os.path.join(curr_circ_dir, results_save_dir)
        
        # Get qubit mapping if needed
        if use_qubit_mapping:
            circ_dir_base = os.path.dirname(os.path.dirname(curr_circ_dir))
            mapping_circ_dir = os.path.join(circ_dir_base, f'circ_{trial_idx+1}')
            qubit_mapping = np.genfromtxt(os.path.join(mapping_circ_dir, qubit_mapping_filename))
        else:
            qubit_mapping = None
        
        try:
            # Run batched inference
            losses_list, accs_list = batched_inference(
                original_circ_dir, device_name, num_runs, num_qubits, meas_qubits,
                noisy_dev, basis_gates, coupling_map, qubit_mapping,
                curr_x_test, curr_y_test, num_shots, transpile_opt_level,
                batch_size, num_processes, pick_best, use_quantumnat,
                quantumnat_trained_dir, curr_results_save_dir, file_suffix,
                compute_noiseless, is_regression
            )
            
            if accs_list:
                all_accs.append(accs_list[0])
            
            # Update progress file
            if progress_file:
                try:
                    with open(progress_file, 'r') as f:
                        progress = json.load(f)
                    
                    if trial_idx not in progress['completed_trials']:
                        progress['completed_trials'].append(trial_idx)
                        progress['last_updated'] = datetime.datetime.now().isoformat()
                        
                        with open(progress_file, 'w') as f:
                            json.dump(progress, f, indent=2)
                            
                    print(f"Updated progress: {len(progress['completed_trials'])}/{num_circs} trials completed")
                except Exception as e:
                    print(f"Warning: Could not update progress file: {e}")
            
        except Exception as e:
            print(f"Error processing circuit {trial_idx+1}: {e}")
        
        circ_time = time.time() - circ_start_time
        print(f"Circuit {trial_idx+1} completed in {circ_time:.2f}s")
        
        # Check remaining time with a 5-minute buffer
        elapsed_time = time.time() - start_time
        if elapsed_time > 5 * 3600 + 55 * 60:  # 5 hours and 55 minutes (5-minute buffer)
            print("Approaching time limit, saving progress and exiting")
            break
    
    total_time = time.time() - start_time
    if all_accs:
        top_accs = np.sort(all_accs)[max(0, len(all_accs)-5):]
        print(f"Completed {len(all_accs)} circuits in {total_time:.2f}s")
        print(f"Mean of top accuracies: {np.mean(top_accs):.4f}")
    else:
        print(f"Completed processing in {total_time:.2f}s but no accuracy metrics were collected")
    
    return all_accs 