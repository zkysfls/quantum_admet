import torch
import numpy as np
import os
import time

from elivagar.circuits.arbitrary import get_circ_params
from elivagar.training.train_circ_np import TQMseLoss
from elivagar.utils.datasets import TorchDataset
from elivagar.training.train_tq_circ_and_save import train_tq_circ_and_save_results
from elivagar.metric_computation.compute_composite_scores import compute_composite_scores_for_circs

def train_elivagar_circuits(circ_dir, dataset, embed_type, num_data_reps, device_name, num_epochs, batch_size, num_qubits, num_meas_qubits,
                            num_data_for_rep_cap, num_params_for_rep_cap, num_cdcs, num_candidates_per_circuit=100,
                            num_circuits=2500, num_runs=5, noise_importance=0.5, results_dir=None, learning_rate=0.01, 
                            file_type='txt', is_regression=False, checkpoint_freq=1, resume=False, time_limit=None):
    """
    Compute the composite scores for all the circuits in a directory and train the top-ranked circuits.
    
    Args:
        circ_dir: Directory containing circuits
        dataset: Dataset name
        embed_type: Embedding type
        num_data_reps: Number of data repetitions
        device_name: Device name
        num_epochs: Number of epochs
        batch_size: Batch size
        num_qubits: Number of qubits
        num_meas_qubits: Number of measurement qubits
        num_data_for_rep_cap: Number of data for representation capacity
        num_params_for_rep_cap: Number of parameters for representation capacity
        num_cdcs: Number of CDCs
        num_candidates_per_circuit: Number of candidates per circuit
        num_circuits: Total number of circuits
        num_runs: Number of runs per circuit
        noise_importance: Noise importance
        results_dir: Results directory
        learning_rate: Learning rate
        file_type: File type
        is_regression: Whether the problem is regression
        checkpoint_freq: Frequency of checkpointing (in number of circuits)
        resume: Whether to resume from a checkpoint
        time_limit: Time limit in seconds (None means no limit)
    """
    loss = TQMseLoss(num_meas_qubits, num_qubits)

    train_data = TorchDataset(dataset, embed_type, num_data_reps, reshape_labels=True, file_type=file_type, is_regression=is_regression)
    test_data = TorchDataset(dataset, embed_type, num_data_reps, False, reshape_labels=True, file_type=file_type, is_regression=is_regression)
    print(len(train_data), len(test_data))
    train_data_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, sampler=torch.utils.data.RandomSampler(train_data))
    test_data_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, sampler=torch.utils.data.SequentialSampler(test_data))
    print(len(train_data_loader), len(test_data_loader))
    
    if results_dir is None:
        if device_name is not None:
            results_dir = os.path.join(circ_dir, f'search_{num_candidates_per_circuit}_{device_name}')
        else:
            results_dir = os.path.join(circ_dir, f'search_{num_candidates_per_circuit}')
    
    if not os.path.exists(results_dir):
        os.mkdir(results_dir)
    
    # Checkpoint file using PyTorch format
    checkpoint_path = os.path.join(results_dir, 'elivagar_checkpoint.pt')
    
    # Initialize or load checkpoint state
    start_time = time.time()
    start_i = 0
    trial_losses = []
    trial_accs = []
    ordering = None
    composite_scores = None
    
    if resume and os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)
        start_i = checkpoint['current_trial']
        trial_losses = checkpoint['trial_losses']
        trial_accs = checkpoint['trial_accs']
        ordering = checkpoint['ordering']
        composite_scores = checkpoint['composite_scores']
        print(f"Resuming from trial {start_i} of {num_circuits // num_candidates_per_circuit}")
    
    # If not resuming or no checkpoint exists, compute scores and initialize ordering
    if composite_scores is None or ordering is None:
        composite_scores, rep_cap_scores, cnr_scores = compute_composite_scores_for_circs(circ_dir, num_circuits,
            device_name, num_data_for_rep_cap, num_params_for_rep_cap, num_cdcs, noise_importance)
        print("composite_scores", composite_scores)
        
        # Generate and save ordering
        ordering = np.random.permutation(num_circuits)
        print("ordering", ordering)
    
    num_trained_circuits = num_circuits // num_candidates_per_circuit
    print("num_trained_circuits", num_trained_circuits)
    
    # Save initial checkpoint if not resuming
    if not resume or not os.path.exists(checkpoint_path):
        torch.save({
            'current_trial': 0,
            'trial_losses': trial_losses,
            'trial_accs': trial_accs,
            'ordering': ordering,
            'composite_scores': composite_scores,
            'total_trials': num_trained_circuits
        }, checkpoint_path)
    
    for i in range(start_i, num_trained_circuits):
        # Check if time limit is reached
        if time_limit is not None and (time.time() - start_time) > time_limit:
            print(f"Time limit of {time_limit} seconds reached. Stopping and saving checkpoint.")
            # Save checkpoint before exiting
            torch.save({
                'current_trial': i,
                'trial_losses': trial_losses,
                'trial_accs': trial_accs,
                'ordering': ordering,
                'composite_scores': composite_scores,
                'total_trials': num_trained_circuits
            }, checkpoint_path)
            break
        
        curr_circ_dir = os.path.join(results_dir, f'trial_{i + 1}')
        
        if not os.path.exists(curr_circ_dir):
            os.mkdir(curr_circ_dir)
        
        curr_candidate_inds = ordering[num_candidates_per_circuit * i:(i + 1) * num_candidates_per_circuit]
        curr_candidate_scores = composite_scores[curr_candidate_inds]
        curr_best_circuit_ind = curr_candidate_inds[np.argmax(curr_candidate_scores)]
        
        print(f"Training circuit {i+1}/{num_trained_circuits}")
        print(curr_candidate_inds, curr_best_circuit_ind)
        print(np.max(curr_candidate_scores))
        
        circ_gates, gate_params, inputs_bounds, weights_bounds = get_circ_params(os.path.join(circ_dir, f'circ_{curr_best_circuit_ind + 1}'))
        
        np.savetxt(curr_circ_dir + '/gates.txt', circ_gates, fmt="%s")
        # np.savetxt(curr_circ_dir + '/gate_params.txt', gate_params, fmt="%s")
        with open(os.path.join(curr_circ_dir, 'gate_params.txt'), 'w') as f:
            for params in gate_params:
                # Convert list to string with brackets and proper spacing
                line = str(params)
                f.write(line + '\n')
        np.savetxt(curr_circ_dir + '/inputs_bounds.txt', inputs_bounds)
        np.savetxt(curr_circ_dir + '/weights_bounds.txt', weights_bounds)
        
        np.savetxt(curr_circ_dir + '/searched_circuit_inds.txt', curr_candidate_inds)
        np.savetxt(curr_circ_dir + '/searched_circuit_scores.txt', curr_candidate_scores)
        np.savetxt(curr_circ_dir + '/sel_circuit_ind.txt', [curr_best_circuit_ind])
        np.savetxt(curr_circ_dir + '/sel_circuit_score.txt', [np.max(curr_candidate_scores)])
        
        circ_losses, circ_accs = train_tq_circ_and_save_results(curr_circ_dir, train_data_loader, test_data_loader, num_runs, num_epochs,
                                       num_qubits, num_meas_qubits, loss, learning_rate=learning_rate,
                                       resume=resume, checkpoint_freq=checkpoint_freq,
                                       time_limit=time_limit - (time.time() - start_time) if time_limit else None)
        
        trial_losses.append(circ_losses)
        trial_accs.append(circ_accs)
        
        # Save checkpoint after every checkpoint_freq circuits
        if (i + 1) % checkpoint_freq == 0:
            torch.save({
                'current_trial': i + 1,
                'trial_losses': trial_losses,
                'trial_accs': trial_accs,
                'ordering': ordering,
                'composite_scores': composite_scores,
                'total_trials': num_trained_circuits
            }, checkpoint_path)
            print(f"Checkpoint saved at trial {i+1}")

    # Save final checkpoint if not already saved
    torch.save({
        'current_trial': min(num_trained_circuits, i + 1),
        'trial_losses': trial_losses,
        'trial_accs': trial_accs,
        'ordering': ordering,
        'composite_scores': composite_scores,
        'total_trials': num_trained_circuits
    }, checkpoint_path)
    print(f"Final checkpoint saved")

    mean_loss = np.mean(trial_losses)
    mean_acc = np.mean(trial_accs)
        
    return mean_loss, mean_acc