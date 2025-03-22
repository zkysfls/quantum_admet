import pickle as pkl
import torch
import os
import numpy as np
import time

from elivagar.utils.datasets import TorchDataset
from elivagar.circuits.arbitrary import get_circ_params, generate_true_random_gate_circ
from elivagar.circuits.create_circuit import TQCirc
from elivagar.training.train_circ_np import train_tq_model, TQMseLoss

def train_tq_circ_and_save_results(circ_dir, train_data_loader, test_data_loader, num_runs, num_train_epochs,
                                   num_qubits, num_meas_qubits, loss_fn, dataset_name=None,
                                   save_loss_curves=False, file_suffix='', learning_rate=0.01,
                                   results_save_dir=None, quantize=False, noise_strength=0.05,
                                   use_qtn_vqc=False, tt_input_size=None, tt_ranks=None, tt_output_size=None,
                                   device=None, resume=False, checkpoint_freq=5, time_limit=None):
    """
    Train the TQ circuit in the directory passed in, and save the trained loss and accuracy values, as well as the trained model(s).
    
    Args:
        circ_dir: Directory containing circuit information
        train_data_loader: Training data loader
        test_data_loader: Test data loader
        num_runs: Number of training runs
        num_train_epochs: Number of training epochs per run
        num_qubits: Number of qubits
        num_meas_qubits: Number of measurement qubits
        loss_fn: Loss function
        dataset_name: Name of dataset (optional)
        save_loss_curves: Whether to save loss curves
        file_suffix: Suffix for saved files
        learning_rate: Learning rate
        results_save_dir: Directory to save results
        quantize: Whether to quantize
        noise_strength: Noise strength
        use_qtn_vqc: Whether to use QTN VQC
        tt_input_size: TT input size
        tt_ranks: TT ranks
        tt_output_size: TT output size
        device: Device to use for training
        resume: Whether to resume from a checkpoint
        checkpoint_freq: Frequency of checkpointing (in epochs)
        time_limit: Time limit in seconds (None means no limit)
    """
    start_time = time.time()
    
    if device is None:
        device = torch.device("cpu")
    
    circ_gates, gate_params, inputs_bounds, weights_bounds = get_circ_params(circ_dir)
    
    if results_save_dir is None:
        results_save_dir = circ_dir
    
    if dataset_name is not None:
        results_save_dir = results_save_dir + '/' + dataset_name.replace(' ', '_')
        
    if not os.path.exists(results_save_dir):
        os.mkdir(results_save_dir)
    
    # Checkpoint file using PyTorch format
    checkpoint_path = os.path.join(results_save_dir, 'circuit_checkpoint.pt')
    
    # Initialize or load checkpoint state
    start_j = 0
    losses_list = []
    accs_list = []
    
    if resume and os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)
        start_j = checkpoint['current_run']
        losses_list = checkpoint['losses_list']
        accs_list = checkpoint['accs_list']
        print(f"Resuming from run {start_j} of {num_runs}")

    for j in range(start_j, num_runs):
        # Check if time limit is reached
        if time_limit is not None and (time.time() - start_time) > time_limit:
            print(f"Time limit of {time_limit} seconds reached. Stopping and saving checkpoint.")
            # Save checkpoint before exiting
            torch.save({
                'current_run': j,
                'losses_list': losses_list,
                'accs_list': accs_list,
                'total_runs': num_runs
            }, checkpoint_path)
            break
            
        curr_train_dir = os.path.join(results_save_dir, f'run_{j + 1}')

        if not os.path.exists(curr_train_dir):
            os.mkdir(curr_train_dir)

        # Check if we already completed this run
        run_checkpoint_path = os.path.join(curr_train_dir, 'run_checkpoint.pt')
        model_path = os.path.join(curr_train_dir, 'model.pt')
        
        if resume and os.path.exists(model_path) and os.path.exists(run_checkpoint_path):
            run_checkpoint = torch.load(run_checkpoint_path)
            if run_checkpoint.get('completed', False):
                print(f"Run {j+1} already completed, loading results")
                losses_list.append(run_checkpoint['val_loss'])
                accs_list.append(run_checkpoint['accuracy'])
                continue

        model = TQCirc(
            circ_gates, gate_params, inputs_bounds, weights_bounds,
            num_qubits, False, quantize, noise_strength, use_qtn_vqc,
            tt_input_size, tt_ranks, tt_output_size
        ).to(device)
        
        opt = torch.optim.Adam(model.parameters(), lr=learning_rate)

        # Set up checkpoint-aware training with PyTorch checkpoint
        curr_stats = train_tq_model(
            model, num_meas_qubits, opt, loss_fn, train_data_loader, test_data_loader,
            num_train_epochs, 100, 10, return_train_losses=save_loss_curves, quantize=quantize,
            device=device, resume=resume, checkpoint_path=run_checkpoint_path,
            checkpoint_freq=checkpoint_freq, time_limit=time_limit - (time.time() - start_time) if time_limit else None
        )

        print(f'\nAccuracy: {curr_stats[1]} | MSE Loss: {curr_stats[0]}\n')

        # Save the model separately for easy loading
        torch.save(model.state_dict(), model_path)

        if save_loss_curves and len(curr_stats) > 2:
            np.savetxt(os.path.join(curr_train_dir, 'train_losses.txt'), curr_stats[2])
        
        losses_list.append(curr_stats[0])
        accs_list.append(curr_stats[1])
        
        # Mark run as completed using PyTorch checkpoint
        torch.save({
            'completed': True,
            'val_loss': curr_stats[0],
            'accuracy': curr_stats[1],
            'epochs_completed': num_train_epochs
        }, run_checkpoint_path)
        
        # Update overall checkpoint after each run
        torch.save({
            'current_run': j + 1,
            'losses_list': losses_list,
            'accs_list': accs_list,
            'total_runs': num_runs
        }, checkpoint_path)

    # Save final results
    np.savetxt(os.path.join(results_save_dir, f'val_losses{file_suffix}.txt'), losses_list)
    np.savetxt(os.path.join(results_save_dir, f'accs{file_suffix}.txt'), accs_list)
    
    return losses_list, accs_list 