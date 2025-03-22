import numpy as np
import torch
import json
import time
import os

from quantumnat.quantize import PACTActivationQuantizer


class TQCeLoss(torch.nn.Module):
    def __init__(self, num_useful_qubits, num_meas_qubits, device):
        super().__init__()
        
        self.filter_matrix = np.zeros((num_meas_qubits, num_useful_qubits))
        
        for i in range(num_useful_qubits):
            self.filter_matrix[i, i] = 1
            
        if device is None:
            device = torch.device("cpu")
            
        self.filter_matrix = torch.from_numpy(self.filter_matrix).to(torch.float32).to(device)
            
    def forward(self, preds, labels):
        useful_preds = torch.matmul(preds, self.filter_matrix)
        loss = torch.nn.functional.cross_entropy(useful_preds, labels.long().squeeze())
            
        return loss


class TQMseLoss(torch.nn.Module):
    def __init__(self, num_useful_qubits, num_meas_qubits, device=None):
        super().__init__()
        
        self.filter_matrix = np.zeros((num_meas_qubits, num_useful_qubits))
        
        if device is None:
            device = torch.device("cpu")
        
        for i in range(num_useful_qubits):
            self.filter_matrix[i, i] = 1
            
        self.filter_matrix = torch.from_numpy(self.filter_matrix).to(torch.float32).to(device)
        self.device = device
            
    def forward(self, preds, labels):
        # Make sure filter_matrix is on the same device as preds
        if self.filter_matrix.device != preds.device:
            self.filter_matrix = self.filter_matrix.to(preds.device)
        
        # Make sure labels is on the same device as preds
        if labels.device != preds.device:
            labels = labels.to(preds.device)
            
        useful_preds = torch.matmul(preds, self.filter_matrix)
        
        loss = torch.mean(torch.sum(torch.pow(torch.sub(useful_preds, labels), 2), 1))
            
        return loss


def compute_tq_model_acc(preds, labels, num_meas_qubits):
    # Make sure labels is on the same device as preds
    if labels.device != preds.device:
        labels = labels.to(preds.device)
    return torch.sum(torch.eq(torch.sum(torch.gt(torch.multiply(preds[:, :num_meas_qubits], labels), 0), 1), num_meas_qubits).to(torch.float))


def compute_tq_model_acc_ce(preds, labels, num_meas_qubits):
    # Make sure labels is on the same device as preds
    if labels.device != preds.device:
        labels = labels.to(preds.device)
    return torch.sum(torch.eq(torch.argmax(preds[:, :num_meas_qubits], dim=1, keepdim=True), labels))
 

def train_tq_model(model, num_meas_qubits, opt, loss, data_loader, test_data_loader,
                   epochs, print_freq=1, loss_window=50, acc_fn=None,
                   use_test=True, return_train_losses=False, quantize=False,
                   noise_strength=0.1, device=torch.device('cpu'), resume=False,
                   checkpoint_path=None, checkpoint_freq=5, time_limit=None):
    """
    Train a quantum model with checkpoint support using PyTorch's native checkpoint mechanism.
    
    Args:
        model: The quantum model to train
        num_meas_qubits: Number of measurement qubits
        opt: Optimizer
        loss: Loss function
        data_loader: Training data loader
        test_data_loader: Testing data loader
        epochs: Number of epochs to train
        print_freq: Print frequency
        loss_window: Window size for loss calculation
        acc_fn: Accuracy function
        use_test: Whether to use test data
        return_train_losses: Whether to return training losses
        quantize: Whether to quantize
        noise_strength: Noise strength
        device: Device to use for training
        resume: Whether to resume from a checkpoint
        checkpoint_path: Path to checkpoint file (.pt)
        checkpoint_freq: Frequency of checkpointing (in epochs)
        time_limit: Time limit in seconds (None means no limit)
    """
    start_time = time.time()
    device = torch.device("cpu")
    print(device)
    if acc_fn == None:
        if isinstance(loss, TQCeLoss):
            acc_fn= compute_tq_model_acc_ce
        else:
            acc_fn = compute_tq_model_acc
        
    quantizer = PACTActivationQuantizer(
        model, precision=4, alpha=1.0, backprop_alpha=False,
        device=device, lower_bound=-5, upper_bound=5
    )
    
    if quantize:
        model.set_noise_injection(True)
    
    losses = []
    valid_losses = []
    
    # Initialize or load checkpoint state
    start_epoch = 0
    
    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)
        
        if not checkpoint.get('completed', False):
            start_epoch = checkpoint.get('epoch', 0)
            model.load_state_dict(checkpoint['model_state_dict'])
            opt.load_state_dict(checkpoint['optimizer_state_dict'])
            losses = checkpoint.get('losses', [])
            print(f"Resuming from epoch {start_epoch} of {epochs}")
    
    for epoch in range(start_epoch, epochs):
        # Check if time limit is reached
        if time_limit is not None and (time.time() - start_time) > time_limit:
            print(f"Time limit of {time_limit} seconds reached. Stopping and saving checkpoint.")
            
            # Save checkpoint before exiting
            if checkpoint_path:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'losses': losses,
                    'completed': False
                }, checkpoint_path)
            break
        
        quantizer.register_hook()
        
        for step, (x, y) in enumerate(data_loader):
            x = x.to(torch.float).to(device)
            y = y.to(device)

            opt.zero_grad()
            
            out = model(x)
    
            batch_loss = loss(out, y)
            batch_loss.backward()
            
            losses.append(batch_loss.detach().item())

            opt.step()

            if not (step % print_freq):
                batch_acc = acc_fn(out, y, num_meas_qubits) / y.shape[0]
                print(f'Epoch {epoch + 1} | Step {step + 1} | Loss: {(losses[-1]):7.5} | Acc: {batch_acc:7.5}')
        
        # Save checkpoint at checkpoint_freq intervals
        if checkpoint_path and (epoch + 1) % checkpoint_freq == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': opt.state_dict(),
                'losses': losses,
                'completed': False
            }, checkpoint_path)
            print(f"Checkpoint saved at epoch {epoch + 1}")
                
        quantizer.remove_hook()

    model.set_noise_injection(False)
        
    test_losses = []
    test_accs = []
    
    if use_test:
        num_test_samples = 0

        quantizer.register_hook()
        
        for x, y in test_data_loader:
            x = x.to(torch.float).to(device)
            y = y.to(device)
            
            preds = model(x)

            test_losses.append(loss(preds, y).detach().numpy())
            test_accs.append(acc_fn(preds, y, num_meas_qubits).detach().numpy())
            
            num_test_samples += x.shape[0]
            
        quantizer.remove_hook()

        ret_val = [np.mean(test_losses), np.sum(test_accs) / num_test_samples]
    else:
        ret_val = []
        
    if return_train_losses:
        ret_val.append(losses)
    
    # Mark training as completed if we finished all epochs
    if checkpoint_path and epoch == epochs - 1:
        torch.save({
            'epoch': epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'losses': losses,
            'val_loss': ret_val[0] if ret_val else None,
            'accuracy': ret_val[1] if len(ret_val) > 1 else None,
            'completed': True
        }, checkpoint_path)
        
    return ret_val