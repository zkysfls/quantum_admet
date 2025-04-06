import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, auc, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def mse_batch_loss(preds, labels, mean=True):
    """
    MSE sample loss for a batch of predictions and labels. Use only with 1-dimensional predictions.
    """
    losses = np.power(np.subtract(preds, labels), 2)

    if mean:
        losses = np.mean(losses)
        
    return losses 


def mse_vec_batch_loss(preds, labels):
    """
    MSE loss for a batch of predictions and labels. Use only with 2-dimensional batch of predictions.
    """
    return np.mean(np.sum(np.power(np.subtract(preds, labels), 2), 1))


def batch_acc(preds, labels):
    """
    Accuracy for a batch of predictions and labels. Use only with 1-dimensional predictions.
    """    
    return np.mean(mse_batch_loss(preds, labels, False) < 1)


def vec_batch_acc(preds, labels):
    """
    Accuracy for a batch of predictions and labels. Use nly with 2-dimensional batch of predictions.
    """
    return np.mean(np.sum(np.multiply(preds, labels) > 0, 1) == preds.shape[1])


def calculate_extended_metrics(preds, labels, plot, save_path):
    """
    Calculate extended metrics using prediction values in [-1,1] and labels in {-1,1}.
    """
    pred_min = np.min(preds)
    pred_max = np.max(preds)
    preds_normalized = 2 * (preds - pred_min) / (pred_max - pred_min) - 1
    pred_labels = np.sign(preds)  # Convert to {-1,1}
    metrics = {
        'mse': mse_batch_loss(preds, labels),
        'accuracy': batch_acc(preds, labels),
        'f1': f1_score((labels + 1) // 2, (pred_labels + 1) // 2),
    }
    
    # Calculate PR-AUC using properly scaled probabilities
    probs = (preds_normalized + 1) / 2  # Convert normalized predictions to [0,1]
    labels_binary = (labels + 1) / 2     # Convert labels to {0,1}
    
    # Ensure probabilities are in [0,1]
    probs = np.clip(probs, 0, 1)
    precision, recall, _ = precision_recall_curve(labels_binary, probs)
    metrics['pr_auc'] = auc(recall, precision)
    #print("precision: ", precision)
    #print("recall: ", recall)

    # Plot PR curve if requested
    if plot:
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, 'b-', label=f'PR curve (AUC = {metrics["pr_auc"]:.3f})')
        
        # Add baseline (no skill classifier line)
        baseline = np.sum(labels_binary) / len(labels_binary)
        plt.axhline(y=baseline, color='r', linestyle='--', 
                   label=f'Baseline ({baseline:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.savefig(save_path)
        plt.close()

    return metrics

def plot_quantum_confusion_matrix(preds, labels, save_path):
    """
    Plot confusion matrix using prediction values in [-1,1] and labels in {-1,1}.
    """
    pred_labels = np.sign(preds)
    cm = confusion_matrix(labels, pred_labels)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[-1, 1], yticklabels=[-1, 1])
    plt.title('Quantum Predictions Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()


    

def plot_quantum_pr_curve(preds, labels, save_path):
    """
    Plot PR curve using prediction values in [-1,1] and labels in {-1,1}.
    """

    pred_min = np.min(preds)
    pred_max = np.max(preds)
    preds_normalized = 2 * (preds - pred_min) / (pred_max - pred_min) - 1
    probs = (preds_normalized + 1) / 2  # Convert normalized predictions to [0,1]
    labels_binary = (labels + 1) / 2     # Convert labels to {0,1}
    
    precision, recall, _ = precision_recall_curve(labels_binary, probs)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision)
    plt.title('Quantum Predictions PR Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.savefig(save_path)
    plt.close()