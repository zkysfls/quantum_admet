#!/bin/bash

# Directory containing results and checkpoints
RESULTS_DIR="../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/Clearance_Microsome_AZ/search_10_ibm_rensselaer"
# Total number of trials needed
TOTAL_TRIALS=250
# Path to your training job script
JOB_SCRIPT="train_job.sh"
# Maximum number of resubmissions (as a safety measure)
MAX_RESUBMISSIONS=50

# Function to check current trial progress
check_progress() {
    # Check if checkpoint exists
    CHECKPOINT_FILE="${RESULTS_DIR}/elivagar_checkpoint.pt"
    
    if [ ! -f "$CHECKPOINT_FILE" ]; then
        echo "No checkpoint found. Starting from the beginning."
        return 0
    fi
    
    # Use Python to read the PyTorch checkpoint and extract current trial
    CURRENT_TRIAL=$(python3 -c "
import torch
import sys
try:
    checkpoint = torch.load('$CHECKPOINT_FILE')
    current_trial = checkpoint['current_trial']
    total_trials = checkpoint['total_trials']
    print(current_trial)
except Exception as e:
    print('0')
    sys.stderr.write(f'Error reading checkpoint: {e}')
")
    
    echo "Current progress: $CURRENT_TRIAL / $TOTAL_TRIALS trials completed"
    
    # Check if training is complete
    if [ "$CURRENT_TRIAL" -ge "$TOTAL_TRIALS" ]; then
        return 1  # Training complete
    else
        return 0  # Not complete, continue
    fi
}

# Main resubmission loop
resubmit_count=0

while [ $resubmit_count -lt $MAX_RESUBMISSIONS ]; do
    # Check if we're done
    check_progress
    training_status=$?
    
    if [ $training_status -eq 1 ]; then
        echo "Training complete! All $TOTAL_TRIALS trials finished."
        exit 0
    fi
    
    # Submit the job and get the job ID
    job_id=$(sbatch "$JOB_SCRIPT" | awk '{print $4}')
    echo "Submitted job with ID: $job_id"
    
    # Wait for the job to finish
    echo "Waiting for job to complete..."
    squeue -j "$job_id" -h
    while [ $? -eq 0 ]; do
        sleep 60  # Check every minute
        squeue -j "$job_id" -h >/dev/null
    done
    
    echo "Job $job_id completed. Checking progress..."
    resubmit_count=$((resubmit_count + 1))
    echo "Resubmission count: $resubmit_count of $MAX_RESUBMISSIONS"
done

echo "Maximum number of resubmissions reached. Please check the training status manually."