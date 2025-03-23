#!/bin/bash
set -e  # Exit on error

# Directory containing results and checkpoints
RESULTS_DIR="../../candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/Clearance_Microsome_AZ/search_10_ibm_rensselaer"
# Total number of trials needed
TOTAL_TRIALS=250
# Path to your training job script
JOB_SCRIPT="train_job.sh"
# Maximum number of resubmissions (as a safety measure)
MAX_RESUBMISSIONS=50

# Main resubmission loop
resubmit_count=0

echo "Starting auto-resubmission script at $(date)"

while [ $resubmit_count -lt $MAX_RESUBMISSIONS ]; do
    # Submit the job and get the job ID
    echo "Submitting job using $JOB_SCRIPT"
    submit_output=$(sbatch "$JOB_SCRIPT")
    echo "Submission output: $submit_output"
    
    job_id=$(echo "$submit_output" | awk '{print $4}')
    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        echo "ERROR: Failed to get valid job ID. Got: '$job_id'"
        echo "Full submission output: $submit_output"
        exit 1
    fi
    
    echo "Submitted job with ID: $job_id at $(date)"
    
    # Wait for the job to finish
    echo "Waiting for job $job_id to complete..."
    
    # Initial check
    job_status=$(squeue -j "$job_id" -h -o %T 2>/dev/null || echo "COMPLETED")
    
    while [[ -n "$job_status" && "$job_status" != "COMPLETED" ]]; do
        echo "Job $job_id status: $job_status ($(date))"
        sleep 60  # Check every minute
        job_status=$(squeue -j "$job_id" -h -o %T 2>/dev/null || echo "COMPLETED")
    done
    
    # Add a small delay to ensure SLURM database is updated
    sleep 10
    
    echo "Job $job_id completed at $(date)"
    resubmit_count=$((resubmit_count + 1))
    echo "Resubmission count: $resubmit_count of $MAX_RESUBMISSIONS"
    
    # Optional: Check if training is actually complete before resubmitting
    if [ -f "$RESULTS_DIR/elivagar_checkpoint.pt" ]; then
        echo "Found checkpoint file. Training may still be in progress."
    else
        echo "Warning: No checkpoint file found at $RESULTS_DIR/elivagar_checkpoint.pt"
    fi
done

echo "Maximum number of resubmissions reached. Please check the training status manually."