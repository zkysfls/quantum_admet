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

# Function to count completed trials
count_completed_trials() {
    # Count trial directories in the results directory
    local trial_count=$(find "$RESULTS_DIR" -type d -name "trial_*" 2>/dev/null | wc -l)
    echo "$trial_count"
}

# Main resubmission loop
resubmit_count=0

echo "Starting auto-resubmission script at $(date)"

while [ $resubmit_count -lt $MAX_RESUBMISSIONS ]; do
    # Check if we have enough completed trials
    current_trials=$(count_completed_trials)
    echo "Current completed trials: $current_trials/$TOTAL_TRIALS"
    
    if [ "$current_trials" -ge "$TOTAL_TRIALS" ]; then
        echo "Target number of trials ($TOTAL_TRIALS) has been reached. Stopping."
        exit 0
    fi
    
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
    
    # Check if job is actually completed by verifying it's no longer in the queue
    job_completed=false
    # Counter for consecutive empty squeue results
    empty_squeue_count=0
    
    while [ "$job_completed" = false ]; do
        # Use squeue to check job status
        squeue_output=$(squeue -j "$job_id" -h 2>/dev/null)
        
        if [ -z "$squeue_output" ]; then
            # Job not found in queue
            empty_squeue_count=$((empty_squeue_count + 1))
            echo "Job $job_id not found in queue (check $empty_squeue_count of 3)"
            
            if [ $empty_squeue_count -ge 3 ]; then
                echo "Job $job_id has been missing from queue for 3 consecutive checks. Assuming it's completed."
                job_completed=true
            else
                echo "Waiting 30 seconds before checking again..."
                sleep 30
            fi
        else
            # Job is still in queue, extract and display status
            job_status=$(echo "$squeue_output" | awk '{print $5}')
            echo "Job $job_id status: $job_status ($(date))"
            empty_squeue_count=0  # Reset counter
            sleep 60  # Check every minute
        fi
    done
    
    # Add a small delay to ensure file system is updated
    sleep 10
    
    echo "Job $job_id completed at $(date)"
    resubmit_count=$((resubmit_count + 1))
    echo "Resubmission count: $resubmit_count of $MAX_RESUBMISSIONS"
    
    # Check for completion files
    checkpoint_exists=false
    if [ -f "$RESULTS_DIR/elivagar_checkpoint.pt" ]; then
        echo "Found checkpoint file at $RESULTS_DIR/elivagar_checkpoint.pt"
        checkpoint_exists=true
    else
        echo "Warning: No checkpoint file found at $RESULTS_DIR/elivagar_checkpoint.pt"
    fi
    
    # Check if we have enough trials after this job completed
    current_trials=$(count_completed_trials)
    echo "Current completed trials after job completion: $current_trials/$TOTAL_TRIALS"
    
    if [ "$current_trials" -ge "$TOTAL_TRIALS" ]; then
        echo "Target number of trials ($TOTAL_TRIALS) has been reached. Stopping."
        exit 0
    fi
done

echo "Maximum number of resubmissions reached. Please check the training status manually."