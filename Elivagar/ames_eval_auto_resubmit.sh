#!/bin/bash
set -e  # Exit on error

# Configuration
PROGRESS_FILE="/gpfs/u/home/PCPF/PCPFknng/scratch/eval_scripts/ames_eval/ames_eval_progress.json"
JOB_SCRIPT="/gpfs/u/home/PCPF/PCPFknng/scratch/eval_scripts/ames_eval/ames_eval_job.sh"
TOTAL_TRIALS=2500
MAX_RESUBMISSIONS=50

# Function to count completed trials
count_completed_trials() {
    if [ ! -f "$PROGRESS_FILE" ]; then
        echo "0"
        return
    fi
    
    # Use jq to count completed trials in the JSON file
    if command -v jq &>/dev/null; then
        jq '.completed_trials | length' "$PROGRESS_FILE" 2>/dev/null || echo "0"
    else
        # Fallback if jq is not available - count array entries
        grep -o "," "$PROGRESS_FILE" | wc -l | awk '{print $1+1}' || echo "0"
    fi
}

# Initialize progress file if it doesn't exist
if [ ! -f "$PROGRESS_FILE" ]; then
    echo "{\"total_trials\": $TOTAL_TRIALS, \"completed_trials\": [], \"last_updated\": \"$(date -Iseconds)\"}" > "$PROGRESS_FILE"
    echo "Created new progress file: $PROGRESS_FILE"
fi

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
    
    # Submit the job without any modifications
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
            # Job is still in queue
            empty_squeue_count=0  # Reset counter
            sleep 60  # Check every minute
        fi
    done
    
    # Add a small delay to ensure file system is updated
    sleep 10
    
    echo "Job $job_id completed at $(date)"
    resubmit_count=$((resubmit_count + 1))
    echo "Resubmission count: $resubmit_count of $MAX_RESUBMISSIONS"
    
    # Check if we have enough trials after this job completed
    current_trials=$(count_completed_trials)
    echo "Current completed trials after job completion: $current_trials/$TOTAL_TRIALS"
    
    if [ "$current_trials" -ge "$TOTAL_TRIALS" ]; then
        echo "Target number of trials ($TOTAL_TRIALS) has been reached. Stopping."
        exit 0
    fi
done

echo "Maximum number of resubmissions reached. Please check the processing status manually." 