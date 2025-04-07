import argparse
import os
import time
import numpy as np
import qiskit_aer.noise as noise

from elivagar.utils.dataset_circuit_hyperparams import dataset_circuit_hyperparams
from elivagar.utils.create_noise_models import get_noise_model, convert_braket_properties_to_qiskit_noise_model
from elivagar.inference.batch_inference import run_batched_parallel_inference_with_progress


def main():
    parser = argparse.ArgumentParser(description='Run batched and parallelized inference for quantum circuits')
    
    # Basic options
    parser.add_argument('--dataset', default=None, help='which dataset to train the circuits on')
    parser.add_argument('--num_qubits', default=None, type=int, help='number of qubits used by the generated circuits')
    parser.add_argument('--num_circs', default=25, type=int, help='number of circuits to perform inference for')
    parser.add_argument('--num_meas_qubits', type=int, default=None, help='number of qubits to measure in each circuit')
    parser.add_argument('--num_runs_per_circ', default=5, type=int, help='number of training runs for each circuit')
    parser.add_argument('--encoding_type', default=None, help='the encoding type to use for the data')
    parser.add_argument('--num_data_reps', default=None, type=int, help='the number of times to re-encode the data')
    parser.add_argument('--device_name', default=None, help='the name of the device to use a noise model of')
    
    # Performance tuning options
    parser.add_argument('--batch_size', default=10, type=int, help='number of circuits to run in a batch')
    parser.add_argument('--num_processes', default=None, type=int, help='number of parallel processes to use (defaults to min(4, CPU count))')
    parser.add_argument('--disable_parallel', action='store_true', help='disable parallel processing (use only batching)')
    parser.add_argument('--num_shots', default=1024, type=int, help='the number of shots executed to compute expectation values')
    parser.add_argument('--num_test_samples', default=None, type=int, help='the number of test samples to evaluate circuits on')
    
    # Circuit options
    parser.add_argument('--circ_prefix', default='circ', help='the common prefix for all the circuit folder names')
    parser.add_argument('--human_design', action='store_true', help='whether the circuit is human designed or not')
    parser.add_argument('--circs_dir', default='./', help='the folder where all the circuits are stored')
    parser.add_argument('--compute_noiseless', action='store_true', help='whether to compute noiseless outputs as a sanity check')
    
    # Device and transpilation options
    parser.add_argument('--use_qubit_mapping', action='store_true', help='whether to use qubit mapping or not')
    parser.add_argument('--device_properties_file', default=None, help='path to the device properties file')
    parser.add_argument('--qubit_mapping_filename', default='qubit_mapping.txt', help='path to the qubit mapping file')
    parser.add_argument('--transpiler_opt_level', default=0, type=int, help='optimization level for the transpiler')
    
    # Output options
    parser.add_argument('--file_suffix', default='', help='file suffixes for the saved files')
    parser.add_argument('--file_type', default='txt', help='file type for loading dataset')
    parser.add_argument('--results_save_dir', default='', help='folder to save inference results in')
    
    # Additional features
    parser.add_argument('--pick_best', action='store_true', help='pick the best training runs for the circuit or not')
    parser.add_argument('--use_quantumnat', action='store_true', help='use quantumnat or not')
    parser.add_argument('--quantumnat_trained_dir', default='', help='the folder where the quantumnat-trained models are stored')
    parser.add_argument('--is_regression', action='store_true', help='whether the task is regression or not')
    
    args = parser.parse_args()
    
    # Input validation
    if args.dataset is None:
        raise ValueError('Dataset cannot be None, please enter a valid dataset.')
    if args.device_name is None:
        raise ValueError('Device name cannot be None, please enter a valid device name.')
    
    # Auto-set dataset parameters if not provided
    if args.dataset in dataset_circuit_hyperparams:
        curr_dataset_hyperparams = dataset_circuit_hyperparams[args.dataset]
        
        if args.num_qubits is None:
            args.num_qubits = curr_dataset_hyperparams['num_qubits']
            
        if args.num_data_reps is None:
            args.num_data_reps = curr_dataset_hyperparams['num_data_reps']
    
    # Handle human-designed circuits
    if args.human_design:
        args.num_circs = 1
    
    # Set measurement qubits
    num_meas_qubits = args.num_meas_qubits
    meas_qubits = [i for i in range(num_meas_qubits)]
    
    # Start timing
    start = time.time()
    
    # Get device noise model
    if args.device_properties_file is None:
        noise_model, basis_gates, coupling_map = get_noise_model(args.device_name)
        index_map = None
    else:
        noise_model, index_map, basis_gates, coupling_map = convert_braket_properties_to_qiskit_noise_model(
            args.device_properties_file, args.device_name == 'rigetti_aspen_m_3'
        )
    
    # Force single process if parallel is disabled
    if args.disable_parallel:
        num_processes = 1
    else:
        num_processes = args.num_processes
    
    # Fixed progress file path
    progress_file = "/gpfs/u/home/PCPF/PCPFknng/scratch/eval_scripts/ames_eval/ames_eval_progress.json"
    
    # Run optimized inference with batching, parallelization and progress tracking
    run_batched_parallel_inference_with_progress(
        args.circs_dir, args.circ_prefix, args.num_circs, args.num_runs_per_circ,
        args.num_qubits, meas_qubits, args.device_name, noise_model, basis_gates,
        coupling_map, args.dataset, args.encoding_type, args.num_data_reps,
        args.num_test_samples, args.human_design, args.compute_noiseless,
        args.use_qubit_mapping, args.num_shots, args.qubit_mapping_filename,
        args.transpiler_opt_level, args.file_suffix, args.file_type, index_map, 
        args.results_save_dir, args.pick_best, args.use_quantumnat, 
        args.quantumnat_trained_dir, args.is_regression,
        args.batch_size, num_processes, progress_file
    )
    
    # Print total execution time
    total_time = time.time() - start
    print(f'Total time taken for {args.dataset} with batching and parallelization: {total_time:.2f}s')


if __name__ == '__main__':
    main()