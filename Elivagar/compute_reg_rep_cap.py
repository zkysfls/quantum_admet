import argparse
import os
import numpy as np
import pennylane as qml

from elivagar.metric_computation.compute_rep_cap import compute_reg_rep_cap_for_circuits

def main():
    parser = argparse.ArgumentParser(description='Compute regression representational capacity for quantum circuits')
    parser.add_argument('--dataset', default=None, help='which dataset to compute regression rep cap on')
    parser.add_argument('--num_qubits', type=int, default=None, help='number of qubits used by the generated circuits')
    parser.add_argument('--num_meas_qubits', type=int, default=None, help='number of qubits to measure in each circuit')
    parser.add_argument('--num_circs', type=int, default=2500, help='number of circuits to perform rep cap computation for')
    parser.add_argument('--encoding_type', default=None, help='the encoding type to use for the data')
    parser.add_argument('--num_data_reps', type=int, default=None, help='the number of times to re-encode the data')
    parser.add_argument('--circ_prefix', default='circ', help='the common prefix for all the circuit folder names')
    parser.add_argument('--circs_dir', default='./', help='the folder where all the circuits are stored')
    parser.add_argument('--dataset_file_extension', default='txt', type=str, help='extension for the dataset files')
    parser.add_argument('--num_param_samples', type=int, default=32,
                        help='number of parameter vectors to average over')
    parser.add_argument('--num_samples', type=int, default=32,
                        help='number of samples to use from the dataset')
    parser.add_argument('--sigma', type=float, default=1.0,
                        help='sigma parameter for creating regression ideal matrix')
    args = parser.parse_args()
    
    if args.dataset is None:
        raise ValueError('Dataset cannot be None, please enter a valid dataset.')
    
    reg_rep_caps = compute_reg_rep_cap_for_circuits(
        circs_dir=args.circs_dir,
        num_circs=args.num_circs,
        circ_prefix=args.circ_prefix,
        num_qubits=args.num_qubits,
        num_meas_qubits=args.num_meas_qubits,
        dataset_name=args.dataset,
        num_samples=args.num_samples,
        num_param_samples=args.num_param_samples,
        encoding_type=args.encoding_type,
        num_data_reps=args.num_data_reps,
        file_type=args.dataset_file_extension,
        sigma=args.sigma
    )
    
    print(f"Regression RepCap computation completed for {len(reg_rep_caps)} circuits")
    print(f"Results saved to: {args.circs_dir}/reg_rep_cap_scores_{args.num_samples}_{args.num_param_samples}.txt")
    
if __name__ == '__main__':
    main()