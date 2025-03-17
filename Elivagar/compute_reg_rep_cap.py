import argparse
import os
import numpy as np
import pennylane as qml

from elivagar.metric_computation.compute_rep_cap import compute_reg_rep_cap_for_circuits

def main():
    reg_rep_caps = compute_reg_rep_cap_for_circuits(
    circs_dir='/home/zhengk5/experiments/candidate_cirs/32_params_7_qubits/ibm_rensselaer/elivagar_0204/Clearance_Hepatocyte_AZ',
    num_circs=2500,
    circ_prefix='circ',
    num_qubits=7,
    num_meas_qubits=1,
    dataset_name='clearance_hepatocyte_az',
    num_samples=32,
    num_param_samples=32,
    encoding_type='angle',
    num_data_reps=1,
    file_type='npy',
    sigma=1.0
)
    
if __name__ == '__main__':
    main()