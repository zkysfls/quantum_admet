import argparse
import os
import numpy as np
import pennylane as qml

from elivagar.training.train_circuits_from_predictors import train_elivagar_circuits

def main():
    train_elivagar_circuits(circ_dir='./experiments/caco2/elivagar_balance_0114', 
                        dataset='caco2', 
                        embed_type='angle', 
                        num_data_reps=1, 
                        device_name='ibm_rensselaer', 
                        num_epochs=200, 
                        batch_size=256,
                        num_qubits=7, 
                        num_meas_qubits=1,
                        num_data_for_rep_cap=32,
                        num_params_for_rep_cap=32,
                        num_cdcs=32, num_candidates_per_circuit=1,
                        num_circuits=250, num_runs=5, noise_importance=0.25,
                        file_type='npy', is_regression=True)
    
if __name__ == '__main__':
    main()