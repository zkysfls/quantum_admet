#!/bin/bash

python3 generate_device_aware_circuits.py --target_dataset mnist_2 --num_circs 25 --device_name ibm_rensselaer --save_dir ./experiments/mnist_2/20_params/ibm_rensselaer/elivagar --temp 0.5 --add_rotations