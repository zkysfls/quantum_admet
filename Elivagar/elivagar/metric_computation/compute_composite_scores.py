import numpy as np
import os


def compute_composite_scores_for_circs(circ_dir, num_circs, device_name, num_data, num_params_for_rep_cap,
                                     num_cdcs, noise_importance=0.5):
    rep_cap_scores = []
    cnr_scores = []
    
    print("Starting file processing...")
    
    for i in range(num_circs):
        file_path = os.path.join(circ_dir, f'circ_{i + 1}', 'rep_cap', 
                                f'{num_data}_{num_params_for_rep_cap}', 'score.txt')
        # print(f"Processing rep_cap file: {file_path}")
        curr_rep_cap = np.genfromtxt(file_path)
        if curr_rep_cap.size > 0:  # Check if array is not empty
            rep_cap_scores.append(curr_rep_cap)
        else:
            print(f"Warning: Empty rep_cap file for circuit {i + 1}")
    
    if device_name is not None:
        for i in range(num_circs):
            file_path = os.path.join(circ_dir, f'circ_{i + 1}', f'cnr_{num_cdcs}',
                                   f'{device_name}', 'cnr.txt')
            # print(f"Processing CNR file: {file_path}")
            curr_cnr = np.genfromtxt(file_path)
            if curr_cnr.size > 0:  # Check if array is not empty
                cnr_scores.append(curr_cnr)
            else:
                print(f"Warning: Empty CNR file for circuit {i + 1}")
    else:
        cnr_scores = [1.0 for _ in range(len(rep_cap_scores))]
    
    rep_cap_scores = np.array(rep_cap_scores)
    cnr_scores = np.array(cnr_scores)
    
    
    cnr_scores = np.clip(cnr_scores, 1e-10, None)
    
    composite_scores = np.multiply(rep_cap_scores, np.power(cnr_scores, noise_importance))
    
    return composite_scores, rep_cap_scores, cnr_scores