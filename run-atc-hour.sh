#!/bin/bash

############################## For running time-conditioned CLiFF-LHMP #############################
r_s=1 # Hyperparameters for CLiFF-LHMP, sampling radius
beta=1 # Hyperparameters for CLiFF-LHMP, for biasing with sample and CVM.
generate_traj_num=5 # Number of trajectories to generate per prediction
most_likely_mode=True # Set to True to use most likely mode, False to average over output K trajectories
exp_type="general" # Use "time-conditioned" or "general"
save_figures=False # Set to True to save prediction figures, False otherwise

version="r${r_s}_b${beta}_k${generate_traj_num}_rank${most_likely_mode}_${exp_type}"
python3 main_atc.py "$r_s" "$beta" "$generate_traj_num" "$version" "$most_likely_mode" "$exp_type" "$save_figures"
####################################################################################################
