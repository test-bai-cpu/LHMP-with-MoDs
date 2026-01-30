import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import *
import csv
import sys
import os
from datetime import datetime, timezone

from trajectory_predictor_rank import TrajectoryPredictor
import plot_figures
from exception import SkipPersonIDException
import utils


def get_all_person_id(data):
    person_id_list = list(data.person_id.unique())
    return person_id_list


def get_human_traj_data_by_person_id(human_traj_origin_data, person_id):
    human_traj_data_by_person_id = human_traj_origin_data.loc[human_traj_origin_data['person_id'] == person_id]
    human_traj_array = human_traj_data_by_person_id[["time", "x", "y", "velocity", "motion_angle"]].to_numpy()

    return human_traj_array


def get_traj_hour(human_traj_data_by_person_id):
    start_time = human_traj_data_by_person_id[0][0]
    hour_jp = datetime.fromtimestamp(int(start_time), tz=timezone.utc).hour + 9
    
    if hour_jp < 9: 
        hour_jp = 9
    if hour_jp > 21:
        hour_jp = 21
    
    return hour_jp


def run_experiment(save_figures, exp_type, cliff_map_dir, human_traj_file, result_file, observed_tracklet_length, planning_horizon, delta_t, r_s, beta, pure_CVM, most_likely_mode, generate_traj_num):
    start_length = 0
    
    if exp_type == "general":
        cliff_map_data = utils.read_cliff_map_data(cliff_map_dir)
    human_traj_data = utils.read_human_traj_data(human_traj_file)

    person_id_list = get_all_person_id(human_traj_data)
    print("In total, there are " + str(len(person_id_list)) + " trajectories.")

    header = ["person_id", "predict_horizon", "FDE_mean", "FDE_std", "FDE_min", "FDE_1", "FDE_median", "FDE_3", "ADE_mean", "ADE_std", "ADE_min", "ADE_1", "ADE_median", "ADE_3", "top_k_ADE_by_timestep", "num_predicted_trajs"]    
    with open(result_file, "w", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
    
    # for person_id in [14192801]:
    for person_id in tqdm(person_id_list):

        # start_time = time.time()
        human_traj_data_by_person_id = get_human_traj_data_by_person_id(human_traj_data, person_id)
        
        if exp_type == "time-conditioned":
            hour_jp = get_traj_hour(human_traj_data_by_person_id) # hour number in Japan time zone
            selected_cliff_map_file = f"cliffmap-{hour_jp}.csv"
            cliff_map_data = utils.read_cliff_map_data(f"{cliff_map_dir}/{selected_cliff_map_file}")
        
        trajectory_predictor = TrajectoryPredictor(
            cliff_map_origin_data=cliff_map_data,
            human_traj_origin_data=human_traj_data_by_person_id,
            person_id=person_id,
            start_length=start_length,
            observed_tracklet_length=observed_tracklet_length,
            max_planning_horizon=planning_horizon,
            delta_t=delta_t,
            result_file=result_file,
            r_s=r_s,
            beta=beta,
            generate_traj_num=generate_traj_num,
        )
        if not trajectory_predictor.check_human_traj_data():
            continue

        try:
            if pure_CVM:
                all_predicted_trajectory_list = trajectory_predictor.predict_multiple_human_traj_cvm()
            else:
                all_predicted_trajectory_list = trajectory_predictor.predict_multiple_human_traj()
        except SkipPersonIDException:
            trajectory_predictor.skipped_person_ids.append(person_id)
            continue
        
        try:
            if most_likely_mode: # use ranking method and evaluate most likely trajectory
                predicted_horizon, res_FDE, res_ADE = trajectory_predictor.evaluate_ADE_FDE_result_most_likely(all_predicted_trajectory_list)
            else: # evaluate average over all predicted K trajectories
                predicted_horizon, res_FDE, res_ADE = trajectory_predictor.evaluate_ADE_FDE_result_average(all_predicted_trajectory_list)
        except SkipPersonIDException:
            continue

        ################## save one person's predicted trajectory #########################
        # predicted_motion_list = trajectory_predictor.predict_one_human_traj()
        # np.savetxt("predict_trajectory.csv", predicted_motion_list, delimiter=",")
        # pprint(predicted_motion_list)
        # plot_figures.plot_predicted_traj(predicted_motion_list)
        ###################################################################################

        ################## For save plot of each prediction ###################################
        if not save_figures:
            continue
        plt.clf()
        plt.close('all')
        plt.figure(figsize=(10, 6), dpi=100)
        plt.subplot(111, facecolor='white')
        img = plt.imread("maps/atc-map/localization_grid_white.jpg")
        plt.imshow(img, cmap='gray', vmin=0, vmax=255, extent=[-60, 80, -40, 20])
        plot_figures.plot_cliff_map_with_weight(cliff_map_data)
               
        textstr = '\n'.join((
            "horizon = " + str(predicted_horizon),
            "ADE = " + "{:.3f}".format(round(res_ADE, 3)),
            "FDE = " + "{:.3f}".format(round(res_FDE, 3))))
        # these are matplotlib.patch.Patch properties
        props = dict(boxstyle='round', facecolor = "gainsboro", alpha=1)
        # place a text box in upper left in axes coords
        plt.text(40, 10, textstr, fontsize=15,
                verticalalignment='top', bbox=props)

        plot_figures.plot_all_predicted_trajs(all_predicted_trajectory_list, observed_tracklet_length=observed_tracklet_length)
        plot_figures.plot_human_traj_v2(human_traj_data_by_person_id[start_length:, :], observed_tracklet_length=observed_tracklet_length)

        plt.rcParams['pdf.fonttype'] = 42
        plt.rcParams['ps.fonttype'] = 42
        
        plt.yticks(fontsize=20)
        plt.xticks(fontsize=20)

        os.makedirs(f"example_figures/{person_id}", exist_ok=True)
        plt.savefig(f"example_figures/{person_id}/cliff_{person_id}.png", bbox_inches='tight')
        ########################################################################################


def main(r_s, beta, generate_traj_num, version, most_likely_mode, exp_type, save_figures):
    cliff_map_dir = ""
    if exp_type == "time-conditioned":
        cliff_map_dir = "MoDs/atc/cliffmap-hours"
    elif exp_type == "general":
        cliff_map_dir = "MoDs/atc/cliffmap/cliffmap-general.csv"
    
    for atc_date in ["1031"]:
    # for atc_date in ["1028", "1104", "1111", "1118", "1125", "1031", "1107", "1114", "1121"]:
        print("------------------in ATC date: ", atc_date, "------------------")
        human_traj_file = f"dataset/atc/{atc_date}.csv"
        
        observed_tracklet_length = 3
        planning_horizon = 60
        pure_CVM = False
        delta_t = 1
        
        os.makedirs(f"results/atc-cliff/{version}", exist_ok=True)
        result_file = f"results/atc-cliff/{version}/{atc_date}_results.csv"
        
        run_experiment(save_figures, exp_type, cliff_map_dir, human_traj_file, result_file, observed_tracklet_length, planning_horizon, delta_t, r_s, beta, pure_CVM, most_likely_mode, generate_traj_num)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        r_s = float(sys.argv[1])
        beta = float(sys.argv[2])
        generate_traj_num = int(sys.argv[3])
        version = sys.argv[4]
        most_likely_mode = int(sys.argv[5])
        exp_type = sys.argv[6]
        save_figures = sys.argv[7]
    else:
        r_s = 1
        beta = 1
        generate_traj_num = 5
        version = "v1"
        most_likely_mode = 2
        exp_type = "time-conditioned"
        # exp_type = "general"
        save_figures = False
    
    main(r_s, beta, generate_traj_num, version, most_likely_mode, exp_type, save_figures)
    