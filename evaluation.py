import math
import random
import time
import glob
import csv
import pandas as pd
import numpy as np
from PIL import Image
import utils

from pprint import pprint


def get_std_mean_for_one_horizon(whole_df, predict_horizon):
    ph_df = whole_df.loc[whole_df['predict_horizon'] == predict_horizon]
    row_std = ph_df.std()
    row_mean = ph_df.mean()
    row_median = ph_df.median()
    row_75_quantile = ph_df.quantile(0.75)
    row_25_quantile = ph_df.quantile(0.25)

    return row_std, row_mean, row_median, row_75_quantile, row_25_quantile


def get_std_values_for_every_second(folder_dir, output_file_name):
    df_list = []
    atc_files = glob.glob(f"{folder_dir}/*.csv")
    
    for file_name in atc_files:
        data = pd.read_csv(file_name, sep = ",")
        df_list.append(data)
    whole_df = pd.concat(df_list, ignore_index=True)
    whole_df = whole_df[["predict_horizon", "FDE_mean", "FDE_min", "ADE_mean", "ADE_min", "num_predicted_trajs"]]
    header = ["predict_horizon", "FDE_mean", "FDE_std", "top_k_FDE", "top_k_FDE_std", "ADE_mean", "ADE_std",  "top_k_ADE", "top_k_ADE_std", "num_predicted_trajs"]
    with open(output_file_name, "w", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        for predict_horizon in range(10, 61, 10):
            row_std, row_mean, row_median, row_75_quantile, row_25_quantile = get_std_mean_for_one_horizon(whole_df, predict_horizon)
            row_std = row_std.round(3)
            row_mean = row_mean.round(3)
            row_median = row_median.round(3)
            row_25_quantile = row_25_quantile.round(3)
            row_75_quantile = row_75_quantile.round(3)
            writer.writerow([predict_horizon, row_mean["FDE_mean"], row_std["FDE_mean"], row_mean["FDE_min"], row_std["FDE_min"], row_mean["ADE_mean"], row_std["ADE_mean"], row_mean["ADE_min"], row_std["ADE_min"], row_mean["num_predicted_trajs"]])


def get_position_in_predicted_traj(timestamp, predicted_traj):
    if timestamp > predicted_traj[-1,0]:
        return None
    diff_array = np.abs(predicted_traj[:, 0] - timestamp)
    min_time_diff_index = np.argmin(diff_array)
    nearest_time = predicted_traj[min_time_diff_index][0]
    if diff_array[min_time_diff_index] == 0:
        return predicted_traj[min_time_diff_index][1:3]
    if timestamp > nearest_time:
        i1 = min_time_diff_index
        i2 = min_time_diff_index + 1
    if timestamp < nearest_time:
        i1 = min_time_diff_index - 1
        i2 = min_time_diff_index

    proportion = (timestamp - predicted_traj[i1][0]) / (predicted_traj[i2][0] - predicted_traj[i1][0])
    x = proportion * (predicted_traj[i2][1] - predicted_traj[i1][1]) + predicted_traj[i1][1]
    y = proportion * (predicted_traj[i2][2] - predicted_traj[i1][2]) + predicted_traj[i1][2]

    return np.array([x, y])


def get_position_in_ground_truth(timestamp, traj):
    if timestamp > traj[-1,0]:
        return None
    diff_array = np.abs(traj[:, 0] - timestamp)
    min_time_diff_index = np.argmin(diff_array)
    nearest_time = traj[min_time_diff_index][0]
    if diff_array[min_time_diff_index] == 0:
        return traj[min_time_diff_index][1:3]
    
    if timestamp > nearest_time:
        i1 = min_time_diff_index
        i2 = min_time_diff_index + 1
    if timestamp < nearest_time:
        i1 = min_time_diff_index - 1
        i2 = min_time_diff_index

    proportion = (timestamp - traj[i1][0]) / (traj[i2][0] - traj[i1][0])
    x = proportion * (traj[i2][1] - traj[i1][1]) + traj[i1][1]
    y = proportion * (traj[i2][2] - traj[i1][2]) + traj[i1][2]

    return np.array([x, y])


def get_error_list_with_predict_timestamp(ground_truth_traj, predicted_traj, start_predict_position):
    ADE = []
    for predicted_point in predicted_traj[start_predict_position+1:]:
        timestamp = round(predicted_point[0],2)
        
        predicted_position = predicted_point[1:3]
        ground_truth_position = get_position_in_ground_truth(timestamp, ground_truth_traj)

        if ground_truth_position is None:
            break
        ADE.append(round(utils.get_euclidean_distance(ground_truth_position, predicted_position), 5))

    return ADE