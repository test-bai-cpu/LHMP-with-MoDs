import numpy as np
import pandas as pd
from math import dist
import json
import math
from scipy.io import loadmat

def cart2pol(x, y):
    rho = np.sqrt(x ** 2 + y ** 2)
    phi = np.arctan2(y, x)
    return rho, phi


def pol2cart(rho, phi):
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    return x, y


def millimeter_to_meter(data, column_names):
    for column_name in column_names:
        data[column_name] = data[column_name].apply(lambda x: x / 1000)
    return data


def pixel_to_meter(data, column_names):
    for column_name in column_names:
        data[column_name] = data[column_name].apply(lambda x: x * 0.0247)
    return data


def get_euclidean_distance(position_array_1, position_array_2):
    return dist(position_array_1, position_array_2)


def get_euclidean_distance_point(x1, y1, x2, y2):
    return dist((x1, y1), (x2, y2))


## Here is the mahalanobis distance between circular value!!!!
def get_mahalanobis_distance(point, SWGMM):
    mean = SWGMM[2:4]
    cov = [SWGMM[4:6], SWGMM[6:8]]
    cov = np.array(cov)
    
        
    ## For not circular value
    diff = point - mean

    ## For circular value
    theta_diff = circdiff(point[0], mean[0])
    speed_diff = point[1] - mean[1]
    diff = np.array([theta_diff, speed_diff])

    try:
        mahalanobis_distance = np.dot(np.dot(diff.T, np.linalg.inv(cov)), diff)
    except:
        cov += np.eye(cov.shape[0]) * 1e-5  # Add a small constant to the diagonal
        mahalanobis_distance = np.dot(np.dot(diff.T, np.linalg.inv(cov)), diff)

    return mahalanobis_distance

### Functions for reading data
# atc
def read_human_traj_data_by_person_id(human_traj_file, person_id):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns = ["time", "person_id", "x", "y", "z", "velocity", "motion_angle", "facing_angle"]
    data = millimeter_to_meter(data, ["x", "y", "z", "velocity"])
    human_traj_data = data.loc[data['person_id'] == person_id]
    human_traj_array = human_traj_data[["time", "x", "y", "velocity", "motion_angle"]].to_numpy()

    return human_traj_array


# atc
def read_human_traj_data(human_traj_file):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns = ["time", "person_id", "x", "y", "velocity", "motion_angle"]

    return data


# sdd, role, tiago
def read_role_sdd_human_traj_data_withoutheader(human_traj_file):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns =["time", "person_id", "x", "y", "velocity", "motion_angle", "role", "scene_name"]
    data = data[["time", "person_id", "x", "y", "velocity", "motion_angle"]]

    return data

def read_role_sdd_human_traj_data_withheader(human_traj_file):
    data = pd.read_csv(human_traj_file)
    data = data[["time", "person_id", "x", "y", "velocity", "motion_angle"]]

    return data

def read_role_sdd_human_traj_data_v2(human_traj_file):
    data = pd.read_csv(human_traj_file)
    data = data[["time", "ag_id", "x", "y", "speed", "theta_delta"]]
    data.rename(columns={'ag_id': 'person_id'}, inplace=True)
    data.rename(columns={'speed': 'velocity'}, inplace=True)
    data.rename(columns={'theta_delta': 'motion_angle'}, inplace=True)

    return data

# edin
# Because pixel-2-meter is also done when generating the dataset for prediction. So don't need to change here.
def read_edin_human_traj_data_by_person_id(human_traj_file, person_id):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns = ["time", "person_id", "x", "y", "velocity", "motion_angle"]
    # data = pixel_to_meter(data, ["x", "y"])
    human_traj_data = data.loc[data['person_id'] == person_id]
    human_traj_array = human_traj_data[["time", "x", "y", "velocity", "motion_angle"]].to_numpy()

    return human_traj_array
# edin
def read_edin_human_traj_data(human_traj_file):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns = ["time", "person_id", "x", "y", "velocity", "motion_angle"]

    return data


# standford drone
def read_drone_human_traj_data_by_person_id(human_traj_file, person_id):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns = ["time", "person_id", "x", "y", "velocity", "motion_angle"]
    human_traj_data = data.loc[data['person_id'] == person_id]
    human_traj_array = human_traj_data[["time", "x", "y", "velocity", "motion_angle"]].to_numpy()

    return human_traj_array

# standford drone
def read_drone_human_traj_data(human_traj_file):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns = ["time", "person_id", "x", "y", "velocity", "motion_angle"]
    return data

def read_tiago_magni_human_traj_data(human_traj_file):
    data = pd.read_csv(human_traj_file, header=None)
    data.columns = ["time", "person_id", "x", "y", "velocity", "motion_angle"]
    return data

def read_tiago_magni_human_traj_data_v2(human_traj_file):
    data = pd.read_csv(human_traj_file)
    data = data[["time", "ag_id", "x", "y", "speed", "theta_delta"]]
    data.rename(columns={'ag_id': 'person_id'}, inplace=True)
    data.rename(columns={'speed': 'velocity'}, inplace=True)
    data.rename(columns={'theta_delta': 'motion_angle'}, inplace=True)

    return data

def read_cliff_map_data(cliff_map_file):
    data = pd.read_csv(cliff_map_file, header=None)
    data.columns = ["x", "y", "motion_angle", "velocity",
                    "cov1", "cov2", "cov3", "cov4", "weight",
                    "observation_ratio", "motion_ratio"]

    return data.to_numpy()

def read_MoD_data_velocity_mapf(datafile):    
    MoD = pd.read_csv(datafile, header=None)
    MoD.columns = ["x", "y", "velocity", "motion_angle", "cov4", "cov2", "cov3", "cov1", "weight", "motion_ratio"]
    MoD = MoD[["x", "y", "motion_angle", "velocity", "cov1", "cov2", "cov3", "cov4", "weight", "motion_ratio"]]
    MoD['weight'] = MoD.groupby(['x', 'y'])['weight'].transform(lambda x: x / x.sum())
    MoD['motion_angle'] = np.mod(MoD['motion_angle'], 2 * np.pi)

    return MoD.to_numpy()


def read_MoD_data_motionangle_magni(datafile):    
    MoD = pd.read_csv(datafile, header=None)
    MoD.columns = ["x", "y", "motion_angle", "velocity",
                    "cov1", "cov2", "cov3", "cov4", "weight", "motion_ratio"]
    
    MoD['weight'] = MoD.groupby(['x', 'y'])['weight'].transform(lambda x: x / x.sum()) 
    MoD['motion_angle'] = np.mod(MoD['motion_angle'], 2 * np.pi)

    # MoD['x'] = MoD['x'].apply(round_to_nearest_half)
    # MoD['y'] = MoD['y'].apply(round_to_nearest_half)

    return MoD.to_numpy()


def read_MoD_data_decay_version_magni(datafile):
    MoD = pd.read_csv(datafile, header=None)
    MoD.columns = ["x", "y", "velocity", "motion_angle", "cov4", "cov2", "cov3", "cov1", "weight", "motion_ratio", "decay_rate"]
    MoD = MoD[["x", "y", "motion_angle", "velocity", "cov1", "cov2", "cov3", "cov4", "weight", "motion_ratio"]]
    MoD['weight'] = MoD.groupby(['x', 'y'])['weight'].transform(lambda x: x / x.sum())
    MoD['motion_angle'] = np.mod(MoD['motion_angle'], 2 * np.pi)
    
    filter_condition = (MoD['cov1'] != 0) | (MoD['cov2'] != 0) | (MoD['cov3'] != 0) | (MoD['cov4'] != 0)
    MoD = MoD[filter_condition]
    
    MoD["x"] = MoD["x"].astype(int)
    MoD["y"] = MoD["y"].astype(int)
    
    
    # if cov1 smaller than 0.03, set to 0.03
    # MoD.loc[MoD['cov1'] < 0.03, 'cov1'] = 0.03

    # MoD.to_csv("test1111.csv", index=False)
    
    return MoD.to_numpy()


def read_cliff_map_data_online(cliff_map_file):
    data = pd.read_csv(cliff_map_file, header=None)
    data.columns = ["x", "y", "velocity", "motion_angle",
                    "cov4", "cov2", "cov3", "cov1", "weight",
                    "motion_ratio", "decay_rate"]
    data = data[["x", "y", "motion_angle", "velocity", "cov1", "cov2", "cov3", "cov4", "weight", "motion_ratio"]]
    data['motion_angle'] = np.mod(data['motion_angle'], 2 * np.pi)
    data['weight'] = data.groupby(['x', 'y'])['weight'].transform(lambda x: x / x.sum())
    
    return data.to_numpy()

def read_cliff_map_data_online_online_modal(cliff_map_file):
    data = pd.read_csv(cliff_map_file, header=None)
    data.columns = ["x", "y", "velocity", "motion_angle",
                    "cov4", "cov2", "cov3", "cov1", "weight",
                    "motion_ratio", "decay_rate"]
    data = data[["x", "y", "motion_angle", "velocity", "cov1", "cov2", "cov3", "cov4", "weight", "motion_ratio"]]
    data['motion_angle'] = np.mod(data['motion_angle'], 2 * np.pi)
    data['weight'] = data.groupby(['x', 'y'])['weight'].transform(lambda x: x / x.sum())
    
    return data.to_numpy()


def read_cliff_map_data_and_crop(cliff_map_file):
    data = pd.read_csv(cliff_map_file, header=None)
    data.columns = ["x", "y", "motion_angle", "velocity",
                    "cov1", "cov2", "cov3", "cov4", "weight",
                    "motion_ratio", "observation_ratio"]

    x_min, x_max, y_min, y_max = -25, 0, -10, 15

    # Filter the dataframe based on the conditions
    filtered_df = data[(data['x'] >= x_min) & (data['x'] <= x_max) &
                    (data['y'] >= y_min) & (data['y'] <= y_max)]

    return filtered_df.to_numpy()


# the cliff-map still needs the pixel to meter. Because we train cliff-map with pixels, not in meters of x and y.
def read_edin_cliff_map_data(cliff_map_file):
    data = pd.read_csv(cliff_map_file, header=None)
    data.columns = ["x", "y", "motion_angle", "velocity",
                    "cov1", "cov2", "cov3", "cov4", "weight",
                    "motion_ratio"]
    # data = pixel_to_meter(data, ["x", "y"])
    data['motion_angle'] = np.mod(data['motion_angle'], 2 * np.pi)
    data['weight'] = data.groupby(['x', 'y'])['weight'].transform(lambda x: x / x.sum())
    return data.to_numpy()

def read_edin_cliff_map_data_v2(cliff_map_file):
    data = pd.read_csv(cliff_map_file, header=None)
    data.columns = ["x", "y", "motion_angle", "velocity",
                    "cov1", "cov2", "cov3", "cov4", "weight", "obs_ratio",
                    "motion_ratio"]
    # data = pixel_to_meter(data, ["x", "y"])
    data['motion_angle'] = np.mod(data['motion_angle'], 2 * np.pi)
    data['weight'] = data.groupby(['x', 'y'])['weight'].transform(lambda x: x / x.sum())
    return data.to_numpy()

# 1.574,6.093,5.18051,0.32709,0.13034,0.00236,0.00236,0.04797,0.49855,0.02364

def read_stef_full_map_data(stef_map_file):
    data = pd.read_csv(stef_map_file, header=None)
    data.columns = ["x", "y", "theta_1", "theta_2", "theta_3", "theta_4", "theta_5", "theta_6", "theta_7", "theta_8"]
    return data.to_numpy()

def read_edin_stef_full_map_data(stef_map_file):
    data = pd.read_csv(stef_map_file, header=None)
    data.columns = ["x", "y", "theta_1", "theta_2", "theta_3", "theta_4", "theta_5", "theta_6", "theta_7", "theta_8"]
    data = pixel_to_meter(data, ["x", "y"])
    return data.to_numpy()

def read_stef_uni_map_data(stef_map_file):
    data = pd.read_csv(stef_map_file, header=None)
    data.columns = ["x", "y", "theta"]
    return data.to_numpy()

### Functions for reading maps

def read_pgm(pgmf):
    with open(pgmf) as file:
        pgm_header = []
        for i in range(3):
            pgm_header.append(file.readline())
        
        (width, height) = [int(i) for i in pgm_header[2].split()]
        matrix = []
        for y in range(height):
            row = []
            for y in range(width):
                row.append(ord(file.read(1)))
            matrix.append(row)
        return pgm_header, matrix

def check_if_in_occupied_area(image_array, new_position):
    # Map is 168m * 72m, (0,0) is the center. Pgm is 2800 * 1200 pixel
    # new_position = np.array([next_position_x, next_position_y])
    x = new_position[0]
    y = new_position[1]
    # pixel_x = round((x + 45) * 1900 / 95 + 950)
    pixel_x = round((x + 60) * 2800 / 140)
    pixel_y = round((y + 40) * 1200 / 60)
    grey_value = image_array[1200 - pixel_y][pixel_x]
    if grey_value == 127:
        return False
    return True

def read_atc_map():
    # map1 is precise, map4 is larger
    _, raw_image_data = read_pgm("atc-map/map4.pgm")
    image_array = np.array(raw_image_data)
    return image_array

def save_data_list(data_list, file_name):
    with open(file_name, "w") as f:
        f.write(json.dumps(data_list))

def read_data_list(file_name):
    with open(file_name, "r") as f:
        data_list = json.loads(f.read())
    
    return data_list

def _circfuncs_common(samples, high, low):
    # Ensure samples are array-like and size is not zero
    if samples.size == 0:
        return np.nan, np.asarray(np.nan), np.asarray(np.nan), None

    # Recast samples as radians that range between 0 and 2 pi and calculate
    # the sine and cosine
    sin_samp = np.sin((samples - low)*2.* np.pi / (high - low))
    cos_samp = np.cos((samples - low)*2.* np.pi / (high - low))

    return samples, sin_samp, cos_samp

def circmean(samples, weights, high=2*np.pi, low=0):
    samples = np.asarray(samples)
    weights = np.asarray(weights)
    samples, sin_samp, cos_samp = _circfuncs_common(samples, high, low)
    sin_sum = sum(sin_samp * weights)
    cos_sum = sum(cos_samp * weights)
    res = np.arctan2(sin_sum, cos_sum)
    res = res*(high - low)/2.0/np.pi + low
    return wrapTo2pi(res)

def circdiff(circular_1, circular_2):
    res = np.arctan2(np.sin(circular_1-circular_2), np.cos(circular_1-circular_2))
    return abs(res)

# atc -pi,pi
# cliff 0, 2pi

def wrapTo2pi(circular_value):
    return np.round(np.mod(circular_value,2*np.pi), 3)

## map a theta value from -pi to pi to 0 to 2pi
def minuspiTo2pi(theta):
    if theta < 0:
        return theta + 2 * math.pi
    else:
        return theta
    
    
# LT_map_data = utils.read_LT_histogram_data(LT_histogram_file)
def read_LT_histogram_data(LT_histogram_file):
    mat_data = loadmat(LT_histogram_file)

    centers = mat_data['clustered_Laminar_flow'][0][0][0]
    idx = mat_data['clustered_Laminar_flow'][0][0][1]
    histogram = mat_data['clustered_Laminar_flow'][0][0][2]
    
    LT_histogram_data = {
        "centers": centers,
        "idx": idx,
        "histogram": histogram
    }

    return LT_histogram_data