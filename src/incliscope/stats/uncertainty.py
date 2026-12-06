import incliscope.sim.geometry as geo
import numpy as np
from scipy.stats import shapiro
import sys
from tqdm import tqdm
import os
import pickle
from incliscope.utils.visualization import make_histogram


def rotation_errors(pc, sample_rate):
    inc = geo.get_inclination(pc, sample_rate)
    #print("Base Inclination:", inc)
    errs = []
    for i in range(360):
        pc = geo.rotate_pointcloud(pc, -1., 'pitch')
        inc = (inc + 1) % 360

        measured_inc = geo.get_inclination(pc, sample_rate)
        if measured_inc < 0:
            measured_inc += 360
        #if (i+1) % 90 == 0:
        #    print("Inclination + 1:", inc)
        #    print("Measured:", inc)
        err_0 = (measured_inc - inc)
        err_360 = (measured_inc - (360. - inc))
        if abs(err_0) < abs(err_360):
            errs.append(err_0)
        else:
            errs.append(err_360)
    return np.array(errs), inc


def bootstrap(pc, sample_rate, no_straps):
    inclinations = [geo.get_inclination(pc, sample_rate) for i in range(no_straps)]
    return np.array(inclinations)


def get_normal_dist(inclinations):
    mean = np.sum(inclinations) / len(inclinations)
    inclinations = np.where(np.abs(inclinations - mean) > 180, inclinations + 360, inclinations)
    inclinations = inclinations[np.where(inclinations - mean < 180)]
    mean = np.sum(inclinations) / len(inclinations)
    std = np.sqrt(np.sum((inclinations - mean) ** 2) / len(inclinations))
    return mean, std, inclinations


def sample_inclination(pc, sample_rate, no_samples=1024):
    straps = bootstrap(pc, sample_rate, no_samples)
    mean, std, _ = get_normal_dist(straps)
    return mean, std


def shapiro_test(pc, id_str, sample_rate, save_path, no_samples=1024, plot=False, ):
    incs = bootstrap(pc, sample_rate, no_samples)
    stat, p_value = shapiro(incs)
    mean, std, inclinations = get_normal_dist(incs)
    if plot:
        make_histogram(inclinations, mean, std, id_str + "(s = {0:.2f}, p = {1:.2f})".format(stat, p_value), save_path=save_path)
    return stat, p_value, mean, std


if __name__ == '__main__':
    data_path = sys.argv[1]
    save_path = sys.argv[2]
    stats = []
    p_values = []
    mus = []
    sigmas = []
    for file_name in tqdm(os.listdir(data_path)):
        if file_name.endswith('pkl'):
            name = file_name.split('.')[0]
            # Point Cloud Data
            with open(os.path.join(data_path, file_name), 'rb') as pfile:
                datapoint = pickle.load(pfile)
                s, p, mu, sigma = shapiro_test(datapoint, name, 0.7, save_path, no_samples=1024, plot=False)
                stats.append(s)
                p_values.append(p)
                mus.append(mu)
                sigmas.append(sigma)
    stats = np.array(stats)
    p_values = np.array(p_values)
    mus = np.array(mus)
    sigmas = np.array(sigmas)
    print("Average stat value of shapiro test:", np.mean(stats))
    print("Average p value of shapiro test:", np.mean(p_values))
    print("Average mu", np.mean(mus))
    print("Average Sigma", np.mean(sigmas))
    #make_histogram(mus, plot_title="Distribution of Inclination angles", save_path=SAVE_PATH)
    #make_histogram(sigmas, plot_title="Distribution of Standard Deviations", save_path=SAVE_PATH)
