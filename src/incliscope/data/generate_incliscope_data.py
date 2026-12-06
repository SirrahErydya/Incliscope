from pathlib import Path
import pickle
import tqdm
import os
import incliscope.utils.visualization as u
import incliscope.sim.geometry as geo
import incliscope.stats.uncertainty as uncert
import random
import numpy as np
import argparse
from PIL import Image, ImageFilter


class RawIllustrisDataset:
    """
    A Class to generate Incliscope training data from raw point cloud files
    """
    def __init__(self, data_path, save_path, img_size=128, smoothing=0.0, num_augmentations=32, roll=True, yawn=False,
                 sample_rate=0.7, particle_threshhold=1000, aperture=30.0):
        self.data_path = data_path
        self.img_size = img_size
        self.smoothing = smoothing
        self.num_augmentations = num_augmentations
        self.roll = roll
        self.yawn = yawn
        self.sample_rate = sample_rate
        self.particle_threshold = particle_threshhold

        self.save_path = Path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)

        self.data_info = {}
        self.aperture = aperture

    def generate_incliscope_data(self):
        # Load and prepare the data points
        for file_name in tqdm.tqdm(os.listdir(self.data_path)):
            if file_name.endswith('pkl'):
                name = file_name.split('.')[0]
                with open(os.path.join(self.data_path, file_name), 'rb') as pfile:
                    datapoint = pickle.load(pfile)
                    self.prepare_data(datapoint, name)

        with open(self.save_path / Path('data_info.pkl'), 'wb') as info:
            pickle.dump(self.data_info, info)

    def save_data(self, pc, id_str, inclination, std, krizh=False):
        # Add Meta Info
        if inclination > 180.:
            inclination -= 360.

        # Todo: This is rather shady. Do we have a nicer way dealing with this?
        grp_id, subhalo_id, component, aug_nr = id_str.split('_')

        self.data_info[id_str] = {
            'grp_id': grp_id,
            'subhalo_id': subhalo_id,
            'component': component,
            'augmentation_nr' : aug_nr,
            'inclination' : inclination,
            'stddev' : std
        }

        # Save imageDisk
        bands = [u.IllustrisPhotometricBands.i, u.IllustrisPhotometricBands.r, u.IllustrisPhotometricBands.g]
        image, pixel_scale = u.make_rgb_image_custom(pc, self.img_size, bands, Q=6.)
        if krizh:
            image = self.krizhevsky_transformation(image)
        pil_image = Image.fromarray((image * 255).astype('uint8'), mode='RGB')

        if self.smoothing > 0:
            pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=self.smoothing / pixel_scale))
        file_name = self.save_path / Path(id_str + '.jpg')
        pil_image.save(file_name)

    def prepare_data(self, pc, id_str):
        num_particles = pc["Coordinates"].shape[0]
        pc["DiskRadius"] = self.aperture
        if num_particles < self.particle_threshold:
            return False
        pc_front = geo.align_with_y(pc)
        mean, std = uncert.sample_inclination(pc_front, sample_rate=self.sample_rate)

        # Save base case
        id_string = str(id_str + '_' + str(0))
        self.save_data(pc_front, id_string, mean, std)

        # Augment
        if self.num_augmentations > 0:
            face_on = geo.rotate_pointcloud(pc_front, mean, axis='pitch')

            #inc = geo.get_inclination(face_on, plot=True)
            #print(np.abs(inc))

            for i in range(self.num_augmentations):
                # Rotate the Face-on galaxy about a random angle to create more diversity
                gal = face_on
                if self.roll:
                    gal = geo.rotate_pointcloud(gal, random.uniform(0, 360.), axis='roll')
                if self.yawn:
                    gal = geo.rotate_pointcloud(gal, random.uniform(0, 360.), axis='yawn')

                angle = random.uniform(0., 360.)
                augmented = geo.rotate_pointcloud(gal, -angle, axis='pitch')

                # Save augmented galaxy to the data set
                id_string = str(id_str + '_' + str(i+1))
                self.save_data(augmented, id_string, angle, std, krizh=True)
        return True

    def krizhevsky_transformation(self, img):
        augmented = img.reshape(-1, 3)

        cov = np.cov(augmented.T)
        eigenvals, eigenvecs = np.linalg.eigh(cov)
        pca = np.sqrt(eigenvals) * eigenvecs
        noise = (np.random.normal(0.0, 0.5, size=3) * pca).sum(axis=1)

        augmented[:, 0] += noise[0]
        augmented[:, 1] += noise[1]
        augmented[:, 2] += noise[2]

        augmented = np.clip(augmented, 0, 1)
        augmented = augmented.reshape(self.img_size, self.img_size, 3)

        return augmented


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Generate Training-ready Illustris Data",
        description="Read in Pickle Files from Illustris TNG and create Images with Inclination distributions.",
    )
    parser.add_argument('data_path', type=str, help="Path to the pickle files")
    parser.add_argument('save_path', type=str, help="Path to save the training data")
    parser.add_argument('num_augmentations', type=int, help="Number of Augmentations")
    parser.add_argument('--aperture', type=float, help="To which radius the particles should be considered for calculating the inclination.", default=30.0)

    args = parser.parse_args()

    data = RawIllustrisDataset(args.data_path,
                               args.save_path,
                               img_size=128,
                               smoothing=0.3,
                               num_augmentations=args.num_augmentations,
                               sample_rate=0.7,
                               particle_threshhold=3000,
                               aperture=args.aperture)
    data.generate_incliscope_data()




