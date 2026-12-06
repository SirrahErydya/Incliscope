from pathlib import Path

from torchvision import transforms
import numpy as np
import pickle
import random
import incliscope.sim.geometry as geo
import incliscope.utils.visualization as u
import incliscope.stats.uncertainty as uncert
from incliscope.data.inclination_dataset import InclinationDataset
import warnings


class RawIllustrisDataset(InclinationDataset):
    """
    A dataset generated on the fly from Illustris TNG to learn a distribution of likely inclinations for galaxy images
    """
    def __init__(self, data_path, img_size=128, smoothing=0.0, num_augmentations=32, roll=True, yawn=False,
                 sample_rate=0.7, limit=np.inf, particle_threshhold=1000, cache_path="/cached"):
        warnings.warn("You are not supposed to generate training data on the fly anymore. Please use the generate_incliscope_data script and PresavedIllustrisDataset instead.", DeprecationWarning)
        self.smoothing = smoothing
        self.num_augmentations = num_augmentations
        self.roll = roll
        self.yawn = yawn
        self.sample_rate = sample_rate
        self.particle_threshold = particle_threshhold
        self.cache = cache_path is not None

        if self.cache:
            self.cache_path = Path(data_path + cache_path)
            self.cache_path.mkdir(parents=True, exist_ok=True)

        super().__init__(data_path, 'pkl', img_size=img_size, limit=limit)

        if self.cache:
            with open(self.cache_path / Path('data_info.pkl'), 'wb') as info:
                pickle.dump(self.data_info, info)

    def add_data(self, pc, id_str, inclination, std):
        self.identifiers.append(id_str)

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

        # Add image
        #image = iapi.create_image(pc, field="GFM_StellarPhotometrics", operation='sum', fov='scaled', image_depth=1,
        #                          image_scale='log', image_size=self.img_size, smoothing=self.smoothing,)
        bands = [u.IllustrisPhotometricBands.i, u.IllustrisPhotometricBands.r, u.IllustrisPhotometricBands.g]
        #image = u.make_rgb_image(pc, self.img_size, bands, smoothing=self.smoothing, s=0.02, Q=8.)
        image = u.make_rgb_image_custom(pc, self.img_size, bands, smoothing=self.smoothing, Q=6.)
        if self.cache:
            file_name = self.cache_path / Path(id_str + '.jpg')
            image.save(file_name)
        self.data[id_str] = transforms.ToTensor()(image)

    def prepare_data(self, pc, id_str):
        num_particles = pc["Coordinates"].shape[0]
        if num_particles < self.particle_threshold:
            return False
        pc_front = geo.align_with_y(pc)
        #pc_front = pc
        mean, std = uncert.sample_inclination(pc_front, sample_rate=self.sample_rate)
        #print("Mean:", mean)
        #if mean > 180.:
        #    mean -= 180

        # Add base case
        id_string = str(id_str + '_' + str(0))
        self.add_data(pc_front, id_string, mean, std)

        # Augment
        if self.num_augmentations > 0:
            face_on = geo.rotate_pointcloud(pc_front, mean, axis='pitch')

            #inc = geo.get_inclination(face_on, plot=True)
            #print(np.abs(inc))

            for i in range(self.num_augmentations):
                # Rotate the Face-on galaxy about a random angle to create more diversity
                gal = face_on
                if self.roll:
                    gal = geo.rotate_pointcloud(gal, random.uniform(0, 90.), axis='roll')
                if self.yawn:
                    gal = geo.rotate_pointcloud(gal, random.uniform(0, 90.), axis='yawn')

                angle = random.uniform(0., 90.)
                augmented = geo.rotate_pointcloud(gal, -angle, axis='pitch')

                #inc = geo.get_inclination(augmented, plot=True)
                #print(np.abs(inc))

                # Add augmented galaxy to the data set
                id_string = str(id_str + '_' + str(i+1))
                self.add_data(augmented, id_string, angle, std)
        return True


class PresavedIllustrisDataset(InclinationDataset):
    """
    Saves image-inclination-tuples on the disk and reads them out instead of generating them on the fly
    """
    def __init__(self, data_path, img_size=128, limit=np.inf):
        super().__init__(data_path, 'jpg', img_size, limit)


# Unit Test
if __name__ == "__main__":
    #dataset = RawIllustrisDataset(data_path='/home/fenja/DATA/IncliscopeData/stars/spirals/training', img_size=128,
    #                              num_augmentations=4, roll=False, smoothing=0.3, cache_path=None, limit=5)
    dataset = PresavedIllustrisDataset(data_path='/urz/gpuscratch/ain/fenja/DATA/Incliscope/validation/presaved')
    for i in range(25):
        id_str, img, inc, std = dataset.__getitem__(i)
        print("Inclination Mean", inc)
        #print("Ground Truth", gt)
        print("inclination Stddev", std)
        u.plot_grid(img, ("{0}: {1:.2f} +- {2:.2f}".format(id_str, inc, std)))
