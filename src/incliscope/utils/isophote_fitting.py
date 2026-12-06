import sys
import os
from skimage import io
from photutils.isophote import Ellipse, EllipseGeometry, IsophoteList
from photutils.morphology import data_properties
from photutils.aperture import EllipticalAperture
import warnings
from incliscope.sim.geometry import find_half_light_radius
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse as MPEllipse
from incliscope.stats.uncertainty import get_normal_dist


class EllipsoidFitter:
    """
    Abstract super class to have some routines predefined
    """
    def __init__(self, input_path=None, output_path=None):
        self.input_path = input_path
        self.output_path = output_path
        self.result = {
            'entries': {},
            'failed_fits': 0
        }

    def fit(self, img):
        raise NotImplementedError("Implemented in Subclass")

    def sample_inclination(self, inclinations):
        raise NotImplementedError("Implemented in Subclass")

    @staticmethod
    def visualize(geometry, ax=None, output_path=None):
        raise NotImplementedError("Implemented in Subclass")

    def run(self):
        if self.input_path is None:
            print("Input path not provided. Loop run not possible.")
            return
        for file_name in os.listdir(datapath):
            if file_name.endswith('jpg'):
                image_path = os.path.join(datapath, file_name)
                img = io.imread(image_path, as_gray=True).astype(float)
                geometry = self.fit(img)
                if len(geometry) > 0:
                    save_path = None
                    if self.output_path is not None:
                        save_path = os.path.join(self.output_path, file_name)
                    self.visualize(geometry, output_path=save_path)



class PhotutilsFitter(EllipsoidFitter):
    """
    A fitting class based on the photutils Isophote fitting
    :author: Fenja Schweder
    """
    def __init__(self, input_path, output_path, max_iterations=100):
        super().__init__(input_path, output_path)

        self.max_iterations = max_iterations
        self.result['method'] = 'photutils'

    def fit(self, img):
        img_width = img.shape[1]
        min_sma = 1.5 * find_half_light_radius(img, int(img_width/2), int(img_width/2))
        max_sma = min_sma + 10 # int(img_width/2)

        # Calculate initial properties and create initial ellipse
        theta = 0.0
        try:
            mask = img < 5.
            cat = data_properties(img, mask=mask)
            c = (cat.xcentroid, cat.ycentroid)
            r = 1.
            a = cat.semimajor_sigma.value * r
            b = cat.semiminor_sigma.value * r
            geometry = EllipseGeometry(x0=c[0], y0=c[1], sma=a, eps=(1.-(b/a)), pa=theta, fix_pa=True)
        except:
            geometry = EllipseGeometry(x0=int(img_width/2), y0=int(img_width/2), sma=min_sma, eps=0.0, pa=theta, fix_pa=True)
            img *= 255.
        ellipse = Ellipse(img, geometry)

        # Fit Isophotes
        isolist = IsophoteList([])
        smas = np.arange(min_sma, max_sma)
        for sma in smas:
            #sample = EllipseSample(img, sma)
            #fitter =   EllipseFitter(sample)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter(action='ignore')
                    i = ellipse.fit_isophote(sma, maxit=self.max_iterations, isophote_list=isolist, fflag=0.9)
            except OverflowError:
                # No fit possible. Just continue.
                print("No fit was possible for sma={0} (likely to numerical issues...)".format(sma))
                continue
        if len(isolist) > 0:
            best_iso = isolist[np.argmin(isolist.rms)]
            sma = best_iso.sma
            smi = best_iso.sma * (1. - best_iso.eps)
            alphas = np.linspace(0., min(0.4, (smi/sma)))
            inclinations_deg = np.arccos(np.sqrt(((smi/sma)**2 - alphas**2) / (1. - alphas**2)))  * 180./np.pi
            i_mean, i_std = self.sample_inclination(inclinations_deg)

            return {
                "inclinations_deg": inclinations_deg,
                'inclination_mu': i_mean,
                'inclination_sigma': i_std,
                "image": img,
                'best_isophote': best_iso,
                'isophotes': isolist
            }

        else:
            print("Fit was unsuccessful. No suitable ellipse was found")
            return {}


    def sample_inclination(self, inclinations):
        if not self.fit_successful:
            raise ValueError("No successful fit was obtained for this image.")
        i_mean, i_std, _ = get_normal_dist(inclinations)
        i_std = np.maximum(i_std, 1e-4)
        return i_mean, i_std

    @staticmethod
    def visualize(geometry, ax=None, output_path=None):
        show = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.axis('off')
            show = True
        ax.imshow(geometry['image'], cmap='Grays')
        aperture = EllipticalAperture((geometry['best_iso'].x0, geometry['best_iso']),
                                      geometry['sma'], geometry['smi'], geometry['best_iso'].pa)
        aperture.plot(ax, color='red')
        ax.set_title(f"Inclination: {geometry['inclination_mu']:.1f}°\n"
                     f"Standard Deviation: {geometry['inclination_sigma']:.1f}°\n"
                     f"PA: {np.degrees(geometry['pa_rad']):.1f}°")
        if output_path is not None:
            plt.savefig(output_path)
        if show:
            plt.show()


class GradientFitter(EllipsoidFitter):
    """
    A more lightweight fitting routine using the gradient of the intensity to estimate where the galaxy is bounded
    :author: Sebastian T. Gomez, Fenja Schweder
    """
    def __init__(self, input_path=None, output_path=None):
        super().__init__(input_path, output_path)
        self.result['method'] = 'gradient'

    def fit(self, img):
        # 1. Load image and ensure it's a float for math

        # 2. Background Subtraction
        # Moments are very sensitive to background noise.
        # We subtract the median to ensure the "sky" in small steps to receive a variety of images
        bgs = np.linspace(0.9, 1., 16) * np.median(img)
        #bgs = np.repeat(np.median(img), 16)
        bgs = bgs.repeat(img.shape[0] * img.shape[1]).reshape((len(bgs), img.shape[0], img.shape[1]))
        imgs = np.repeat(np.expand_dims(img, axis=0), len(bgs), axis=0)

        #img -= np.median(img)
        imgs -= bgs
        imgs[imgs < 0] = 0  # Clip negative values

        # 3. Create coordinate grids
        y, x = np.indices(img.shape)

        # 4. Calculate 0th and 1st moments (Total flux and Centroid)
        m00 = np.sum(imgs, axis=(1,2))
        m10 = np.sum(x * imgs, axis=(1,2))
        m01 = np.sum(y * imgs, axis=(1,2))
        x_c = m10 / m00
        y_c = m01 / m00

        x = np.repeat(np.expand_dims(x, axis=0), len(bgs), axis=0)
        y = np.repeat(np.expand_dims(y, axis=0), len(bgs), axis=0)
        x_c = x_c.repeat(img.shape[0] * img.shape[1]).reshape((len(bgs), img.shape[0], img.shape[1]))
        y_c = y_c.repeat(img.shape[0] * img.shape[1]).reshape((len(bgs), img.shape[0], img.shape[1]))

        # 5. Calculate 2nd order central moments (Variance)
        mu20 = np.sum((x - x_c)**2 * imgs, axis=(1,2)) / m00
        mu02 = np.sum((y - y_c)**2 * imgs, axis=(1,2)) / m00
        mu11 = np.sum((x - x_c) * (y - y_c) * imgs, axis=(1,2)) / m00

        # 6. Calculate Eigenvalues of the covariance matrix
        # These represent the squared lengths of the axes (a^2 and b^2)
        term1 = (mu20 + mu02) / 2
        term2 = np.sqrt(((mu20 - mu02) / 2)**2 + mu11**2)

        l1 = term1 + term2  # Major axis variance
        l2 = term1 - term2  # Minor axis variance

        a = 2 * np.sqrt(l1) # Major axis length (sigma scale)
        b = 2 * np.sqrt(l2) # Minor axis length (sigma scale)

        # 7. Position Angle and Inclination
        pa_rad = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)

        axis_ratio = b / a
        q0 = np.linspace(0.1, 0.4, num=16)
        axis_ratio = np.repeat(axis_ratio, q0.shape[0])
        q0 = np.tile(q0, len(bgs))
        cos_i_sq = (axis_ratio**2 - q0**2) / (1 - q0**2)
        # Clip values to [0, 1] to handle edge-on/face-on edge cases
        inclinations_deg = np.degrees(np.arccos(np.sqrt(np.clip(cos_i_sq, 0, 1))))

        # 8. Sample Inclination
        i_mean, i_std, _ = get_normal_dist(inclinations_deg)
        i_std = np.maximum(i_std, 1e-4)

        return {
            "inclinations_deg": inclinations_deg,
            'inclination_mu': i_mean,
            'inclination_sigma': i_std,
            "pa_rad": np.mean(pa_rad),
            "major_axis": np.mean(a),
            "minor_axis": np.mean(b),
            "centroid": (np.mean(x_c), np.mean(y_c)),
            "image": imgs[-1]
        }

    # --- Visualization ---
    @staticmethod
    def visualize(geometry, ax=None, output_path=None):
        show = False
        if ax is None:
            print("Create Image")
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.axis('off')
            show = True
        ax.imshow(geometry['image'], cmap='Grays', origin='upper')

        x_c, y_c = geometry['centroid']
        el = MPEllipse(xy=(x_c, y_c), width=geometry['major_axis']*2,
                       height=geometry['minor_axis']*2,
                       angle=np.degrees(geometry['pa_rad']),
                       edgecolor='red', facecolor='none', lw=2, linestyle='--')

        ax.add_artist(el)
        ax.set_title(f"Inclination: {geometry['inclination_mu']:.1f}°\n"
                     f"Standard Deviation: {geometry['inclination_sigma']:.1f}°\n"
                     f"PA: {np.degrees(geometry['pa_rad']):.1f}°", y=-0.01)
        if output_path is not None:
            plt.savefig(output_path)
        if show:
            plt.show()

# Example usage:
# res = estimate_geometry_weighted('galaxy_image.png')
# visualize_results(res)


if __name__ == '__main__':
    datapath = sys.argv[1]
    #save_path = sys.argv[2]
    fitter = GradientFitter(datapath)
    fitter.run()




