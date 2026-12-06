from matplotlib import pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import weighted

from incliscope.stats import distributions as dists
from incliscope.utils.isophote_fitting import GradientFitter, MPEllipse
import torch
from matplotlib import colors as c
import requests
import json
import enum
from scipy.stats import binned_statistic_2d
from PIL import Image, ImageFilter
import os
from astropy.visualization import make_lupton_rgb, ManualInterval


INCLINET_URL = 'http://edd.ifa.hawaii.edu/inclinet/api/file'


class IllustrisPhotometricBands(enum.Enum):
    U = 0,
    B = 1,
    V = 2,
    K = 3,
    g = 4,
    r = 5,
    i = 6,
    z = 7



def inclinet_check(file_name):
    image = {
        'file': open(file_name, 'rb')
    }
    response = requests.post(INCLINET_URL, files=image).text
    print(response)
    json_response = json.loads(response)
    results = json_response['inclinations']['summary']
    return results['mean'], results['stdev']


def make_histogram(samples, mean=0, std=0, plot_title="", xlabel="Inclination angle",
                   save_path=None, num_bins=0, inset_samples=None):
    plt.rcParams.update({'font.size': 20})
    if num_bins == 0:
        # Find appropriate number of bins
        q25, q75 = np.percentile(samples, [25, 75])
        bin_width = 2 * (q75 - q25) * len(samples) ** (-1 / 3)
        bins = round((samples.max() - samples.min()) / bin_width)
    else:
        bins = num_bins

    fig, ax = plt.subplots(figsize=(10,10))

    if isinstance(samples, list):
        min_x = np.inf
        max_x = -np.inf
        for sample_set, label, color in samples:
            _, bins, _ = ax.hist(sample_set, density=True, bins=bins, label=label, lw=1, edgecolor='black', fc=color)
            min_x = np.minimum(min_x, min(sample_set))
            max_x = np.maximum(max_x, max(sample_set))
        ax.legend()
    else:
        ax.hist(samples, density=True, bins=bins, lw=1, edgecolor='black')
        min_x = min(samples)
        max_x = max(samples)

    if inset_samples is not None:
        i_axis = ax.inset_axes([0.25, 0.5, 0.5, 0.5])
        i_axis.hist(inset_samples, density=True, bins=bins, lw=1, edgecolor='black')
        i_axis.set_ylabel("Probability / Bin Width")
        i_axis.set_xlabel(xlabel)


    ax.set_ylabel("Probability / Bin Width")
    ax.set_xlabel(xlabel)
    x = np.linspace(min_x, max_x)
    if std > 0:
        p = 1. / (std * np.sqrt(2 * np.pi)) * np.exp(-0.5*((x - mean)/std)**2)
        plt.plot(x, p, label="$\mu$: {0:.2f}, $\sigma$: {1:.2f}".format(mean, std))
    ax.set_title(plot_title)
    if save_path is not None:
        plt.savefig(os.path.join(save_path, plot_title+'.png'))
    else:
        fig.canvas.draw()
    as_img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    as_img = as_img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return as_img


def plot_loss(loss, nw):
    plt.figure(figsize=(8,8))
    plt.axis("off")
    plt.title("Loss of {0}".format(nw))
    plt.plot(loss)
    plt.show()


def plot_grid(img, target_name):
    plt.figure(figsize=(8,8))
    plt.axis("off")
    plt.title(target_name)
    plt.imshow(np.transpose(img, [1, 2, 0]))
    plt.show()


def plot_pointcloud(galaxy, normal='None', value='Masses', view='front'):
    x = galaxy['Coordinates'][:,0]
    y = galaxy['Coordinates'][:,1]
    z = galaxy['Coordinates'][:,2]
    values = galaxy[value]
    # Make a color map that sets transparancy according to distance
    cmap = plt.cm.viridis
    my_cmap = cmap(np.arange(cmap.N))
    my_cmap[:,-1] = np.logspace(0., 1., cmap.N, endpoint=True)/10.
    my_cmap = c.ListedColormap(my_cmap)

    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(projection='3d')
    if view == 'front':
        ax.view_init(elev=0, azim=0, roll=0, vertical_axis='y')
    elif view == 'edge':
        ax.view_init(elev=0, azim=-90, roll=0, vertical_axis='y')
    #ax.scatter(s_x, s_y, s_z, s=s_masses*1.)
    gas_scatter = ax.scatter(x, y, z, c=values, s=1., cmap=my_cmap)

    ax.set_xlabel('X [kpc]')
    ax.set_ylabel('Y [kpc]')
    ax.set_zlabel('Z [kpc]')

    if normal is not None:
        ax.quiver(0.,0.,0., normal[0], normal[1], normal[2], length=300, color='magenta')

    plt.show()


def lighten_color(color, amount=0.5):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])


def plot_distribution(axis, xs, dist, label, color, linestyle, linewidth, fill=False):
    n = dist.pdf(xs).flatten()
    max_n = np.max(n.numpy())
    axis.set_ylim(0., max_n + 0.01)
    axis.plot(xs.numpy(), n.numpy(), color=color, linestyle=linestyle, linewidth=linewidth,
              label=label)
    if fill:
        axis.fill_between(xs.numpy(), n.numpy(), color='lightgrey')


def plot_results(target, prediction, photometry=None, tensorboard=False):
    plt.rcParams.update({'font.size': 20})
    img, target_name, target_dist= target

    # Ellipse
    if photometry is not None:
        # Photometry image
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(30,10))
        ax2.axis('off')
        photo_params = photometry.photometry
        GradientFitter.visualize(photo_params, ax2)

        # Draw ellipse calibrated to predicted inclination
        sma = photo_params['major_axis']
        q0 = 0.2
        inclination_rad = prediction.weighted_mean.item() * np.pi/180
        smi = sma * np.sqrt((1 - q0**2) * np.cos(inclination_rad)**2 + q0**2)
        x_c, y_c = photo_params['centroid']
        el = MPEllipse(xy=(x_c, y_c), width=sma*2,
                       height=smi*2,
                       angle=0.,
                       edgecolor='blue', facecolor='none', lw=2, linestyle='--')
        ax2.add_artist(el)
    else:
        fig, (ax1, ax3) = plt.subplots(1, 3, figsize=(30,10))
    fig.suptitle(target_name)

    # Target Image
    ax1.axis('off')
    ax1.imshow(np.transpose(img, [1, 2, 0]))


    # Predicted Distribution
    # Shrink current axis by 20%
    #fig.tight_layout()
    box = ax3.get_position()
    ax3.set_position([box.x0, box.y0 + box.height * 0.3, box.width, box.height * 0.7])
    ax3.set(xlim=(-5., 95))
    xs = torch.linspace(-270., 270., 720)
    lw = 3.0

    # Prediction
    pred_label = "DCMDN Prediction: $\mu$: {0:.1f}, $\sigma$: {1:.1f}".format(prediction.weighted_mean.item(), torch.sqrt(prediction.variance).item())
    plot_distribution(ax3, xs, prediction, pred_label, 'blue', 'solid', lw)

    # Target Distribution
    target_label = "Ground Truth: $\mu$: {0:.1f}, $\sigma$: {1:.1f}".format(target_dist.mus.item(), target_dist.sigmas.item())
    plot_distribution(ax3, xs, target_dist, target_label, 'dimgrey', 'solid', lw, fill=True)

    if photometry is not None:
        phot_label = "Benchmark Prediction: $\mu$: {0:.1f}, $\sigma$: {1:.1f}".format(photometry.mus.item(), photometry.sigmas.item())
        plot_distribution(ax3, xs, photometry, phot_label, 'red', 'solid', lw)

    ax3.set_xlabel("Inclination (deg)")
    ax3.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True, ncol=1)

    if not tensorboard:
        plt.show()
    else:
        fig.canvas.draw()

    as_img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    as_img = as_img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return as_img



def show_3d_plot(galaxy, normal=None, value="Masses", title=""):
    x = galaxy['Coordinates'][:,0]
    y = galaxy['Coordinates'][:,1]
    z = galaxy['Coordinates'][:,2]
    values = galaxy[value]
    # Make a color map that sets transparancy according to distance
    cmap = plt.cm.viridis
    my_cmap = cmap(np.arange(cmap.N))
    my_cmap[:,-1] = np.logspace(0., 1., cmap.N, endpoint=True)/10.
    my_cmap = c.ListedColormap(my_cmap)

    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(projection='3d')
    ax.view_init(elev=0, azim=-90, roll=0, vertical_axis='y')
    #ax.scatter(s_x, s_y, s_z, s=s_masses*1.)
    gas_scatter = ax.scatter(x, y, z, c=values, s=1., cmap=my_cmap)

    ax.set_xlabel('X [kpc]')
    ax.set_ylabel('Y [kpc]')
    ax.set_zlabel('Z [kpc]')
    plt.title(title)

    print(normal)
    if normal is not None:
        ax.quiver(0.,0.,0., normal[0], normal[1], normal[2], length=300, color='magenta')

    plt.show()

def make_2d_map(particles, band, image_size,):
    img_x = particles["Coordinates"][:, 0]
    img_y = particles["Coordinates"][:, 1]

    mag = particles["GFM_StellarPhotometrics"][:,band]
    flux = 10**(-0.4*(mag-4.53))
    #flux = 10**(-0.4*(mag)) # This is like they did it in the spherinator repo. Seems to not make a difference...

    # define image resolution and physical extent
    rad = np.linalg.norm(particles["Coordinates"], axis=1)
    max_rad = 1.2 * np.percentile(rad, 99)
    nPixels = [image_size, image_size]
    minMax = [-max_rad, max_rad]  # [kpc], relative to the galaxy center
    pixelScale = 2 * max_rad / float(image_size)

    # add the mass of particles on a grid in the image plane
    image, _, _, _ = binned_statistic_2d(
        img_y,
        img_x,
        flux,
        statistic='sum',
        bins=nPixels,
        range=[minMax, minMax],
    )

    #if np.max(image) > np.min(image):
    #    image = (image - np.min(image)) / (np.max(image) - np.min(image))
    #else:
    #    image = np.zeros_like(image)

    #image = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8), mode="L")
    return image, pixelScale

def make_rgb_image(pc, image_size, bands, smoothing=0., s=5., Q=8.):
    r, pixel_scale = make_2d_map(pc, bands[0].value[0], image_size)
    g, pixel_scale = make_2d_map(pc, bands[1].value[0], image_size)
    b, pixel_scale = make_2d_map(pc, bands[2].value[0], image_size)

    interval = ManualInterval(0., np.sinh(Q)/(s*Q))
    rgb = make_lupton_rgb(r, g, b, interval=interval, stretch=s, Q=Q)

    pil_image = Image.fromarray((rgb).astype('uint8'), mode='RGB')

    if smoothing > 0:
        pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=smoothing / pixel_scale))

    return pil_image

def make_rgb_image_custom(pc, image_size, bands, s=None, Q=8.):
    num_channels = len(bands)
    rgb_image = np.zeros(shape=(image_size, image_size, num_channels))

    for i in range(num_channels):
        channel_img, pixel_scale = make_2d_map(pc, bands[i].value[0], image_size)
        #plt.imshow(channel_img)
        #plt.show()
        rgb_image[:,:,i] = channel_img

    M = np.max(rgb_image)
    m = np.min(rgb_image)

    if s is None:
        s = np.sinh(Q)/((M-m)*Q)

    i = np.mean(rgb_image, axis=2, keepdims=True)
    f = lambda x: np.arcsinh(s * Q * (x - m))/Q
    rgb_image = rgb_image * f(i)/i
    rgb_image = np.nan_to_num(rgb_image, nan=0, posinf=1., neginf=0)
    rgb_image /= np.max(rgb_image)
    rgb_image = np.clip(rgb_image, 0, 1)
    #plt.imshow(rgb_image)
    #plt.show()

    return rgb_image, pixel_scale


def probability_density_heatmap(targets, predictions, plot_title=None):
    plt.rcParams.update({'font.size': 20})
    x = np.linspace(0., 90., 90)
    y = np.linspace(-10., 100., 90)
    x_grid, y_grid = np.meshgrid(x, y)

    pdfs = np.zeros((90, 90))
    for i in range(len(targets)):
        gt = targets[i].mus[0]
        n = predictions[i].pdf(torch.tensor(y))[0]
        idx = int(gt)
        pdfs[idx] = np.add(pdfs[idx], n.cpu().numpy())

    fig = plt.figure(figsize=(10,10))

    #print("PD min", np.min(pdfs))
    #print("PD max", np.max(pdfs))

    # Kai's color map
    colorDict = {'red':   ((0.0, 1.0, 1.0),
                           (0.001, 1.0, 0.9),
                           (0.05, 0.0, 0.0),
                           (0.2, 0.0, 0.0),
                           (0.5, 0.0, 0.0),
                           (0.8, 0.0, 0.0),
                           (1.0, 0.0, 0.0)),
                 'green': ((0.0, 1.0, 1.0),
                           (0.001, 1.0, 0.9),
                           (0.05, 0.0, 0.0),
                           (0.2, 0.0, 0.0),
                           (0.5, 0.33, 1.0),
                           (0.8, 0.66, 0.0),
                           (1.0, 1.0, 1.0)),
                 'blue':  ((0.0, 1.0, 1.0),
                           (0.001, 1.0, 0.9),
                           (0.05, 0.0, 0.0),
                           (0.2, 1.0, 1.0),
                           (0.5, 1.0, 1.0),
                           (0.8, 1.0, 1.0),
                           (1.0, 1.0, 1.0))}
    kai_map = c.LinearSegmentedColormap("fancy", colorDict)
    cmesh = plt.pcolormesh(x_grid, y_grid, pdfs.T, cmap=kai_map, vmax=2.0)

    #plt.colorbar(c, label="Summed Probability Density")
    plt.xlabel("True inclination (deg)")
    plt.ylabel("Prediction (deg)")

    # 1:1 line and Sigma space
    plt.plot(x, x, color='red', linestyle='dashed')
    plt.ylim((-10.,100.))
    plt.xlim((0.,90.))

    plt.title(plot_title)
    fig.canvas.draw()
    as_img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    as_img = as_img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return as_img













