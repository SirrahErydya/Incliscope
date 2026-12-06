"""
Probabilistic inclination predictors with Lightning
"""
import numpy as np
import torch
from lightning.pytorch.cli import LightningModule
from incliscope.stats.loss_functions import md_criterion, normal_criterion
from incliscope.utils.visualization import plot_results
from incliscope.utils.isophote_fitting import PhotutilsFitter, GradientFitter
from incliscope.models.mixed_density_gaussian import MixedDensityGaussian, MeanOnlyMDG
from torch.nn import Module
import incliscope.stats.distributions as dists
import time
import tqdm


class ConvolutionalMDInclinationPredictor(LightningModule):
    """
    Predicts a Mixed Density Gaussian Distribution of possible inclination angles
    for a set of given galaxy images. The images are compressed by convolution
    """
    def __init__(self,
                 convolutions : Module,
                 loss_function: str,
                 hidden_dim : int,
                 num_weights: int = 4,
                 output_size : int = 1,
                 sigma_min : float = 0.1,
                 train_weights : bool = True,
                 plot : bool = True,
                 photometry : bool = True
                 ):

        super(ConvolutionalMDInclinationPredictor, self).__init__()

        self.convolutions = convolutions
        self.latent_size = self.convolutions.output_size

        self.img_size = self.convolutions.input_size
        self.num_weights = num_weights
        self.loss_function = loss_function

        self.plot = plot
        self.photometry = photometry
        if photometry:
            self.ellipse_fitter = GradientFitter()

        # Diagnostic tracks
        self.targets = []
        self.predictions = []
        self.photometries = []
        #@Todo: There must be a clean way to do this...
        self.target_likelihoods = []
        self.test_losses = []
        self.iso_test_losses = []
        self.iso_target_likelihoods = []
        self.isofit_failed = 0

        if train_weights:
            # Mixed density model a la Bishop
            self.md_gaussian = MixedDensityGaussian(self.latent_size, hidden_dim, num_weights, output_size,
                                                    sigma_min=sigma_min)
        else:
            self.md_gaussian = MeanOnlyMDG(self.latent_size, hidden_dim, num_weights, output_size)

    def forward(self, x):
        """
        :param x: An image of a galaxy with the dimensions 128 x 128 x 1
        :return: A mixed density distribution describing the inclination of the depicted galaxy
        """
        latent = self.convolutions(x).flatten(start_dim=1)
        weights, means, stddevs = self.md_gaussian(latent)

        return means, stddevs, weights

    def training_step(self, batch, batch_idx):
        _, data, target_mean, target_stddev = batch
        target = (target_mean, target_stddev)
        prediction = self.forward(data)
        loss = md_criterion(self.loss_function, prediction, target)

        self.log("train_loss", loss, prog_bar=True)
        self.log("learning_rate", self.optimizers().param_groups[0]["lr"])

        stddev_layers = self.md_gaussian.stddev_perceptron.layers
        self.log('stddev weights', stddev_layers[2].weight.mean())

        return loss

    def validation_step(self, batch, batch_idx):
        _, data, target_mean, target_stddev = batch
        targets = (target_mean, target_stddev)
        predictions = self.forward(data)

        loss = md_criterion(self.loss_function, predictions, targets)

        self.log("validation_loss", loss, prog_bar=True, sync_dist=True)

        return loss

    def test_step(self, batch, batch_idx):
        id_str, data, target_mean, target_stddev = batch
        target = dists.NormalDistribution(target_mean, target_stddev)

        pred_start = time.time()
        pred_mus, pred_sigmas, alphas= self.forward(data)
        pred_end = time.time()

        prediction = dists.MixedDensityDistribution(pred_mus, pred_sigmas, alphas)
        #pred_sigmas *= 1.5
        #prediction = pred_mus, pred_sigmas, alphas

        # Just for Debugging
        #print(id_str)
        #print("Mus", pred_mus)
        #print("Stddevs", pred_sigmas)
        #print("Weights", torch.exp(log_alphas))

        self.targets.append(target)
        self.predictions.append(prediction)

        test_loss = md_criterion(self.loss_function, prediction.params(), target_mean)

        photometry_results = None
        if self.photometry:
            photometry_results = self.ratio_test(data, target)

        if self.plot:
            title_string = "{0} -- Test Loss: {1:.2f}".format(id_str[0], test_loss.item())
            vis = plot_results((data[0].cpu(), title_string, target),
                               prediction, photometry_results, tensorboard=True)

            self.logger.experiment.add_image("Reference image vs predicted distribution", vis, batch_idx, dataformats="HWC")

        target_likelihood = prediction.pdf(target_mean)

        self.log("Target Likelihood", torch.mean(target_likelihood))
        self.log("Standard Dev", torch.mean(torch.sqrt(prediction.variance)))
        self.target_likelihoods.append(target_likelihood.item())
        self.log(self.loss_function, test_loss)
        self.test_losses.append(test_loss.item())
        self.log("Time taken per prediction", pred_end - pred_start)

    def ratio_test(self, img, target):
        time_tracks = 0
        np_img = img.cpu().numpy()[0]
        np_img = np.mean(np_img, axis=0)

        iso_start = time.time()
        fit_results = self.ellipse_fitter.fit(np_img)
        iso_end = time.time()
        time_tracks += (iso_end - iso_start)
        photometric_distribution = dists.PhotometricDistribution(fit_results)

        target_loss = normal_criterion(self.loss_function, photometric_distribution.params(device=self.device), target.mus)
        iso_target_likelihood = photometric_distribution.pdf(target.mus)
        self.log("Isophote Estimate vs Target ({0})".format(self.loss_function), target_loss)
        self.iso_test_losses.append(target_loss.item())
        self.log("Isophote Target Likelihood", iso_target_likelihood)
        self.iso_target_likelihoods.append(iso_target_likelihood.item())
        self.log("Isophote Stddev", torch.mean(photometric_distribution.sigmas))
        self.log("Time taken per isophote fit", time_tracks)

        self.photometries.append(photometric_distribution)

        return photometric_distribution


# Unit test
if __name__ == "__main__":
    c = ConvolutionalMDInclinationPredictor(128, 1, 1024, 'nll')
    img = torch.zeros((1, 1, 128, 128))
    log_as, mus, sigmas = c.forward(img)
    print(torch.exp(log_as), mus, sigmas)



