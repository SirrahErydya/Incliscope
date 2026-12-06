import torch
from torch import nn
import torch.nn.functional as F
from lightning.pytorch.cli import LightningModule
import incliscope.stats.loss_functions as losses
from incliscope.utils.visualization import plot_grid, plot_results, inclinet_check
from incliscope.models.modules import StrideCNN, Perceptron
import os


class ConvolutionalNormalInclinationPredictor(LightningModule):
    """
    Predicts a Mixed Density Gaussian Distribution of possible inclination angles
    for a set of given galaxy images. The images are compressed by convolution
    """
    def __init__(self,
                 img_size : int,
                 num_channels : int,
                 hidden_dim : int,
                 loss_function: str,
                 output_size : int = 1,
                 ):

        super(ConvolutionalNormalInclinationPredictor, self).__init__()

        self.img_size = img_size
        self.loss_function = loss_function

        self.convolutions = StrideCNN(img_size, num_channels)
        self.latent_size = self.convolutions.output_size
        self.output_size = output_size

        self.mean_perceptron = Perceptron(self.latent_size, hidden_dim, output_size)
        self.stddev_perceptron = Perceptron(self.latent_size, hidden_dim, output_size)

        if self.loss_function == 'nll':
            self.criterion = losses.mixed_density_nll
        elif self.loss_function == 'kld':
            self.criterion = losses.kldiv
        else:
            raise ValueError("Loss function {0} is unknown.".format(self.loss_function))

    def forward(self, x):
        """
        :param x: An image of a galaxy with the dimensions 128 x 128 x 1
        :return: A mixed density distribution describing the inclination of the depicted galaxy
        """
        latent = self.convolutions(x).flatten(start_dim=1)
        means = F.sigmoid(self.mean_perceptron(latent)) * 90.
        stddevs = torch.exp(self.stddev_perceptron(latent))

        means = means.reshape(-1, self.output_size)
        stddevs = stddevs.expand(-1, self.output_size)

        return means, stddevs

    def training_step(self, batch, batch_idx):
        _, data, target_mean, target_stddev = batch
        targets = (target_mean, target_stddev)
        predictions = self.forward(data)

        loss = self.criterion(predictions, targets)
        self.log("train_loss", loss, prog_bar=True)
        self.log("learning_rate", self.optimizers().param_groups[0]["lr"])

        return loss

    def validation_step(self, batch, batch_idx):
        _, data, target_mean, target_stddev = batch
        targets = (target_mean, target_stddev)
        predictions = self.forward(data)

        loss = self.criterion(predictions, targets)

        self.log("validation_loss", loss, prog_bar=True)

        return loss

    def test_step(self, batch, batch_idx):

        id_str, data, target_mean, target_stddev = batch
        targets = (target_mean, target_stddev)
        prediction = self.forward(data)

        l1_loss = F.l1_loss(target_mean, prediction[0])
        test_loss = self.criterion(prediction, targets)
        ep_ratio = losses.error_precision_ratio(prediction, targets)


        #print("L1 Error: {0} +- {1}".format(l1_loss.item(), prediction[1].item()))
        vis = plot_results((data[0].cpu(), target_mean, target_stddev), prediction, id_str, tensorboard=True)
        self.logger.experiment.add_image("Reference image vs predicted distribution", vis, batch_idx, dataformats="HWC")

        self.log("L1 loss", l1_loss)
        #self.log("IncliNET L1", i_l1)
        self.log(self.loss_function, test_loss)
        self.log("Error-Precision-Ratio", ep_ratio)
        #self.log("IncliNET KLD", i_kld)
