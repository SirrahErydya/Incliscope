import torch
from torch import nn
from incliscope.models.modules import Perceptron
import torch.nn.functional as F


class MixedDensityGaussian(nn.Module):
    """
    Predicts a mixed density Gaussian distribution as defined by Bishop:
    https://publications.aston.ac.uk/id/eprint/373/1/NCRG_94_004.pdf
    """
    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 num_weights : int = 4,
                 output_size = 1,
                 sigma_min = 0.01):
        super(MixedDensityGaussian, self).__init__()
        self.input_size = input_size
        self.num_weights = num_weights
        self.output_size = output_size
        self.sigma_min = sigma_min

        self.weight_perceptron = Perceptron(input_size, hidden_size, num_weights)
        self.mean_perceptron = Perceptron(input_size, hidden_size, num_weights*output_size)
        self.stddev_perceptron = Perceptron(input_size, hidden_size, num_weights*output_size)

    def forward(self, x):
        # Need to use log here due to numerical issues...
        weights = F.softmax(self.weight_perceptron(x), dim=-1)

        means = self.mean_perceptron(x)
        stddevs = self.sigma_min + F.softplus(self.stddev_perceptron(x))

        weights = weights.unsqueeze(2)
        means = means.reshape(-1, self.num_weights, 1)
        stddevs = stddevs.reshape(-1, self.num_weights, 1)

        return weights, means, stddevs


class MeanOnlyMDG(nn.Module):
    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 num_weights: int = 4,
                 output_size: int = 1):
        super().__init__()
        self.input_size = input_size
        self.num_weights = num_weights
        self.output_size = output_size
        self.weight_constant = 1./num_weights

        self.mean_perceptron = Perceptron(input_size, hidden_size, num_weights*output_size)
        self.stddev_perceptron = Perceptron(input_size, hidden_size, output_size)

    def forward(self, x):
        # Clip the mean to a range between -180 and 180
        means = torch.tanh(self.mean_perceptron(x)) * 180.
        stddevs = torch.exp(self.stddev_perceptron(x))

        means = means.reshape(-1, self.num_weights, self.output_size)
        stddevs = stddevs.expand(-1, self.num_weights).unsqueeze(2)
        log_weights = torch.log(torch.ones(means.shape).to(x) * self.weight_constant)

        return log_weights, means, stddevs

