import torch
import numpy as np


def std_pdf(x):
    return 1./np.sqrt(2.0*np.pi) * torch.exp(-0.5 * x**2)


def pdf(x, mu, sigma):
    return 1./sigma * std_pdf((x - mu)/sigma)


def std_cdf(x):
    return 0.5 * (1. + torch.erf(x / np.sqrt(2.)))


def cdf(x, mu, sigma):
    return std_cdf((x - mu)/sigma)


class NormalDistribution:
    def __init__(self, mus, sigmas):
        self.mus = mus
        self.sigmas = sigmas

    def pdf(self, x):
        return pdf(x, self.mus.to(x.device), self.sigmas.to(x.device))

    def cdf(self, x):
        return cdf(x, self.mus.to(x.device), self.sigmas.to(x.device))

    def params(self, device=None):
        if device is None:
            return self.mus, self.sigmas
        return self.mus.to(device), self.sigmas.to(device)


class MixedDensityDistribution(NormalDistribution):
    """
    Wrapper class for mixed density distributions to simplify diagnostic functions
    """
    def __init__(self, mus, sigmas, alphas):
        super().__init__(mus, sigmas)
        self.alphas = alphas

        self.variance = torch.sum(alphas * (sigmas**2 + mus**2), dim=1) - torch.sum(alphas * mus, dim=1)**2
        self.weighted_mean = torch.sum(alphas * mus, dim=1)
        self.mode = torch.max(alphas * mus)

    def params(self, device=None):
        if device is None:
            return self.mus, self.sigmas, self.alphas
        return self.mus.to(device), self.sigmas.to(device), self.alphas.to(device)

    def pdf(self, x):
        return torch.sum(self.alphas.to(x.device) * super().pdf(x), dim=1)

    def cdf(self, x):
        return torch.sum(self.alphas.to(x.device) * super().cdf(x), dim=1)

class PhotometricDistribution(NormalDistribution):
    def __init__(self, photometry):
        super().__init__(torch.tensor(photometry['inclination_mu']).view(1, -1),
                         torch.tensor(photometry['inclination_sigma']).view(1, -1))
        self.photometry = photometry




