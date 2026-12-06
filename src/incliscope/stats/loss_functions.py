import torch
import incliscope.stats.distributions as dist
import torch.nn.functional as F
import numpy as np
from scipy.stats import norm


def md_criterion(loss_function, prediction, targets, reduction='mean'):
    if len(targets) == 2:
        target_mean, target_stddev = targets
        target_sample = torch.normal(target_mean, target_stddev).view(-1, 1)
    else:
        target_sample = targets.view(-1, 1)

    if loss_function == 'nll':
        score = mixed_density_nll(prediction, target_sample)
    elif loss_function == 'kldiv':
        score = mixed_kldiv(prediction, targets)
    elif loss_function == 'crps':
        score = mixed_density_crps(prediction, target_sample)
    elif loss_function == 'ep_ratio':
        score = mixed_error_precision_ratio(prediction, targets)
    elif loss_function == 'l1':
        score = md_l1_loss(prediction, target_sample)
    else:
        raise ValueError("No loss function defined:", loss_function)

    if reduction == 'mean':
        loss = torch.mean(score)
    elif reduction == 'sum':
        loss = torch.sum(score)
    else:
        raise ValueError("No such reduction scheme:", reduction)
    return loss


def normal_criterion(loss_function, prediction, targets, reduction='mean'):
    pred_mu, pred_sigma = prediction
    if len(targets) == 2:
        target_mean, target_stddev = targets
        target_sample = torch.normal(target_mean, target_stddev).view(-1, 1)
    else:
        target_sample = targets.view(-1, 1)

    if loss_function == 'nll':
        score = F.gaussian_nll_loss(target_sample, pred_mu, pred_sigma, reduction='None')
    elif loss_function == 'kldiv':
        score = kldiv(prediction, targets)
    elif loss_function == 'crps':
        score = crps(prediction, target_sample)
    elif loss_function == 'ep_ratio':
        score = error_precision_ratio(prediction, targets)
    elif loss_function == 'l1':
        score = F.l1_loss(pred_mu.view(-1, 1), target_sample)
    else:
        raise ValueError("No loss function defined:", loss_function)

    if reduction == 'mean':
        loss = torch.mean(score)
    elif reduction == 'sum':
        loss = torch.sum(score)
    else:
        raise ValueError("No such reduction scheme:", reduction)
    return loss


def mixed_density_nll(prediction, target_sample):
    mus, sigmas, alphas = prediction
    sigma2s = sigmas ** 2
    target_sample = target_sample.expand(-1, alphas.shape[1]).unsqueeze(2)
    #expanded_targets = expanded_targets % 360
    #mus = mus % 360
    score = ((target_sample - mus) ** 2) / (2 * sigma2s)

    neg_log_likelihood = torch.log(torch.sqrt(2 * torch.pi * sigma2s)) + score
    # Let L be the likelihood
    # L = sum( exp(log_weights) * 1/(sqrt(2 pi) * sigma) * exp(-score) )
    #   = sum( exp(log_weights) * exp(-ln(sqrt(2 pi) * sigma)) * exp(-score)
    #   = sum( exp(log_weights - ln(sqrt(2 pi) * sigma)) - score)
    loglikelihood = torch.log(alphas) - neg_log_likelihood

    # log(L) = logsumexp( components - ln(sqrt(2 pi) * devs)) - score) = logsumexp(loglikelihood)

    # Per definition, the neg_log_likelihood should be:
    neg_log_likelihood = -torch.logsumexp(loglikelihood, dim=1)

    if torch.isnan(torch.mean(neg_log_likelihood)):
        raise ValueError("There are NaNs in my gradients...")
    return neg_log_likelihood




def kldiv(prediction, targets, reduction='mean'):
    # The Kullback-Leibler divergence for two distributions P, Q is defined as
    # int( p(x) * ln ( p(x) / q(x) ) dx )
    # For normal distributions, this resolves to
    # ((var_1 + (mu_1 - mu_2)**2) / (2*var_2) ) + ln ( sigma_2 / sigma_1) - 0.5 ]
    # Proof for that is here: https://stats.stackexchange.com/questions/7440/kl-divergence-between-two-univariate-gaussians
    pred_mus, pred_sigmas = prediction
    target_mus, target_sigmas = targets
    pred_vars = pred_sigmas**2
    target_vars = target_sigmas**2

    kld = ((target_vars + (target_mus - pred_mus)**2)/(2*pred_vars)) + torch.log(pred_sigmas/target_sigmas + 1e-10) - 0.5
    if reduction == 'mean':
        return torch.mean(kld)
    elif reduction == 'sum':
        return torch.sum(kld)
    else:
        return kld


def mixed_kldiv(prediction, targets):
    pred_mus, pred_sigmas, log_alphas = prediction
    target_mus, target_sigmas = targets
    alphas = torch.exp(log_alphas)

    n_comps = alphas.size(1)
    target_mus = target_mus.view(-1,1)
    target_sigmas = target_sigmas.view(-1,1)

    # That's not correct:
    # kld = kldiv((pred_mus, pred_sigmas), (target_mus, target_sigmas), reduction=None)
    # kld = torch.sum(alphas * kld, dim=1)
    # Papers suggests to use a discrete, numerical approach (i.e. Monte Carlo sampling)
    batch_size = pred_mus.shape[0]
    xs = torch.linspace(-10, 100, steps=360, device=pred_mus.device)
    xs_single = xs.expand(batch_size, -1)
    xs_multi = xs.expand(batch_size, n_comps, -1)
    p = dist.pdf(xs_single, target_mus, target_sigmas)
    q = torch.sum(alphas * dist.pdf(xs_multi, pred_mus, pred_sigmas), dim=1)
    kld = torch.sum(p * (torch.log(p + 1e-05) - torch.log(q + 1e-05)), dim=1)

    return kld


def crps(prediction, target_sample):
    mus, sigmas = prediction
    x = (target_sample-mus)/sigmas
    score = sigmas * (2 * dist.std_pdf(x) + x * (2 * dist.std_cdf(x) - 1) - (1 / np.sqrt(torch.pi)))
    return score


def mixed_density_crps(prediction, target_sample):
    mus, sigmas, alphas = prediction
    n_comps = alphas.size(1)
    expanded_targets = target_sample.expand(-1, n_comps).unsqueeze(2)

    # We are using the equation by Grimit and Gneiting to calculate the CRPS for our Gaussian mixture distribution
    # https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
    # https://apps.dtic.mil/sti/pdfs/ADA454859.pdf
    #
    # CRPS_md = SUM_m( alpha_m * A(x - mu_m, sigma_m)) - 0.5 SUM_m( SUM_n( alpha_m * alpha_n * A(mu_m - mu_n, sigma_m + sigma_n)))
    #
    # where A describes the expectation of the absolute value and is derived by the traditional CRPS
    # CRPS = sigma * (2 * phi((x-mu)/sigma) + ((x-mu)/sigma) * (2 * psi((x-mu)/sigma) - 1))
    # A(mu, sigma) = 2 * sigma * phi(mu/sigma) + mu * (2 * psi(mu/sigma) - 1)
    #
    def A(mu, sigma2):
        sigma = torch.sqrt(sigma2)
        return 2 * sigma * dist.std_pdf(mu/sigma) + mu * (2 * dist.std_cdf(mu/sigma) - 1) #- sigma/np.sqrt(torch.pi)

    w_i = alphas.expand(-1, -1, n_comps).unsqueeze(dim=3)
    w_j = alphas.repeat(1, n_comps, 1).reshape(-1, n_comps, n_comps, 1)
    mu_i = mus.expand(-1, -1, n_comps).unsqueeze(dim=3)
    mu_j = mus.repeat(1, n_comps, 1).reshape(-1, n_comps, n_comps, 1)
    sigma_i = sigmas.expand(-1, -1, n_comps).unsqueeze(dim=3)
    sigma_j = sigmas.repeat(1, n_comps, 1).reshape(-1, n_comps, n_comps, 1)

    crps_score = torch.sum(alphas * A(expanded_targets - mus, sigmas**2), dim=1) - 0.5 * torch.sum(w_i * w_j * A(mu_i-mu_j, sigma_i**2+sigma_j**2), dim=(1,2))

    return crps_score

def crps_naive(prediction, target_sample):
    mus, sigmas, alphas = prediction
    expanded_targets = target_sample.expand(-1, 3).unsqueeze(2)
    distribution = torch.distributions.Normal(torch.tensor([0.0]), torch.tensor([1.0]))
    def A(mu, sigma2):
        sigma = torch.sqrt(sigma2)
        return 2 * sigma * torch.exp(distribution.log_prob(mu/sigma)) + mu * (2 * distribution.cdf(mu/sigma) - 1) #- sigma/np.sqrt(torch.pi)

    term1 = torch.sum(alphas * A(expanded_targets - mus, sigmas**2), dim=1)
    term2 = 0
    for i in range(3):
        for j in range(3):
            term2 += (alphas[:,i] * alphas[:,j] * A(mus[:,i]- mus[:,j], sigmas[:,i]**2 + sigmas[:,j]**2))
    return term1 - 0.5 * term2


def error_precision_ratio(prediction, targets, reduction='mean'):
    pred_mus, pred_sigmas = prediction
    target_mus, target_sigmas = targets
    precision = torch.abs(pred_mus - target_mus)/(pred_sigmas**2 + target_sigmas**2)
    if reduction == 'mean':
        return torch.mean(precision)
    elif reduction == 'sum':
        return torch.sum(precision)
    else:
        raise ValueError("Unknown reduction type:", reduction)


def mixed_error_precision_ratio(prediction, targets):
    pred_mus, pred_sigmas, alphas = prediction
    target_mus, target_sigmas = targets

    pred_variance = torch.sum(alphas * (pred_sigmas**2 + pred_mus**2), dim=1) - torch.sum(alphas * pred_mus, dim=1)**2

    sum_mus = torch.sum(alphas * pred_mus, dim=1)

    err = torch.abs(sum_mus - target_mus)
    precision = torch.sqrt(pred_variance + target_sigmas**2)
    score = err/precision

    return score


def md_l1_loss(prediction, target_sample):
    pred_mus, pred_sigmas, alphas = prediction

    weighted_mu = torch.sum(alphas * pred_mus, dim=1)

    l = torch.abs(target_sample - weighted_mu)

    return l


if __name__ == "__main__":
    mus = torch.rand(10, 3, 1) * 90.
    sigmas = torch.rand(10, 3, 1)
    alphas = torch.rand(10, 3, 1)
    alphas /= torch.sum(alphas, dim=1, keepdim=True)
    print("Mus", mus)
    print("Sigmas", sigmas)
    print("Alphas", alphas)

    targets = torch.rand(10,1)
    expanded_targets = targets.expand(-1, 3).unsqueeze(2)
    print("Targets", targets)

    vec_score = mixed_density_crps((mus, sigmas, alphas), targets)
    naive_score = crps_naive((mus, sigmas, alphas), targets)

    print("Vec Score", vec_score)
    print("Naive Score", naive_score)
    print("Difference", vec_score - naive_score)


