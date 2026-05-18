"""NumPy helpers for working with Mixture Density Network outputs."""
import numpy as np

N_COMPONENTS = 5  # Gaussians in the mixture; shared by training and inference
SIGMA_EPS = 1e-6


def split_mdn_output(y_pred, n_components):
    """Split raw MDN output of shape (batch, 3 * n_components).

    The network emits mixture-weight logits, means and log standard
    deviations side by side. Returns ``(pi, mu, sigma)``, each of shape
    (batch, n_components), with ``pi`` softmax-normalised and ``sigma > 0``.
    """
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_pred.ndim != 2 or y_pred.shape[1] != 3 * n_components:
        raise ValueError(
            f"Expected shape (batch, {3 * n_components}), got {y_pred.shape}")
    pi_logits = y_pred[:, :n_components]
    mu = y_pred[:, n_components:2 * n_components]
    log_sigma = y_pred[:, 2 * n_components:]

    pi_logits = pi_logits - pi_logits.max(axis=1, keepdims=True)
    pi = np.exp(pi_logits)
    pi /= pi.sum(axis=1, keepdims=True)
    sigma = np.exp(log_sigma) + SIGMA_EPS
    return pi, mu, sigma


def mixture_mean(pi, mu):
    """Expected value of each Gaussian mixture (row-wise)."""
    return np.sum(np.asarray(pi) * np.asarray(mu), axis=-1)


def mdn_sample(pi, mu, sigma, n, rng=None):
    """Draw ``n`` samples from a single 1-D Gaussian mixture."""
    rng = np.random.default_rng() if rng is None else rng
    pi = np.asarray(pi, dtype=np.float64)
    pi = pi / pi.sum()
    indices = rng.choice(len(pi), size=n, p=pi)
    return rng.normal(loc=np.asarray(mu)[indices], scale=np.asarray(sigma)[indices])
