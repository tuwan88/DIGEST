"""Schedulers for Denoising Diffusion Probabilistic Models"""

import math
import numpy as np
import torch

class CategoricalDiffusion(object):

  def __init__(self, T, absorbing=True):
    # Diffusion steps
    self.T = T
    self.absorbing = bool(absorbing)

    # Noise schedule
    if self.absorbing:
      # Analytical discrete one-way absorbing rate beta_t = 1 / (T - t + 1) for t = 1..T,
      # so cumulative survival under Eq. (6)-(8) is exact: alpha_bar_t = prod_{s<=t} (1 - beta_s) = 1 - t / T.
      t_steps = np.arange(1, T + 1, dtype=np.float64)
      self.beta = 1.0 / (float(T) - t_steps + 1.0)
      self.alpha = np.clip(1.0 - self.beta, 0.0, 1.0)
      self.alpha_bar = np.clip(1.0 - (np.arange(0, T + 1, dtype=np.float64) / float(T)), 0.0, 1.0)
      with np.errstate(divide="ignore"):
        self.log_alpha_bar = np.where(self.alpha_bar > 0.0, np.log(self.alpha_bar), -np.inf)
    else:
      b0 = 1e-4
      bT = 2e-2
      self.beta = np.linspace(b0, bT, T)
      self.alpha = 1.0 - self.beta
      self.alpha_bar = np.concatenate(([1.0], np.cumprod(self.alpha)))
      self.log_alpha_bar = np.concatenate(([0.0], np.cumsum(np.log(self.alpha))))

    beta = self.beta.reshape((-1, 1, 1))
    eye = np.eye(2).reshape((1, 2, 2))
    if self.absorbing:
      # One-way absorption: 0 stays 0, while 1 can only be erased into 0.
      self.stationary = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)
    else:
      # Symmetric discrete diffusion (DiffGED baseline): uniform stationary distribution.
      self.stationary = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=float)
    self.Qs = (1.0 - beta) * eye + beta * self.stationary.reshape((1, 2, 2))

    Q_bar = [np.eye(2)]
    for Q in self.Qs:
      Q_bar.append(Q_bar[-1] @ Q)
    self.Q_bar = np.stack(Q_bar, axis=0)

  def transition_matrices(self, target_t, source_t):
    """Analytical skipped-step transition Q_{target -> source} avoiding singular matrix inversion."""
    target_t = np.asarray(target_t, dtype=int)
    source_t = np.asarray(source_t, dtype=int)
    num = self.alpha_bar[source_t]
    den = np.maximum(self.alpha_bar[target_t], 1e-12)
    a = np.clip(np.where(self.alpha_bar[target_t] > 0.0, num / den, 0.0), 0.0, 1.0).reshape((-1, 1, 1))
    eye = np.eye(2, dtype=float).reshape((1, 2, 2))
    stat = self.stationary.reshape((1, 2, 2))
    return a * eye + (1.0 - a) * stat

  def __cos_noise(self, t):
    offset = 0.008
    return np.cos(math.pi * 0.5 * (t / self.T + offset) / (1 + offset)) ** 2

  def sample(self, x0_onehot, t,x0_batch):
    # Select noise scales
    Q_bar = torch.from_numpy(self.Q_bar[t]).float().to(x0_onehot.device).reshape(t.shape[0],2,2)
    Q_bar = Q_bar[x0_batch]
    xt = torch.matmul(x0_onehot, Q_bar)
    return torch.bernoulli(xt[..., 1].clamp(0, 1))

  def keep_ratio(self, t):
    return np.clip(1.0 - (np.asarray(t, dtype=float) / float(self.T)), 0.0, 1.0)


class InferenceSchedule(object):
  def __init__(self, T=1000, inference_T=1000):
   
    self.T = T
    self.inference_T = inference_T

  def __call__(self, i):
    assert 0 <= i < self.inference_T
    t1 = self.T - int((float(i) / self.inference_T) * self.T)
    t1 = np.clip(t1, 1, self.T)

    t2 = self.T - int((float(i + 1) / self.inference_T) * self.T)
    t2 = np.clip(t2, 0, self.T - 1)
    return t1, t2
    
