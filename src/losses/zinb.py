"""ZINB Negative Log-Likelihood loss matching DualRisk paper Eq. (30)."""

import torch
import torch.nn as nn


class ZINBLoss(nn.Module):
    """
    Zero-Inflated Negative Binomial (ZINB) Negative Log-Likelihood loss (Eq. 30).

    Note on numerical safety (explicitly documented for Phase 1):
    The raw paper uses ReLU activations for n and p (Eqs. 27-28) and Sigmoid for pi, s
    (Eqs. 26, 29). To prevent NaN/Inf in log(), pow(), lgamma(), and division y/s,
    minimal safety clamps are applied in the forward/loss interface:
      - pi in [1e-6, 1 - 1e-6]
      - n >= 1e-6
      - p in [1e-6, 1 - 1e-6]
      - s in [1e-4, 1 - 1e-4]
      - zero-case likelihood argument clamped >= 1e-12 before log()
    """

    def __init__(self, eps: float = 1e-6, prob_eps: float = 1e-12):
        super().__init__()
        self.eps = eps
        self.prob_eps = prob_eps

    def forward(
        self,
        y_true: torch.Tensor,
        pi: torch.Tensor,
        n: torch.Tensor,
        p: torch.Tensor,
        s: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute ZINB NLL loss (Eq. 30) averaged over batch and regions.

        Args:
            y_true: Ground-truth risk tensor (B, N_v).
            pi: Zero-inflation probability (B, N_v).
            n: NB number of successes / dispersion (B, N_v).
            p: NB success probability (B, N_v).
            s: Predicted severity in (0, 1) (B, N_v).
        """
        pi = torch.clamp(pi, self.eps, 1.0 - self.eps)
        n = torch.clamp(n, min=self.eps)
        p = torch.clamp(p, self.eps, 1.0 - self.eps)
        s = torch.clamp(s, 1e-4, 1.0 - 1e-4)

        # c = y / s (Eq. 30)
        c = y_true / s

        is_zero = (y_true <= 0.0)
        # Case c_i == 0: log(pi_i + (1 - pi_i) * p_i^{n_i})
        zero_prob = pi + (1.0 - pi) * torch.pow(p, n)
        nll_zero = -torch.log(torch.clamp(zero_prob, min=self.prob_eps))

        # Case c_i > 0:
        # -[log(1 - pi_i) + lgamma(c_i + n_i) - lgamma(n_i) - lgamma(c_i + 1)
        #   + n_i * log(p_i) + c_i * log(1 - p_i)]
        nll_pos = -(
            torch.log(1.0 - pi)
            + torch.lgamma(c + n)
            - torch.lgamma(n)
            - torch.lgamma(c + 1.0)
            + n * torch.log(p)
            + c * torch.log(1.0 - p)
        )

        nll = torch.where(is_zero, nll_zero, nll_pos)
        return nll.mean()

