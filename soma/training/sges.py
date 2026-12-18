"""Self-Guided ES (SGES, Liu et al., IJCAI 2020) and Guided ES (Maheswaranathan et al., ICML 2019).

Both operate on compact evolutionary parameter subspaces (RIM cells, Global Workspace, InfiLoop, halting/gates,
or LoRA adapters, n ~ 10^3..2*10^5) with 100% forward-only rollouts (`torch.no_grad()`):
  - Zero activation/backprop graph -> <3 GB VRAM (cannot OOM!) and O(1) variance invariance to rollout length T.
  - SGES maintains a FIFO archive of the last k historical ES gradients, computes an O(n*k) SVD subspace L_G,
    samples antithetic pairs from a disentangled mixture of L_G (exploitation, prob alpha) and L_G^perp
    (exploration, prob 1 - alpha), and adapts alpha online from comparative returns.
  - GuidedES augments random search with a k-dim orthonormal basis U of biased surrogate gradients (e.g., 1-2 step
    truncated BPTT or STE for discrete halting), guaranteeing safe descent (-E[g] = -beta * Sigma * grad, Sigma > 0)
    using plain SGD + momentum (never Adam, preserving the PSD descent guarantee).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..core.organism import SOMAOrganism

# Default compact evolutionary subspace prefixes (~80K-190K params across K=1..6 -> sweet spot for SGES!)
DEFAULT_EVO_PREFIXES: Tuple[str, ...] = (
    "cell_key",
    "cell_bias",
    "epigenetic_genes",
    "cell_down",
    "cell_up",
    "cell_ws_proj",
    "workspace.",
    "infiloop_",
    "sigma_down.",
    "sigma_up.",
    "anchor_gate",
    "ep_loop_gate",
    "out_gate",
)


def select_evo_parameters(
    model: SOMAOrganism,
    prefixes: Sequence[str] = DEFAULT_EVO_PREFIXES,
    include_motor: bool = False,
) -> List[nn.Parameter]:
    """Collect the compact evolutionary parameter subspace of a SOMA v8 organism."""
    allowed = tuple(prefixes) + (("motor.",) if include_motor else ())
    return [p for name, p in model.named_parameters() if p.requires_grad and name.startswith(allowed)]


def _flatten_params(params: Sequence[nn.Parameter]) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in params])


@torch.no_grad()
def _load_flat(params: Sequence[nn.Parameter], vec: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        p.copy_(vec[offset : offset + n].view_as(p).to(p.dtype))
        offset += n


def _centered_rank_weights(scores: torch.Tensor) -> torch.Tensor:
    """Monotone-invariant centered rank fitness shaping in [-0.5, +0.5] (Wierstra 2011; Salimans 2017)."""
    n = scores.numel()
    if n <= 1:
        return torch.zeros_like(scores)
    order = torch.argsort(scores)
    ranks = torch.empty_like(scores, dtype=torch.float32)
    ranks[order] = torch.arange(n, device=scores.device, dtype=torch.float32)
    return ranks / float(n - 1) - 0.5


@dataclass
class SGESStepResult:
    base_fitness: float
    after_fitness: float
    best_trial_fitness: float
    alpha: float
    subspace_dim: int
    committed: bool


class SelfGuidedES:
    """Self-Guided Evolution Strategies with Historical Estimated Gradients (Liu, Li & Qian, IJCAI 2020)."""

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        sigma: float = 0.02,
        lr: float = 0.05,
        weight_decay: float = 1e-3,
        archive_k: int = 20,
        init_alpha: float = 0.5,
        alpha_step: float = 1.15,
        alpha_min: float = 0.10,
        alpha_max: float = 0.90,
        momentum: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.params: List[nn.Parameter] = list(params)
        self.dim = sum(p.numel() for p in self.params)
        self.sigma = float(sigma)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.archive_k = max(2, int(archive_k))
        self.alpha = float(init_alpha)
        self.alpha_step = float(alpha_step)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.momentum = float(momentum)

        self._archive: Deque[torch.Tensor] = deque(maxlen=self.archive_k)
        self._velocity: Optional[torch.Tensor] = None
        self._gen = torch.Generator().manual_seed(seed)
        self.step_count = 0

    def reset_params(self, params: Sequence[nn.Parameter]) -> None:
        """Rebind after structural growth (mitosis), clearing incompatible archive dimensions cleanly."""
        new_list = list(params)
        new_dim = sum(p.numel() for p in new_list)
        self.params = new_list
        if new_dim != self.dim:
            self.dim = new_dim
            self._archive.clear()
            self._velocity = None

    def _subspace_basis(self, device: torch.device) -> Optional[torch.Tensor]:
        """Compute orthonormal basis `U: (n, r)` of historical ES gradients via cheap O(n*k) reduced SVD."""
        if len(self._archive) < 2 or self.dim < 2:
            return None
        mat = torch.stack(list(self._archive), dim=1).to(device=device, dtype=torch.float32)  # (n, k)
        # Drop near-zero columns to keep SVD well-conditioned
        norms = mat.norm(dim=0)
        keep = norms > 1e-8
        if int(keep.sum().item()) < 2:
            return None
        mat = mat[:, keep] / norms[keep].unsqueeze(0)
        try:
            u, s, _ = torch.linalg.svd(mat, full_matrices=False)
        except RuntimeError:
            return None
        rank = int((s > 1e-5 * s[0]).sum().item())
        return u[:, :rank] if rank >= 1 else None

    def _sample_direction(self, u: Optional[torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, bool]:
        """Sample a unit-RMS perturbation from L_G (w.p. alpha) or L_G^perp (w.p. 1 - alpha) (Liu et al. Eq. 2)."""
        n = self.dim
        target_norm = math.sqrt(float(n))
        use_exploit = (u is not None) and (float(torch.rand((), generator=self._gen).item()) < self.alpha)
        if use_exploit and u is not None:
            r = u.shape[1]
            z = torch.randn(r, generator=self._gen, dtype=torch.float32).to(device)
            eps = u @ z
        else:
            z = torch.randn(n, generator=self._gen, dtype=torch.float32).to(device)
            if u is not None:
                # Project into exact orthogonal complement L_G^perp
                eps = z - u @ (u.t() @ z)
            else:
                eps = z
        eps = eps * (target_norm / eps.norm().clamp(min=1e-8))
        return eps, use_exploit

    @torch.no_grad()
    def step(
        self,
        eval_fn: Callable[[], float],
        n_pairs: int = 8,
        verify_commit: bool = True,
    ) -> SGESStepResult:
        """Execute one forward-only SGES optimization step (maximizing `eval_fn()`)."""
        if self.dim == 0:
            val = float(eval_fn())
            return SGESStepResult(val, val, val, self.alpha, 0, False)

        device = self.params[0].device
        theta0 = _flatten_params(self.params)
        base_fit = float(eval_fn())
        u = self._subspace_basis(device)
        sub_dim = 0 if u is None else int(u.shape[1])

        dirs: List[torch.Tensor] = []
        fits_pos: List[float] = []
        fits_neg: List[float] = []
        exploit_best: List[float] = []
        explore_best: List[float] = []
        best_trial = base_fit
        best_vec: Optional[torch.Tensor] = None

        n_pairs = max(1, int(n_pairs))
        for _ in range(n_pairs):
            eps, is_exploit = self._sample_direction(u, device)
            vec_pos = theta0 + self.sigma * eps
            _load_flat(self.params, vec_pos)
            f_pos = float(eval_fn())

            vec_neg = theta0 - self.sigma * eps
            _load_flat(self.params, vec_neg)
            f_neg = float(eval_fn())

            dirs.append(eps)
            fits_pos.append(f_pos)
            fits_neg.append(f_neg)
            pair_best = max(f_pos, f_neg)
            if is_exploit:
                exploit_best.append(pair_best)
            else:
                explore_best.append(pair_best)
            if f_pos > best_trial:
                best_trial, best_vec = f_pos, vec_pos
            if f_neg > best_trial:
                best_trial, best_vec = f_neg, vec_neg

        # Antithetic rank-shaped gradient estimator
        all_scores = torch.tensor(fits_pos + fits_neg, device=device, dtype=torch.float32)
        shaped = _centered_rank_weights(all_scores)
        w_pos, w_neg = shaped[:n_pairs], shaped[n_pairs:]
        diffs = (w_pos - w_neg)  # (n_pairs,)

        grad = torch.zeros_like(theta0)
        for i, eps in enumerate(dirs):
            grad.add_(eps, alpha=float(diffs[i].item()))
        grad.div_(max(1, n_pairs) * max(self.sigma, 1e-6))

        # Push normalized gradient estimate to FIFO archive for future subspace guidance
        g_norm = float(grad.norm().item())
        if math.isfinite(g_norm) and g_norm > 1e-8:
            self._archive.append((grad / g_norm).detach().cpu())

        # Adaptive alpha_t control (Liu et al. Eq. 3): shift toward whichever subspace yielded higher returns
        if exploit_best and explore_best:
            mean_exp = sum(exploit_best) / len(exploit_best)
            mean_orl = sum(explore_best) / len(explore_best)
            if mean_exp > mean_orl + 1e-6:
                self.alpha = min(self.alpha_max, self.alpha * self.alpha_step)
            elif mean_orl > mean_exp + 1e-6:
                self.alpha = max(self.alpha_min, self.alpha / self.alpha_step)

        # Momentum update + OpenAI-ES weight decay stabilizer
        if self._velocity is None or self._velocity.shape != grad.shape:
            self._velocity = grad.clone()
        else:
            self._velocity.mul_(self.momentum).add_(grad, alpha=1.0 - self.momentum)

        # Clamp per-parameter step size relative to sigma for guaranteed trust-region stability
        step_vec = (self.lr * self._velocity).clamp(-3.0 * self.sigma, 3.0 * self.sigma)
        cand_theta = theta0 * (1.0 - self.lr * self.weight_decay) + step_vec

        self.step_count += 1
        if not verify_commit:
            _load_flat(self.params, cand_theta)
            return SGESStepResult(base_fit, best_trial, best_trial, self.alpha, sub_dim, True)

        _load_flat(self.params, cand_theta)
        cand_fit = float(eval_fn())
        # Commit whichever of (SGES gradient step, best antithetic individual) strictly improves fitness
        if cand_fit >= best_trial and cand_fit > base_fit + 1e-6:
            return SGESStepResult(base_fit, cand_fit, best_trial, self.alpha, sub_dim, True)
        if best_vec is not None and best_trial > base_fit + 1e-6:
            _load_flat(self.params, best_vec)
            return SGESStepResult(base_fit, best_trial, best_trial, self.alpha, sub_dim, True)

        _load_flat(self.params, theta0)
        return SGESStepResult(base_fit, base_fit, best_trial, self.alpha, sub_dim, False)


class GuidedES:
    """Guided Evolutionary Strategies (Maheswaranathan et al., ICML 2019).

    Augments antithetic random search with an orthonormal basis `U` spanning recent biased surrogate gradients
    (e.g. truncated BPTT or STE on discrete halting gates):
        Sigma = (alpha / n) I_n + ((1 - alpha) / k) U U^T     (default alpha=0.5, beta=2.0)
    Uses plain SGD + momentum (never Adam/RMSProp) to preserve the PSD safe-descent guarantee `-E[g] = -beta Sigma grad`.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        sigma: float = 0.02,
        lr: float = 1e-2,
        alpha: float = 0.5,
        beta: float = 2.0,
        subspace_k: int = 8,
        momentum: float = 0.8,
        seed: int = 123,
    ) -> None:
        self.params: List[nn.Parameter] = list(params)
        self.dim = sum(p.numel() for p in self.params)
        self.sigma = float(sigma)
        self.lr = float(lr)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.subspace_k = max(1, int(subspace_k))
        self.momentum = float(momentum)
        self._surrogates: Deque[torch.Tensor] = deque(maxlen=self.subspace_k)
        self._vel: Optional[torch.Tensor] = None
        self._gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def record_surrogate_grads(self) -> None:
        """Capture current `.grad` (from truncated BPTT / STE) into the guiding subspace buffer."""
        parts = [
            (torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.detach().float()).reshape(-1)
            for p in self.params
        ]
        vec = torch.cat(parts)
        norm = float(vec.norm().item())
        if math.isfinite(norm) and norm > 1e-8:
            self._surrogates.append((vec / norm).cpu())

    @torch.no_grad()
    def step(self, loss_fn: Callable[[], float], n_pairs: int = 2) -> Tuple[float, float]:
        """Minimize scalar `loss_fn()` using surrogate-guided antithetic search. Returns `(loss_before, loss_after)`."""
        if self.dim == 0:
            v = float(loss_fn())
            return v, v
        device = self.params[0].device
        theta0 = _flatten_params(self.params)
        before = float(loss_fn())

        # Orthonormalize surrogate basis U via reduced QR
        u: Optional[torch.Tensor] = None
        if self._surrogates:
            mat = torch.stack(list(self._surrogates), dim=1).to(device=device, dtype=torch.float32)
            u, _ = torch.linalg.qr(mat, mode="reduced")

        k = 0 if u is None else int(u.shape[1])
        a_scale = self.sigma * math.sqrt((self.alpha if k > 0 else 1.0) / float(self.dim))
        u_scale = self.sigma * math.sqrt((1.0 - self.alpha) / float(max(k, 1))) if k > 0 else 0.0

        grad = torch.zeros_like(theta0)
        n_pairs = max(1, int(n_pairs))
        for _ in range(n_pairs):
            eps_iso = torch.randn(self.dim, generator=self._gen, dtype=torch.float32).to(device)
            eps = a_scale * eps_iso
            if u is not None and k > 0:
                eps_sub = torch.randn(k, generator=self._gen, dtype=torch.float32).to(device)
                eps = eps + u_scale * (u @ eps_sub)

            _load_flat(self.params, theta0 + eps)
            l_pos = float(loss_fn())
            _load_flat(self.params, theta0 - eps)
            l_neg = float(loss_fn())
            grad.add_(eps, alpha=(l_pos - l_neg))

        grad.mul_(self.beta / (2.0 * (self.sigma ** 2) * float(n_pairs)))
        if self._vel is None or self._vel.shape != grad.shape:
            self._vel = grad.clone()
        else:
            self._vel.mul_(self.momentum).add_(grad, alpha=1.0 - self.momentum)

        cand = theta0 - (self.lr * self._vel).clamp(-3.0 * self.sigma, 3.0 * self.sigma)
        _load_flat(self.params, cand)
        after = float(loss_fn())
        return before, after
