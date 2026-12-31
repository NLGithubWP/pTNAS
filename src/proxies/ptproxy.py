"""pTProxy, the zero-cost proxy of pTNAS, for models with ReLU activations."""

import math
import time
from functools import partial
from typing import List, Tuple, Optional

import torch
from torch import nn


class IntegratedHook:
    """
    Collects, for each ReLU layer:
      - its output on the original and on the perturbed input (forward passes)
      - V = output * |gradient| on the original input (backward pass)
    """

    def __init__(self):
        self.originals: List[torch.Tensor] = []
        self.perturbations: List[torch.Tensor] = []
        self.Vs: List[torch.Tensor] = []
        self.clean_activation_map = {}
        self.is_perturbed = False

    def forward_hook(self, module: nn.Module, inputs, output: torch.Tensor):
        if isinstance(module, nn.ReLU):
            if self.is_perturbed:
                self.perturbations.append(output)
            else:
                self.originals.append(output)
                self.clean_activation_map[id(module)] = output
        output.register_hook(partial(self.backward_hook, module=module))

    def backward_hook(self, grad: torch.Tensor, module: nn.Module):
        act = self.clean_activation_map[id(module)]
        V = act * grad.abs()
        self.Vs.append(V)

    def trajectory_lengths(self, epsilon: float) -> List[torch.Tensor]:
        """One value per ReLU layer: ||a(x + delta) - a(x)|| / epsilon."""
        return [(p - o).abs().norm() / epsilon
                for o, p in zip(self.originals, self.perturbations)]

    def clear(self):
        self.originals.clear()
        self.perturbations.clear()
        self.Vs.clear()
        self.clean_activation_map.clear()


@torch.no_grad()
def _linearize(model: nn.Module) -> dict:
    """Replace each parameter by its absolute value in place and return the signs."""
    signs = {}
    for name, p in model.named_parameters():
        signs[name] = torch.sign(p)
        p.abs_()
    return signs


@torch.no_grad()
def _nonlinearize(model: nn.Module, signs: dict):
    """Restore the signs taken by _linearize."""
    for name, p in model.named_parameters():
        p.mul_(signs[name])


def _weighted_score_traj_width(traj: List[torch.Tensor], Vs: List[torch.Tensor]) -> torch.Tensor:
    """
    Default recalibration, by depth and width.

    The layer weights are the normalized inverse trajectory lengths, assigned in reverse order
    because `Vs` is filled in the backward pass, i.e. from the last layer to the first.
    """
    if not traj or not Vs:
        return torch.tensor(0.0, device=Vs[0].device) if Vs else torch.tensor(0.0)

    traj_rev = list(reversed(traj))
    inv = [1.0 / (t + 1e-6) for t in traj_rev]
    inv_sum = sum(inv)
    weights = [i / inv_sum for i in inv]
    total = sum(w * V.flatten().sum() * V.shape[1] for w, V in zip(weights, Vs))
    return total


def _weighted_score_traj_only(traj: List[torch.Tensor], Vs: List[torch.Tensor]) -> torch.Tensor:
    """Recalibration by depth only (Table 10)."""
    if not traj or not Vs:
        return torch.tensor(0.0, device=Vs[0].device) if Vs else torch.tensor(0.0)
    traj_rev = list(reversed(traj))
    inv = [1.0 / (t + 1e-6) for t in traj_rev]
    inv_sum = sum(inv)
    weights = [i / inv_sum for i in inv]
    return sum(w * V.flatten().sum() for w, V in zip(weights, Vs))


def _weighted_score_width_only(traj: List[torch.Tensor], Vs: List[torch.Tensor]) -> torch.Tensor:
    """Recalibration by width only (Table 10)."""
    if not Vs:
        return torch.tensor(0.0)
    return sum(V.flatten().sum() * V.shape[1] for V in Vs) / 10.0


@torch.no_grad()
def _assert_has_attr(obj, name: str):
    if not hasattr(obj, name):
        raise ValueError(f"need {name}, but the object {obj} does not have it.")


def ptproxy_score(
        arch: nn.Module,
        batch_data: torch.Tensor,
        device: str = "cpu",
        *,
        use_wo_embedding: bool = False,
        linearize_target: Optional[nn.Module] = None,
        epsilon: float = 1e-5,
        weight_mode: str = "traj_width",
        use_fp64: bool = False,
        respect_input: bool = False,
) -> Tuple[float, float]:
    """
    Compute the pTProxy score of an untrained architecture.

    Args:
        arch: model to be scored
        batch_data: input batch; only its shape is used unless respect_input is True
        device: "cpu" or "cuda:X"
        use_wo_embedding: call arch.forward_wo_embedding instead of arch.forward
        linearize_target: submodule whose parameters are replaced by their absolute values (None = all of arch)
        epsilon: size of the input perturbation
        weight_mode: recalibration, "traj_width" (depth and width, default), "traj" (depth) or "width"
        use_fp64: use double precision for the input
        respect_input: use batch_data itself instead of an all-ones input

    Returns:
        (score, elapsed seconds)
    """
    assert isinstance(arch, nn.Module)
    arch = arch.to(device)

    x = batch_data.to(device) if respect_input else torch.ones_like(batch_data).to(device)
    dtype = torch.float64 if use_fp64 else torch.float32

    if use_wo_embedding:
        _assert_has_attr(arch, "forward_wo_embedding")
        fwd = arch.forward_wo_embedding
    else:
        fwd = arch.forward

    target = linearize_target if linearize_target is not None else arch

    arch.eval()  # disable Dropout; BN uses running stats
    arch.zero_grad(set_to_none=True)

    # 1) Absolute values of the parameters, so that positive and negative paths do not cancel out
    signs = _linearize(target)

    # 2) Hooks on all ReLU layers
    hook_obj = IntegratedHook()
    handles: List[torch.utils.hooks.RemovableHandle] = []
    try:
        for m in arch.modules():
            if isinstance(m, nn.ReLU):
                handles.append(m.register_forward_hook(hook_obj.forward_hook))

        # 3) Two forward passes: original x and perturbed x + δ, δ ~ N(0, I) * epsilon
        x = x.to(dtype)
        delta_x = torch.randn_like(x) * epsilon

        if "cuda" in device:
            torch.cuda.synchronize()
        t0 = time.time()

        hook_obj.is_perturbed = False
        out = fwd(x)  # collects a(x)

        hook_obj.is_perturbed = True
        _ = fwd(x + delta_x)  # collects a(x + δ)

        # 4) Trajectory length of each layer: ||a(x + δ) - a(x)|| / epsilon
        traj = hook_obj.trajectory_lengths(epsilon)

        # 5) One backward pass, the hooks collect V = a(x) * |gradient|
        torch.sum(out).backward()

        # 6) Recalibrated sum over the layers
        if weight_mode == "traj":
            total = _weighted_score_traj_only(traj, hook_obj.Vs)
        elif weight_mode == "width":
            total = _weighted_score_width_only(traj, hook_obj.Vs)
        else:  # "traj_width"
            total = _weighted_score_traj_width(traj, hook_obj.Vs)

        if "cuda" in device:
            torch.cuda.synchronize()
        t1 = time.time()

        # 7) Replace nan and inf
        score = float(total.detach().item())
        if not math.isfinite(score):
            score = 1e8 if score > 0 else -1e8

        return score, (t1 - t0)

    finally:
        for h in handles:
            h.remove()
        hook_obj.clear()
        _nonlinearize(target, signs)
