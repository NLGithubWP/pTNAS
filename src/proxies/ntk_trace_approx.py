import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd import grad

from proxies.task_adapter import proxy_forward, proxy_loss


class NTKTraceApproxEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor,
                 space_name: str) -> float:
        """
        NTKTrAppx, the approximated trace norm of the neural tangent kernel (NTK), from NASI:
        "NASI: Label- and Data-agnostic Neural Architecture Search at Initialization".
        The gradient of the mini-batch loss replaces the gradients of the single examples.
            1. Run a forward pass on the mini-batch and compute the loss.
            2. Compute the gradient of the loss on each parameter.
            3. The score is the mean squared gradient norm over the parameters, minus the penalty term
               of the paper (its weight mu is 0 here).
        """

        mu = 0
        gap = 0

        # the embedding is not part of the searched architecture
        model_params = [p for n, p in arch.named_parameters() if p is not None and "embedding" not in str(n)]

        # 1. forward and loss
        output_f = proxy_forward(arch, batch_data)
        task_loss = proxy_loss(output_f, batch_labels, space_name)

        # 2. gradient on the parameters
        grads = grad(task_loss, model_params, create_graph=False, allow_unused=True)

        # 3. final score
        score = self.trace_loss(grads, mu, gap)
        return float(np.nan_to_num(score, nan=0.0, posinf=1e8, neginf=-1e8))

    def trace_loss(self, grads, reg_weight, gap) -> float:
        """
        Return trace - reg_weight * relu(trace - gap).

        Args:
            grads: gradient of the loss on each parameter
            reg_weight: mu in the paper
            gap: nu in the paper
        """
        grad_list = [(g ** 2).sum() for g in grads if g is not None]
        avg_eigen = sum(grad_list) / len(grad_list)
        score = avg_eigen - reg_weight * F.relu(avg_eigen - gap)
        return score.item()
