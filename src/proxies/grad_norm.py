import torch
from torch import nn

from proxies.p_utils import get_layer_metric_array
from proxies.task_adapter import proxy_forward, proxy_loss


class GradNormEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor,
                 space_name: str) -> float:
        """
        GradNorm, from the paper
        "Keep the Gradients Flowing: Using Gradient Flow to Study Sparse Network Optimization".
            1. Run a forward & backward pass to get the gradient of the loss on each weight.
            2. Compute the L2 norm of the gradient of each layer.
            3. Sum the norms.
        """

        # 1. forward & backward on the mini-batch
        outputs = proxy_forward(arch, batch_data)
        loss = proxy_loss(outputs, batch_labels, space_name)
        loss.backward()

        # 2. gradient norm of each layer
        grad_norm_arr = get_layer_metric_array(
            arch,
            lambda l:
            l.weight.grad.norm() if l.weight.grad is not None else torch.zeros_like(l.weight), mode='param')

        # 3. sum over the layers
        score = 0.
        for i in range(len(grad_norm_arr)):
            score += grad_norm_arr[i].detach().cpu().sum().item()
        return score
