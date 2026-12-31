import types

import torch
import torch.nn.functional as F
from torch import nn

from proxies.p_utils import get_layer_metric_array
from proxies.task_adapter import proxy_forward, proxy_loss


class SnipEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor, space_name: str) -> float:
        """
        SNIP, from the paper "SNIP: Single-shot Network Pruning based on Connection Sensitivity".
            1. Multiply each weight by a mask of ones.
            2. Run a forward & backward pass to get the gradient of the loss on the masks.
            3. Sum the absolute mask gradients.
        """

        # 1. add the masks
        self._update_module_compute(arch)

        # 2. forward & backward on the mini-batch
        outputs = proxy_forward(arch, batch_data)
        loss = proxy_loss(outputs, batch_labels, space_name)
        loss.backward()

        # 3. absolute mask gradients
        def snip(layer):
            if layer.weight_mask.grad is not None:
                return torch.abs(layer.weight_mask.grad)
            else:
                return torch.zeros_like(layer.weight)

        grads_abs = get_layer_metric_array(arch, snip, "param")

        score = 0.
        for i in range(len(grads_abs)):
            score += grads_abs[i].detach().cpu().sum().item()
        return score

    def _update_module_compute(self, arch):
        """Add a mask of ones to each layer and use weight * mask in its forward method."""

        def snip_forward_conv2d(self, x):
            return F.conv2d(x, self.weight * self.weight_mask, self.bias,
                            self.stride, self.padding, self.dilation, self.groups)

        def snip_forward_linear(self, x):
            return F.linear(x, self.weight * self.weight_mask, self.bias)

        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                layer.weight_mask = nn.Parameter(torch.ones_like(layer.weight))
                layer.weight.requires_grad = False

            if isinstance(layer, nn.Conv2d):
                layer.forward = types.MethodType(snip_forward_conv2d, layer)

            if isinstance(layer, nn.Linear):
                layer.forward = types.MethodType(snip_forward_linear, layer)
