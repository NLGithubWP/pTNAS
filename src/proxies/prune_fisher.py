import types

import torch
import torch.nn.functional as F
from torch import nn

from proxies.p_utils import get_layer_metric_array, reshape_elements
from proxies.task_adapter import proxy_forward, proxy_loss


class FisherEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor, space_name: str) -> float:
        """
        Fisher, from the paper "Faster gaze prediction with dense networks and Fisher pruning".
            1. Run a forward & backward pass and record the output of each layer and its gradient.
            2. Fisher value of a channel = 0.5 * mean over the batch of (output * gradient)^2.
            3. Give this value to all weights of the channel and sum over all weights.
        """

        # Fisher values belong to channels, not to single weights
        mode = "channel"

        self._update_module_compute(arch)

        # 1. forward & backward
        outputs = proxy_forward(arch, batch_data)
        loss = proxy_loss(outputs, batch_labels, space_name)
        loss.backward()

        # 2. Fisher value of each channel
        def fisher(layer):
            if layer.fisher is not None:
                return torch.abs(layer.fisher.detach())
            else:
                return torch.zeros(layer.weight.shape[0])  # one value per channel

        grads_abs_ch = get_layer_metric_array(arch, fisher, mode)

        # 3. give the channel value to all weights of the channel, then sum
        shapes = get_layer_metric_array(arch, lambda l: l.weight.shape[1:], mode)

        grads_abs = reshape_elements(grads_abs_ch, shapes, device)

        score = 0.
        for i in range(len(grads_abs)):
            score += grads_abs[i].detach().cpu().sum().item()
        return score

    def _update_module_compute(self, arch):
        """Replace the forward method of each layer and add the hook that computes its Fisher values."""

        def fisher_forward_conv2d(self, x):
            x = F.conv2d(x, self.weight, self.bias, self.stride,
                         self.padding, self.dilation, self.groups)
            # the hook is on this identity op, so it sees the gradient of the layer output
            self.act = self.dummy(x)
            return self.act

        def fisher_forward_linear(self, x):
            x = F.linear(x, self.weight, self.bias)
            self.act = self.dummy(x)
            return self.act

        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                layer.fisher = None
                layer.act = 0.
                layer.dummy = nn.Identity()

                if isinstance(layer, nn.Conv2d):
                    layer.forward = types.MethodType(fisher_forward_conv2d, layer)
                if isinstance(layer, nn.Linear):
                    layer.forward = types.MethodType(fisher_forward_linear, layer)

                def hook_factory(layer):
                    def hook(module, grad_input, grad_output):
                        act = layer.act.detach()
                        grad = grad_output[0].detach()
                        if len(act.shape) > 2:
                            g_nk = torch.sum((act * grad), list(range(2, len(act.shape))))
                        else:
                            g_nk = act * grad
                        del_k = g_nk.pow(2).mean(0).mul(0.5)
                        if layer.fisher is None:
                            layer.fisher = del_k
                        else:
                            layer.fisher += del_k
                        # avoids a memory leak, see
                        # https://discuss.pytorch.org/t/memory-leak-when-using-forward-hook-and-backward-hook-simultaneously/27555
                        del layer.act

                    return hook

                layer.dummy.register_full_backward_hook(hook_factory(layer))
