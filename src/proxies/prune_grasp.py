import torch
from torch import autograd, nn

from proxies.p_utils import get_layer_metric_array
from proxies.task_adapter import proxy_forward, proxy_loss


class GraspEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor, space_name: str) -> float:
        """
        GraSP, from the paper "Picking Winning Tickets Before Training by Preserving Gradient Flow".
            1. Run a forward & backward pass to get the gradient g of the loss on each weight.
            2. Run a second pass and compute H * g (H: Hessian) as a Hessian-vector product:
               z = sum(g * grad_f), where g is treated as a constant, then H * g = dz/dw.
            3. The score of a weight is -w * (H * g).
            4. Sum over all weights.
        """

        T = 1  # temperature
        num_iters = 1
        weights = []
        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                weights.append(layer.weight)
                layer.weight.requires_grad_(True)

        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            # 1. first pass: g
            grad_w = None
            for _ in range(num_iters):
                outputs = proxy_forward(arch, batch_data) / T
                loss = proxy_loss(outputs, batch_labels, space_name)
                grad_w_p = autograd.grad(loss, weights, allow_unused=True)
                if grad_w is None:
                    grad_w = list(grad_w_p)
                else:
                    for idx in range(len(grad_w)):
                        grad_w[idx] += grad_w_p[idx]

            # 2. second pass: keep the graph for the Hessian-vector product
            outputs = proxy_forward(arch, batch_data) / T
            loss = proxy_loss(outputs, batch_labels, space_name)
            grad_f = autograd.grad(loss, weights, create_graph=True, allow_unused=True)

        # z = sum(g * grad_f); its backward pass writes H * g into weight.grad
        z, count = 0, 0
        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                if grad_w[count] is not None:
                    z += (grad_w[count].data * grad_f[count]).sum()
                count += 1
        z.backward()

        # 3. score of each weight
        def grasp(layer):
            if layer.weight.grad is not None:
                return -layer.weight.data * layer.weight.grad
            else:
                return torch.zeros_like(layer.weight)

        grads = get_layer_metric_array(arch, grasp, "param")

        # 4. sum over all weights
        score = 0.
        for i in range(len(grads)):
            score += grads[i].detach().cpu().sum().item()
        return score
