import torch
from torch import nn

from proxies.autograd_hacks import add_hooks, clear_backprops, compute_grad1, remove_hooks
from proxies.task_adapter import proxy_batch_size, proxy_forward, proxy_loss


class NTKTraceEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor,
                 space_name: str) -> float:
        """
        NTKTrace, the trace norm of the neural tangent kernel (NTK), from NASI:
        "NASI: Label- and Data-agnostic Neural Architecture Search at Initialization".
            1. Run a forward pass on the mini-batch.
            2. Run a backward pass on the summed loss.
            3. Compute the gradient of each example, a matrix of [batch size, number of parameters].
            4. NTK = grads * grads^T, a matrix of [batch size, batch size].
            5. The score is sqrt(trace norm of the NTK / batch size).
        """

        batch_size = proxy_batch_size(batch_data)

        add_hooks(arch)

        # 1. forward
        outputs = proxy_forward(arch, batch_data)

        # 2. backward
        loss = proxy_loss(outputs, batch_labels, space_name, reduction='sum')
        loss.backward()

        # 3. gradient of each example
        compute_grad1(arch, loss_type='sum')
        grads = [param.grad1.flatten(start_dim=1) for param in arch.parameters() if hasattr(param, 'grad1')]
        clear_backprops(arch)

        # 4. NTK, summed over the layers
        ntk = torch.zeros(batch_size, batch_size).to(device)
        for ele in grads:
            ntk += torch.matmul(ele, ele.t())
        ntk = ntk.detach()
        del grads
        torch.cuda.empty_cache()

        # 5. the NTK is symmetric and positive semi-definite, so its trace norm is the sum of the eigenvalues
        eigenvalues, _ = torch.linalg.eigh(ntk)

        trace_norm = eigenvalues.cpu().sum().item()
        score = trace_norm / batch_size
        score = score ** 0.5 if score >= 0 else -((-score) ** 0.5)

        # free the GPU memory
        del eigenvalues
        del ntk
        torch.cuda.empty_cache()
        remove_hooks(arch)
        return float(score)
