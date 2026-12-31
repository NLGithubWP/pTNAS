import numpy as np
import torch
from torch import nn

from proxies.task_adapter import activation_module_types, proxy_batch_size, proxy_forward


class NWTEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor,
                 space_name: str) -> float:
        """
        NASWOT, from the paper "Neural Architecture Search without Training".
            1. For each example, get the binary code of each activation layer: 1 where the input is > 0.
            2. K[i, j] = the number of units where the codes of examples i and j agree.
            3. The score is log|det K|.
        """

        handles = []

        def counting_forward_hook(module, inp, out):
            if isinstance(inp, tuple):
                inp = inp[0]
            inp = inp.reshape(inp.size(0), -1)
            x = (inp > 0).float()
            K = x @ x.t()
            K2 = (1. - x) @ (1. - x.t())
            arch.K = arch.K + K.cpu().numpy() + K2.cpu().numpy()

        batch_size = proxy_batch_size(batch_data)
        arch.K = np.zeros((batch_size, batch_size), dtype=np.float64)

        try:
            for module in arch.modules():
                if isinstance(module, activation_module_types()):
                    handles.append(module.register_forward_hook(counting_forward_hook))

            proxy_forward(arch, batch_data)
            arch.K = arch.K + np.eye(batch_size, dtype=np.float64) * 1e-6
            _, ld = np.linalg.slogdet(arch.K)
            return float(ld)
        finally:
            for handle in handles:
                handle.remove()
