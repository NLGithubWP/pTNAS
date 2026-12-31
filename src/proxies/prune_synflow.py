import torch
from torch import nn

from proxies.p_utils import get_layer_metric_array
from proxies.task_adapter import proxy_forward, synflow_input
from common.constant import Config


class SynFlowEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor,
                 space_name: str) -> float:
        """
        SynFlow, from the paper
        "Pruning neural networks without any data by iteratively conserving synaptic flow".
            1. Replace each parameter by its absolute value.
            2. Run a forward pass on a single all-ones input.
            3. R = sum(output), then run a backward pass on R.
            4. The score of a weight is |w * dR/dw|.
            5. Sum over all weights.
        It uses no data and only one example.
        """

        # take the absolute values, return the signs
        @torch.no_grad()
        def linearize(arch):
            signs = {}
            for name, param in arch.state_dict().items():
                signs[name] = torch.sign(param)
                param.abs_()
            return signs

        # restore the signs
        @torch.no_grad()
        def nonlinearize(arch, signs):
            for name, param in arch.state_dict().items():
                if 'weight_mask' not in name:
                    param.mul_(signs[name])

        was_training = arch.training
        arch.eval()

        try:
            # 1. absolute values, in double precision to avoid overflow
            if space_name == Config.MLPSP:
                signs = linearize(arch.mlp)
                arch.mlp.double()
            else:
                signs = linearize(arch)
                arch.double()

            flow_input = synflow_input(batch_data).to(next(arch.parameters()).device).double()

            # 2. forward
            if space_name == Config.MLPSP:
                output = arch.forward_wo_embedding(flow_input)
            else:
                output = proxy_forward(arch, flow_input)

            # 3. backward on R = sum(output)
            torch.sum(output).backward()

            # 4. score of each weight
            def synflow(layer):
                if layer.weight.grad is not None:
                    return torch.abs(layer.weight * layer.weight.grad)
                else:
                    return torch.zeros_like(layer.weight)

            grads_abs = get_layer_metric_array(arch, synflow, "param")

            # 5. sum over all weights
            score = sum([grad.sum() for grad in grads_abs])
            return float(score)
        finally:
            if space_name == Config.MLPSP:
                nonlinearize(arch.mlp, signs)
                arch.mlp = arch.mlp.float()
            else:
                nonlinearize(arch, signs)
                arch.float()
            arch.train(was_training)
