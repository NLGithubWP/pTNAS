import torch
from torch import nn

from proxies.p_utils import get_layer_metric_array


class WeightNormEvaluator:

    def evaluate(self, arch: nn.Module, device, batch_data: object, batch_labels: torch.Tensor, space_name: str) -> float:
        """WeightNorm: the sum of the L2 norms of the layer weights. The data are not used."""
        weight_norm_arr = get_layer_metric_array(arch, lambda l: l.weight.norm(), mode="param")

        score = 0.
        for i in range(len(weight_norm_arr)):
            score += weight_norm_arr[i].detach().cpu().sum().item()
        return score
