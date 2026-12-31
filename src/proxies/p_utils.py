"""Helpers shared by the proxies."""

from collections.abc import Callable

import torch
import torch.nn as nn


def get_layer_metric_array(net, metric: Callable, mode: str):
    """
    Apply `metric` to every convolutional and linear layer.

    Args:
        net: architecture
        metric: function called with a layer
        mode: "channel" or "param"; "channel" skips the layers marked with `dont_ch_prune`

    Returns:
        The list of the results, one per layer
    """
    metric_array = []
    for layer in net.modules():
        if mode == 'channel' and hasattr(layer, 'dont_ch_prune'):
            continue
        if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
            metric_array.append(metric(layer))

    return metric_array


def reshape_elements(elements, shapes, device):
    """Expand each per-channel value to the given shape, e.g. to all weights of the channel."""
    def broadcast_val(elements, shapes):
        ret_grads = []
        for e, sh in zip(elements, shapes):
            ret_grads.append(torch.stack([torch.Tensor(sh).fill_(v) for v in e], dim=0).to(device))
        return ret_grads

    if type(elements[0]) == list:
        outer = []
        for e, sh in zip(elements, shapes):
            outer.append(broadcast_val(e, sh))
        return outer
    else:
        return broadcast_val(elements, shapes)
