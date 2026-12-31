"""
Per-example gradients from a single backward pass, used by the NTK proxies.
Adapted from https://github.com/cybertronai/autograd-hacks

Usage:
    add_hooks(model)
    loss(model(x)).backward()
    compute_grad1(model)      # saves the gradient of each example in param.grad1
    clear_backprops(model)
    remove_hooks(model)

Notation in the code:
    n: batch size
    A: activations, the inputs of a layer
    B: backprops, the gradients with respect to the output of a layer
"""

from typing import List

import torch
import torch.nn as nn


_supported_layers = ['Linear', 'Conv2d']


def add_hooks(model: nn.Module) -> None:
    """
    Add hooks that save, for each supported layer, the input in layer.activations (forward pass)
    and the output gradient in layer.backprops_list (backward pass).
    """
    handles = []
    for layer in model.modules():
        if _layer_type(layer) in _supported_layers:
            handles.append(layer.register_forward_hook(_capture_activations))
            handles.append(layer.register_full_backward_hook(_capture_backprops))

    model.__dict__.setdefault('autograd_hacks_hooks', []).extend(handles)


def remove_hooks(model: nn.Module) -> None:
    """Remove the hooks added by add_hooks(model)."""
    if not hasattr(model, 'autograd_hacks_hooks'):
        print("Warning, asked to remove hooks, but no hooks found")
    else:
        for handle in model.autograd_hacks_hooks:
            handle.remove()
        del model.autograd_hacks_hooks


def _layer_type(layer: nn.Module) -> str:
    return layer.__class__.__name__


def _capture_activations(layer: nn.Module, input: List[torch.Tensor], output: torch.Tensor):
    """Save the layer input into layer.activations in the forward pass."""
    if isinstance(input, tuple):
        input = input[0]
    setattr(layer, "activations", input.detach())


def _capture_backprops(layer: nn.Module, _input, output):
    """Append the output gradient to layer.backprops_list in the backward pass."""
    if not hasattr(layer, 'backprops_list'):
        setattr(layer, 'backprops_list', [])
    layer.backprops_list.append(output[0].detach())


def clear_backprops(model: nn.Module) -> None:
    """Delete layer.backprops_list in every layer."""
    for layer in model.modules():
        if hasattr(layer, 'backprops_list'):
            del layer.backprops_list


def compute_grad1(model: nn.Module, loss_type: str = 'mean') -> None:
    """
    Compute per-example gradients and save them in param.grad1. Call it after loss.backward().

    Args:
        model: model with hooks added by add_hooks(model)
        loss_type: "mean" or "sum", how the loss was reduced over the batch
    """
    assert loss_type in ('sum', 'mean')
    for layer in model.modules():
        layer_type = _layer_type(layer)
        if (layer_type not in _supported_layers) or \
                (not hasattr(layer, 'activations')) or \
                (not hasattr(layer, 'backprops_list')):
            continue

        assert len(layer.backprops_list) == 1, "Multiple backprops detected, call clear_backprops(model) first"
        A = layer.activations
        n = A.shape[0]
        if loss_type == 'mean':
            B = layer.backprops_list[0] * n
        else:
            B = layer.backprops_list[0]

        if layer_type == 'Linear':
            # y = wx + b, so dL/dw = dL/dy * x and dL/db = dL/dy
            if A.ndim == 2 and B.ndim == 2:
                grad1 = torch.einsum('ni,nj->nij', B, A)
            else:
                # extra token dimension (attention blocks): sum over the tokens
                A_flat = A.reshape(n, -1, A.shape[-1])
                B_flat = B.reshape(n, -1, B.shape[-1])
                grad1 = torch.einsum('bto,bti->boi', B_flat, A_flat)
            setattr(layer.weight, 'grad1', grad1)
            if layer.bias is not None:
                if B.ndim == 2:
                    bias_grad1 = B
                else:
                    bias_grad1 = B.reshape(n, -1, B.shape[-1]).sum(dim=1)
                setattr(layer.bias, 'grad1', bias_grad1)

        elif layer_type == 'Conv2d':
            # [n, c, h, w] -> [n, c * k_h * k_w, number of positions]
            A = torch.nn.functional.unfold(
                A,
                layer.kernel_size,
                dilation=layer.dilation,
                padding=layer.padding,
                stride=layer.stride)

            B = B.reshape(n, -1, A.shape[-1])

            # one more dimension for the groups: [n, groups, channels per group, positions]
            grad1 = torch.einsum(
                'icjk,iclk->icjl',
                B.reshape(n, layer.groups, B.shape[1] // layer.groups, -1),
                A.reshape(n, layer.groups, A.shape[1] // layer.groups, -1))
            shape = [n] + list(layer.weight.shape)
            setattr(layer.weight, 'grad1', grad1.reshape(shape))
            if layer.bias is not None:
                setattr(layer.bias, 'grad1', torch.sum(B, dim=2))

        torch.cuda.empty_cache()
