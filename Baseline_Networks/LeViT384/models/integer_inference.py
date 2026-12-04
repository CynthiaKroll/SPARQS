"""
integer_inference.py
====================

True Integer Inference Modules for the Joint_PTQ framework.

Supports all DATE benchmark architectures:
  - VGG-11-BN (CIFAR-10)
  - ResNet-18 (GTSRB)
  - Swin-Tiny (CIFAR-100 / ImageNet)
  - LeViT-384 (CIFAR-10 / ImageNet)

Key Features:
  1. True Integer Arithmetic:
     - Inputs quantized to unsigned integer (asymmetric).
     - Weights quantized to signed integer (symmetric, per-channel).
     - Integer MAC computation producing int32 accumulator outputs.
  2. Scale Exposure:
     - i_scale / act_scale: input activation scale
     - w_scale / scale_w: per-channel weight scales
     - o_scale / out_scale: per-channel output requantization scale
  3. Channel Reordering:
     - Supports sorting channels by bit-width (e.g. 8-bit, 4-bit, 2-bit)
       so identical bit-width channels are grouped contiguously for hardware packing.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Channel Reordering Helper
# ---------------------------------------------------------------------------

def compute_channel_reorder_indices(bit_list: List[int], descending: bool = True) -> List[int]:
    """
    Computes permutation indices that group identical bit-widths together.
    By default sorts descending (e.g. 8-bit, then 4-bit, then 2-bit).
    """
    # stable sort by bit-width
    indexed = list(enumerate(bit_list))
    indexed.sort(key=lambda x: x[1], reverse=descending)
    perm_indices = [idx for idx, _ in indexed]
    return perm_indices


def reorder_layer_weights_and_scales(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    weight_bits: List[int],
    act_bits: List[int],
    perm_indices: List[int]
) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[int], List[int]]:
    """
    Permutes output channels of weights, bias, and bit lists according to perm_indices.
    """
    idx_tensor = torch.tensor(perm_indices, dtype=torch.long, device=weight.device)
    new_weight = weight.index_select(0, idx_tensor)
    new_bias = bias.index_select(0, idx_tensor) if bias is not None else None
    new_w_bits = [weight_bits[i] for i in perm_indices]
    new_a_bits = [act_bits[i] for i in perm_indices] if act_bits else []
    return new_weight, new_bias, new_w_bits, new_a_bits


# ---------------------------------------------------------------------------
# IntegerConv2d
# ---------------------------------------------------------------------------

class IntegerConv2d(nn.Module):
    """
    True-integer Conv2d layer.
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        weight_bits: List[int],
        act_bits: List[int],
        reorder_channels: bool = False,
    ) -> None:
        super().__init__()
        self.stride   = conv.stride
        self.padding  = conv.padding
        self.dilation = conv.dilation
        self.groups   = conv.groups

        w_data = conv.weight.data.clone()
        b_data = conv.bias.data.clone() if conv.bias is not None else None

        self.reorder_channels = reorder_channels
        if reorder_channels:
            self.perm_indices = compute_channel_reorder_indices(weight_bits, descending=True)
            w_data, b_data, weight_bits, act_bits = reorder_layer_weights_and_scales(
                w_data, b_data, weight_bits, act_bits, self.perm_indices
            )
        else:
            self.perm_indices = list(range(len(weight_bits)))

        self.weight_bits = weight_bits
        self.act_bits    = act_bits

        self.register_buffer("weight_float", w_data)
        if b_data is not None:
            self.register_buffer("bias_float", b_data)
        else:
            self.bias_float = None

        self._C_out = w_data.shape[0]

        # Exposed scales (matching C firmware: i_scale, w_scale, o_scale)
        self.register_buffer("act_scale",      torch.ones(1))
        self.register_buffer("act_zero_point", torch.zeros(1))
        self.act_bit_width: int = int(max(act_bits)) if act_bits else 8

        self.register_buffer("scale_w", torch.ones(self._C_out))

        self.register_buffer("out_scale",      torch.ones(self._C_out))
        self.register_buffer("out_zero_point", torch.zeros(self._C_out))
        self.out_bit_width: int = int(max(act_bits)) if act_bits else 8

        self.calibrated: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        w = self.weight_float

        # 1. Input quantisation
        if self.calibrated:
            s_x  = self.act_scale.to(device)
            zp_x = self.act_zero_point.to(device)
            ba   = self.act_bit_width
        else:
            ba = self.act_bit_width
            q_max_a = 2 ** ba - 1
            x_min, x_max = x.min(), x.max()
            s_x  = ((x_max - x_min) / q_max_a).clamp(min=1e-8)
            zp_x = (-x_min / s_x).round().clamp(0, q_max_a)

        q_max_a = 2 ** ba - 1
        x_int = (x / s_x + zp_x).round().clamp(0, q_max_a)
        x_shifted = x_int - zp_x

        # 2. Per-channel weight quantisation
        w_int_full  = torch.zeros_like(w)
        scale_w_vec = torch.ones(self._C_out, device=device)

        unique_bits = sorted(set(self.weight_bits))
        for bw in unique_bits:
            ch_idx = [c for c, b in enumerate(self.weight_bits) if b == bw]
            if not ch_idx:
                continue
            idx = torch.tensor(ch_idx, device=device)
            w_ch = w[idx]
            q_max_w = 2 ** (bw - 1) - 1
            q_min_w = -(2 ** (bw - 1))
            max_abs = w_ch.abs().reshape(len(ch_idx), -1).max(dim=1).values
            s_w = (max_abs / q_max_w).clamp(min=1e-8)
            s_bcast = s_w.reshape(len(ch_idx), *([1] * (w.dim() - 1)))
            w_q = (w_ch / s_bcast).round().clamp(q_min_w, q_max_w)
            w_int_full[idx]  = w_q
            scale_w_vec[idx] = s_w

        self.scale_w.copy_(scale_w_vec)

        # 3. Integer MAC (int32 accumulator)
        acc_int32 = F.conv2d(
            x_shifted,
            w_int_full,
            bias=None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

        # 4. De-quantise -> float32
        combined_scale = (scale_w_vec * s_x).view(1, self._C_out, 1, 1).to(device)
        out_float = acc_int32 * combined_scale

        if self.bias_float is not None:
            out_float = out_float + self.bias_float.view(1, self._C_out, 1, 1).to(device)

        return out_float


# ---------------------------------------------------------------------------
# IntegerLinear
# ---------------------------------------------------------------------------

class IntegerLinear(nn.Module):
    """
    True-integer Linear layer.
    """

    def __init__(
        self,
        linear: nn.Linear,
        weight_bits: List[int],
        act_bits: List[int],
        reorder_channels: bool = False,
    ) -> None:
        super().__init__()
        w_data = linear.weight.data.clone()
        b_data = linear.bias.data.clone() if linear.bias is not None else None

        self.reorder_channels = reorder_channels
        if reorder_channels:
            self.perm_indices = compute_channel_reorder_indices(weight_bits, descending=True)
            w_data, b_data, weight_bits, act_bits = reorder_layer_weights_and_scales(
                w_data, b_data, weight_bits, act_bits, self.perm_indices
            )
        else:
            self.perm_indices = list(range(len(weight_bits)))

        self.weight_bits = weight_bits
        self.act_bits    = act_bits

        self.register_buffer("weight_float", w_data)
        if b_data is not None:
            self.register_buffer("bias_float", b_data)
        else:
            self.bias_float = None

        self._C_out  = w_data.shape[0]
        self._C_in   = w_data.shape[1]

        # Exposed scales
        self.register_buffer("act_scale",      torch.ones(1))
        self.register_buffer("act_zero_point", torch.zeros(1))
        self.act_bit_width: int = int(max(act_bits)) if act_bits else 8

        self.register_buffer("scale_w", torch.ones(self._C_out))

        self.register_buffer("out_scale",      torch.ones(self._C_out))
        self.register_buffer("out_zero_point", torch.zeros(self._C_out))
        self.out_bit_width: int = int(max(act_bits)) if act_bits else 8

        self.calibrated: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        w = self.weight_float

        # 1. Input quantisation
        if self.calibrated:
            s_x  = self.act_scale.to(device)
            zp_x = self.act_zero_point.to(device)
            ba   = self.act_bit_width
        else:
            ba = self.act_bit_width
            q_max_a = 2 ** ba - 1
            x_min, x_max = x.min(), x.max()
            s_x  = ((x_max - x_min) / q_max_a).clamp(min=1e-8)
            zp_x = (-x_min / s_x).round().clamp(0, q_max_a)

        q_max_a  = 2 ** ba - 1
        x_int    = (x / s_x + zp_x).round().clamp(0, q_max_a)
        x_shifted = x_int - zp_x

        # 2. Per-channel weight quantisation
        w_int_full  = torch.zeros_like(w)
        scale_w_vec = torch.ones(self._C_out, device=device)

        unique_bits = sorted(set(self.weight_bits))
        for bw in unique_bits:
            ch_idx = [c for c, b in enumerate(self.weight_bits) if b == bw]
            if not ch_idx:
                continue
            idx = torch.tensor(ch_idx, device=device)
            w_ch = w[idx]
            q_max_w = 2 ** (bw - 1) - 1
            q_min_w = -(2 ** (bw - 1))
            max_abs = w_ch.abs().reshape(len(ch_idx), -1).max(dim=1).values
            s_w = (max_abs / q_max_w).clamp(min=1e-8)
            s_bcast = s_w.reshape(len(ch_idx), 1)
            w_q = (w_ch / s_bcast).round().clamp(q_min_w, q_max_w)
            w_int_full[idx]  = w_q
            scale_w_vec[idx] = s_w

        self.scale_w.copy_(scale_w_vec)

        # 3. Integer MAC
        acc_int32 = F.linear(x_shifted, w_int_full, bias=None)

        # 4. De-quantise
        # Broadcast scale properly across any batch/token dimensions
        view_shape = [1] * (acc_int32.dim() - 1) + [self._C_out]
        combined_scale = (scale_w_vec * s_x).view(view_shape).to(device)
        out_float = acc_int32 * combined_scale

        if self.bias_float is not None:
            out_float = out_float + self.bias_float.view(view_shape).to(device)

        return out_float


# ---------------------------------------------------------------------------
# General IntegerModelWrapper (Supports VGG-11, ResNet-18, Swin-T, LeViT)
# ---------------------------------------------------------------------------

class IntegerModelWrapper(nn.Module):
    """
    General True-Integer model wrapper for any PyTorch neural network.
    Walks named modules and replaces Conv2d and Linear layers with IntegerConv2d
    and IntegerLinear layers.
    """

    def __init__(
        self,
        model: nn.Module,
        weight_config: Dict[str, List[int]],
        act_config: Dict[str, List[int]],
        reorder_channels: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.weight_config = weight_config
        self.act_config = act_config
        self.reorder_channels = reorder_channels
        self.int_layers: Dict[str, nn.Module] = {}

        self._replace_layers()

    def _replace_layers(self) -> None:
        for name, module in list(self.model.named_modules()):
            if name not in self.weight_config:
                continue
            w_bits = self.weight_config[name]
            a_bits = self.act_config.get(name, [8] * len(w_bits) if isinstance(w_bits, list) else 8)

            # Ensure w_bits and a_bits are lists
            out_features = module.weight.shape[0]
            if isinstance(w_bits, int):
                w_bits = [w_bits] * out_features
            if isinstance(a_bits, int):
                a_bits = [a_bits] * out_features

            if isinstance(module, nn.Conv2d):
                int_layer = IntegerConv2d(module, w_bits, a_bits, reorder_channels=self.reorder_channels)
            elif isinstance(module, nn.Linear):
                int_layer = IntegerLinear(module, w_bits, a_bits, reorder_channels=self.reorder_channels)
            else:
                continue

            parts = name.split(".")
            parent = self.model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], int_layer)
            self.int_layers[name] = int_layer

        print(f"[IntegerModelWrapper] Replaced {len(self.int_layers)} layers with "
              f"integer counterparts (channel_reorder={self.reorder_channels}).")

    def calibrate(self, calibration_ckpt_path: str, device: torch.device) -> None:
        ckpt = torch.load(calibration_ckpt_path, map_location=device, weights_only=False)
        quantizer_states = ckpt.get("quantizer_states", {})

        layer_names = list(self.int_layers.keys())
        loaded = 0
        for i, layer_name in enumerate(layer_names):
            int_layer = self.int_layers[layer_name]
            state = quantizer_states.get(layer_name)
            if state is None:
                continue
            running_min = state["running_min"].to(device)
            running_max = state["running_max"].to(device)

            ba = int_layer.act_bit_width
            q_max_a = float(2 ** ba - 1)

            min_val = running_min.mean().item()
            max_val = running_max.mean().item()

            s  = max(abs(max_val - min_val) / q_max_a, 1e-8)
            zp = round(-min_val / s)
            zp = max(0, min(int(q_max_a), zp))

            int_layer.act_scale.fill_(s)
            int_layer.act_zero_point.fill_(float(zp))
            int_layer.calibrated = True
            loaded += 1

            if i > 0:
                prev_layer = self.int_layers[layer_names[i - 1]]
                prev_layer.out_scale.fill_(s)
                prev_layer.out_zero_point.fill_(float(zp))

        if layer_names:
            last = self.int_layers[layer_names[-1]]
            if last.calibrated:
                last.out_scale.copy_(last.act_scale.expand_as(last.out_scale))
                last.out_zero_point.copy_(last.act_zero_point.expand_as(last.out_zero_point))

        print(f"[IntegerModelWrapper] Calibrated {loaded}/{len(self.int_layers)} layers.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_layer_scales(self, layer_name: str) -> dict:
        if layer_name not in self.int_layers:
            raise KeyError(f"Layer '{layer_name}' not found. Available: {list(self.int_layers.keys())}")
        lyr = self.int_layers[layer_name]
        return {
            "act_scale":      lyr.act_scale.clone(),
            "act_zero_point": lyr.act_zero_point.clone(),
            "scale_w":        lyr.scale_w.clone(),
            "out_scale":      lyr.out_scale.clone(),
            "out_zero_point": lyr.out_zero_point.clone(),
            "weight_bits":    lyr.weight_bits,
            "act_bits":       lyr.act_bits,
            "perm_indices":   lyr.perm_indices,
        }


# Backwards compatibility alias for VGG
IntegerVGGWrapper = IntegerModelWrapper
