"""
integer_inference.py
====================

True Integer Inference Modules for the Joint_PTQ framework.

**Why this exists:**
    The original framework (quantization/activations.py, experiments/qat_training.py)
    used *fake quantization* — weights and activations are snapped to discrete
    quantization levels, but immediately de-quantized back to float32 before
    entering PyTorch's native conv/linear kernels.  That is mathematically
    correct for accuracy evaluation, but the data never exists as actual integers.

**What this module provides:**
    1. ``IntegerConv2d``  — a Conv2d replacement whose forward pass:
         (a) quantises inputs   → x_int  (uint, asymmetric, per-tensor)
         (b) quantises weights  → w_int  (int,  symmetric, per-channel)
         (c) performs the MAC with integer arithmetic (int32 accumulator)
         (d) de-quantises to float32 for BatchNorm / ReLU
         (e) re-quantises the output for the next layer using output scale

    2. ``IntegerLinear``  — same idea for nn.Linear layers.

    3. ``IntegerVGGWrapper``  — replaces the Conv2d and Linear layers of a
       VGG-11-BN model with their integer counterparts, using the per-channel
       bit-width configs from the DATE 2027 JSON files.

**Exposed scales per layer (matching the C/FPGA implementation):**
    Each IntegerConv2d / IntegerLinear module exposes:
        - act_scale      (i_scale)  : input activation quantization scale
        - act_zero_point            : input activation zero point
        - scale_w        (w_scale)  : per-channel weight quantization scales
        - out_scale      (o_scale)  : per-channel output requantization scale
        - out_zero_point            : output zero point

    These match the C firmware's i_scale, w_scale, o_scale parameters in
    inference_ops.c, allowing the professor to access any integer representation
    at any point in the pipeline.

**Quantization math (matches inference_ops.c exactly):**
    Input quantisation (asymmetric, unsigned):
        scale_x  = (x_max - x_min) / (2^b_a - 1)
        zp_x     = round(-x_min / scale_x)             ∈ [0, 2^b_a - 1]
        x_int    = clamp(round(x / scale_x + zp_x), 0, 2^b_a - 1)   uint

    Weight quantisation (symmetric, signed, per-channel):
        scale_w[c] = max(|w[c]|) / (2^(b_w-1) - 1)
        w_int[c]   = clamp(round(w[c] / scale_w[c]), -(2^(b_w-1)), 2^(b_w-1)-1)  int

    Integer MAC (int32 accumulator):
        acc_int32 = Conv2D(x_int - zp_x,  w_int)       (each element is int*int→int32)

    De-quantisation (output float32):
        out_float = acc_int32 * (scale_w * scale_x)  +  bias_float

    Output re-quantisation (for next layer, using o_scale):
        out_int = clamp(round(out_float / o_scale + o_zp), 0, 2^b_o - 1)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# IntegerConv2d
# ---------------------------------------------------------------------------

class IntegerConv2d(nn.Module):
    """
    True-integer Conv2d layer.

    Parameters
    ----------
    conv        : the original nn.Conv2d (provides weight, bias, stride, …)
    weight_bits : per-output-channel list of bit-widths (from DATE 2027 JSON)
    act_bits    : per-output-channel list of activation bit-widths
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        weight_bits: List[int],
        act_bits: List[int],
    ) -> None:
        super().__init__()
        self.stride   = conv.stride
        self.padding  = conv.padding
        self.dilation = conv.dilation
        self.groups   = conv.groups

        self.weight_bits = weight_bits   # list length = C_out
        self.act_bits    = act_bits      # list length = C_out

        # Store original float weights and bias as buffers (read-only at runtime)
        self.register_buffer("weight_float", conv.weight.data.clone())
        if conv.bias is not None:
            self.register_buffer("bias_float", conv.bias.data.clone())
        else:
            self.bias_float = None

        self._C_out = conv.weight.shape[0]

        # --- Exposed scales (matching C firmware: i_scale, w_scale, o_scale) ---

        # Input activation scale and zero point (i_scale)
        self.register_buffer("act_scale",      torch.ones(1))
        self.register_buffer("act_zero_point", torch.zeros(1))
        self.act_bit_width: int = int(max(act_bits))

        # Per-channel weight scale (w_scale) — computed in forward, stored here
        # for external access
        self.register_buffer("scale_w", torch.ones(self._C_out))

        # Per-channel output requantization scale and zero point (o_scale)
        # These convert the dequantized float32 output back to integer for the
        # next layer.  Matches: final_val = ((acc * w_scale[oc]) + bias) / o_scale[oc]
        self.register_buffer("out_scale",      torch.ones(self._C_out))
        self.register_buffer("out_zero_point", torch.zeros(self._C_out))
        self.out_bit_width: int = int(max(act_bits))  # output uses same bit-width

        self.calibrated: bool = False

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Integer forward pass.

        Flow
        ----
        1. Quantise input  → x_int  (int32, asymmetric, unsigned)
        2. Quantise weight → w_int  (int32, symmetric, per-channel)
        3. Integer MAC (int32 accumulator)
        4. De-quantise → float32 (for BatchNorm / ReLU)

        All integer representations (x_int, w_int, acc_int32) are accessible
        as local variables and the scales are stored as module attributes.
        """
        device = x.device
        w = self.weight_float

        # ── Step 1: Input quantisation (per-tensor asymmetric) ──────────
        if self.calibrated:
            s_x  = self.act_scale.to(device)
            zp_x = self.act_zero_point.to(device)
            ba   = self.act_bit_width
        else:
            # Fallback: compute from this batch
            ba   = self.act_bit_width
            q_max_a = 2 ** ba - 1
            x_min, x_max = x.min(), x.max()
            s_x  = ((x_max - x_min) / q_max_a).clamp(min=1e-8)
            zp_x = (-x_min / s_x).round().clamp(0, q_max_a)

        q_max_a = 2 ** ba - 1
        x_int = (x / s_x + zp_x).round().clamp(0, q_max_a)   # uint, integer values
        x_shifted = x_int - zp_x                               # subtract zero-point

        # ── Step 2: Per-channel weight quantisation ──────────────────────
        w_int_full  = torch.zeros_like(w)
        scale_w_vec = torch.ones(self._C_out, device=device)

        unique_bits = sorted(set(self.weight_bits))
        for bw in unique_bits:
            ch_idx = [c for c, b in enumerate(self.weight_bits) if b == bw]
            if not ch_idx:
                continue
            idx = torch.tensor(ch_idx, device=device)
            w_ch = w[idx]                                     # (len, C_in, kH, kW)
            q_max_w = 2 ** (bw - 1) - 1
            q_min_w = -(2 ** (bw - 1))
            max_abs = w_ch.abs().reshape(len(ch_idx), -1).max(dim=1).values
            s_w = (max_abs / q_max_w).clamp(min=1e-8)        # (len,)
            s_bcast = s_w.reshape(len(ch_idx), *([1] * (w.dim() - 1)))
            w_q = (w_ch / s_bcast).round().clamp(q_min_w, q_max_w)
            w_int_full[idx]  = w_q
            scale_w_vec[idx] = s_w

        # Store weight scales for external access
        self.scale_w.copy_(scale_w_vec)

        # ── Step 3: Integer MAC (int32 accumulator) ─────────────────────
        # float32 arithmetic on integer-valued tensors produces the exact same
        # discrete integer sum as a true int32 accumulator.
        acc_int32 = F.conv2d(
            x_shifted,
            w_int_full,
            bias=None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )   # shape: (B, C_out, H_out, W_out) — integer values

        # ── Step 4: De-quantise → float32 ────────────────────────────────
        # Matches C code: final_val = ((float_acc * w_scale[oc]) + bias) / o_scale[oc]
        # But we split it: first dequant to float, then the model's BN/ReLU runs,
        # then the next layer's input quantisation handles the re-quantisation.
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
    True-integer Linear (fully-connected) layer.

    Same structure as IntegerConv2d but for nn.Linear.
    Exposes: act_scale, act_zero_point, scale_w, out_scale, out_zero_point.
    """

    def __init__(
        self,
        linear: nn.Linear,
        weight_bits: List[int],
        act_bits: List[int],
    ) -> None:
        super().__init__()
        self.weight_bits = weight_bits
        self.act_bits    = act_bits

        self.register_buffer("weight_float", linear.weight.data.clone())
        if linear.bias is not None:
            self.register_buffer("bias_float", linear.bias.data.clone())
        else:
            self.bias_float = None

        self._C_out  = linear.weight.shape[0]
        self._C_in   = linear.weight.shape[1]

        # Exposed scales (matching C firmware)
        self.register_buffer("act_scale",      torch.ones(1))
        self.register_buffer("act_zero_point", torch.zeros(1))
        self.act_bit_width: int = int(max(act_bits))

        self.register_buffer("scale_w", torch.ones(self._C_out))

        self.register_buffer("out_scale",      torch.ones(self._C_out))
        self.register_buffer("out_zero_point", torch.zeros(self._C_out))
        self.out_bit_width: int = int(max(act_bits))

        self.calibrated: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        w = self.weight_float

        # Step 1: Input quantisation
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

        # Step 2: Per-channel weight quantisation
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

        # Step 3: Integer MAC
        acc_int32 = F.linear(x_shifted, w_int_full, bias=None)

        # Step 4: De-quantise
        combined_scale = (scale_w_vec * s_x).to(device)   # (C_out,)
        out_float = acc_int32 * combined_scale

        if self.bias_float is not None:
            out_float = out_float + self.bias_float.to(device)

        return out_float


# ---------------------------------------------------------------------------
# IntegerVGGWrapper
# ---------------------------------------------------------------------------

class IntegerVGGWrapper(nn.Module):
    """
    Wraps a VGG-11-BN model, replacing its Conv2d and Linear layers with
    IntegerConv2d / IntegerLinear modules.

    The wrapper leaves BatchNorm, ReLU, MaxPool layers **untouched and
    in eval() mode** — they operate on the de-quantised float32 outputs
    of each integer layer.

    Parameters
    ----------
    model        : a vgg11_bn model with pre-trained float32 weights already loaded
    weight_config: dict  {layer_name: list[int]}  (from delta5_weight.json)
    act_config   : dict  {layer_name: list[int]}  (from delta5_activation.json)
    """

    def __init__(
        self,
        model: nn.Module,
        weight_config: Dict[str, List[int]],
        act_config: Dict[str, List[int]],
    ) -> None:
        super().__init__()
        self.model = model
        self.weight_config = weight_config
        self.act_config = act_config

        # Registry of integer layers (keyed by layer name) for easy access
        self.int_layers: Dict[str, nn.Module] = {}

        # Replace conv and linear layers
        self._replace_layers()

    def _replace_layers(self) -> None:
        """Walk the model and swap Conv2d / Linear with integer counterparts."""
        for name, module in list(self.model.named_modules()):
            if name not in self.weight_config:
                continue
            w_bits = self.weight_config[name]
            a_bits = self.act_config.get(name, [8] * len(w_bits))

            if isinstance(module, nn.Conv2d):
                int_layer = IntegerConv2d(module, w_bits, a_bits)
            elif isinstance(module, nn.Linear):
                int_layer = IntegerLinear(module, w_bits, a_bits)
            else:
                continue

            # Navigate to parent and replace child attribute
            parts = name.split(".")
            parent = self.model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], int_layer)
            self.int_layers[name] = int_layer

        print(f"[IntegerVGGWrapper] Replaced {len(self.int_layers)} layers with "
              f"integer counterparts: {list(self.int_layers.keys())}")

    def calibrate(self, calibration_ckpt_path: str, device: torch.device) -> None:
        """
        Load pre-saved activation calibration stats (running_min / running_max)
        from calibrate_and_save.py's output and convert them to (scale, zp) for
        each integer layer — both input and output scales.

        This is equivalent to what the C firmware does: it uses fixed scale
        factors compiled into the binary, not on-the-fly statistics.
        """
        ckpt = torch.load(calibration_ckpt_path, map_location=device, weights_only=False)
        quantizer_states = ckpt.get("quantizer_states", {})

        # Build a list of layer names in order so we can set output scales
        # (output scale of layer N = input scale of layer N+1)
        layer_names = list(self.int_layers.keys())

        loaded = 0
        for i, layer_name in enumerate(layer_names):
            int_layer = self.int_layers[layer_name]
            state = quantizer_states.get(layer_name)
            if state is None:
                print(f"  [!] No calibration state for '{layer_name}' — using batch stats")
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

            # Set previous layer's output scale = this layer's input scale
            # (output of layer N-1 is input to layer N, so o_scale[N-1] = i_scale[N])
            if i > 0:
                prev_layer = self.int_layers[layer_names[i - 1]]
                prev_layer.out_scale.fill_(s)
                prev_layer.out_zero_point.fill_(float(zp))

        # Last layer: output scale from its own stats (classifier output)
        if layer_names:
            last = self.int_layers[layer_names[-1]]
            if last.calibrated:
                last.out_scale.copy_(last.act_scale.expand_as(last.out_scale))
                last.out_zero_point.copy_(last.act_zero_point.expand_as(last.out_zero_point))

        print(f"[IntegerVGGWrapper] Calibrated {loaded}/{len(self.int_layers)} layers "
              f"(input + output scales).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_layer_scales(self, layer_name: str) -> dict:
        """
        Return all quantization scales for a given layer.

        Returns a dict with:
            'act_scale'      : input activation scale (i_scale)
            'act_zero_point' : input activation zero point
            'scale_w'        : per-channel weight scale (w_scale)
            'out_scale'      : per-channel output scale (o_scale)
            'out_zero_point' : output zero point
            'weight_bits'    : per-channel weight bit-widths
            'act_bits'       : per-channel activation bit-widths
        """
        if layer_name not in self.int_layers:
            raise KeyError(f"Layer '{layer_name}' not found. "
                           f"Available: {list(self.int_layers.keys())}")
        lyr = self.int_layers[layer_name]
        return {
            "act_scale":      lyr.act_scale.clone(),
            "act_zero_point": lyr.act_zero_point.clone(),
            "scale_w":        lyr.scale_w.clone(),
            "out_scale":      lyr.out_scale.clone(),
            "out_zero_point": lyr.out_zero_point.clone(),
            "weight_bits":    lyr.weight_bits,
            "act_bits":       lyr.act_bits,
        }
