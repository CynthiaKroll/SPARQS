import torch
import torch.nn as nn

class FakeQuantize(torch.autograd.Function):
    """
    Straight-Through Estimator for fake quantization.
    Forward: Quantize -> Dequantize (simulate quantization error)
    Backward: Pass gradients straight through (ignore quantization)
    """
    @staticmethod
    def forward(ctx, x, bit_width, symmetric=True):
        if symmetric:
            q_min = -(2 ** (bit_width - 1))
            q_max = 2 ** (bit_width - 1) - 1
            max_abs = torch.max(torch.abs(x))
            scale = max_abs / q_max if q_max > 0 else torch.tensor(1.0)
            scale = scale.clamp(min=1e-8)  # Avoid division by zero
            
            x_int = torch.round(x / scale).clamp(q_min, q_max)
            x_quant = x_int * scale
        else:
            q_min = 0
            q_max = 2 ** bit_width - 1
            min_val = torch.min(x)
            max_val = torch.max(x)
            scale = (max_val - min_val) / (q_max - q_min)
            scale = scale.clamp(min=1e-8)
            zero_point = torch.round(-min_val / scale).clamp(q_min, q_max)
            
            x_int = torch.round(x / scale + zero_point).clamp(q_min, q_max)
            x_quant = (x_int - zero_point) * scale
            
        return x_quant
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None

def fake_quantize(x, bit_width, symmetric=True):
    return FakeQuantize.apply(x, bit_width, symmetric)

class PerChannelActivationQuantizer(nn.Module):
    """Per-output-channel activation quantizer for filter-level W=A co-optimization."""
    def __init__(self, channel_bits: list, channel_dim: int = -1, percentile: float = 99.99):
        super().__init__()
        self.channel_bits = channel_bits
        self.channel_dim = channel_dim
        self.percentile = percentile
        num_channels = len(channel_bits)
        self.register_buffer('running_min', torch.zeros(num_channels))
        self.register_buffer('running_max', torch.ones(num_channels))
        self.initialized = False

    def forward(self, x):
        device = x.device
        if self.running_min.device != device:
            self.running_min = self.running_min.to(device)
            self.running_max = self.running_max.to(device)

        ch_dim = self.channel_dim % x.dim()
        num_channels = x.shape[ch_dim]

        if self.training:
            x_perm = x.detach().moveaxis(ch_dim, 0)
            x_flat = x_perm.reshape(num_channels, -1)
            hi = self.percentile / 100.0
            lo = 1.0 - hi
            ch_min = torch.quantile(x_flat.float(), lo, dim=1)
            ch_max = torch.quantile(x_flat.float(), hi, dim=1)

            if not self.initialized:
                self.running_min.copy_(ch_min)
                self.running_max.copy_(ch_max)
                self.initialized = True
            else:
                momentum = 0.9
                self.running_min.mul_(momentum).add_(ch_min * (1 - momentum))
                self.running_max.mul_(momentum).add_(ch_max * (1 - momentum))

        # Asymmetric fake-quantization
        bits_t = torch.tensor(self.channel_bits, dtype=torch.float32, device=device)
        q_max = (2.0 ** bits_t - 1.0)

        scale = (self.running_max - self.running_min) / q_max
        scale = scale.clamp(min=1e-8)
        zp = (-self.running_min / scale).round()
        zp = torch.minimum(torch.maximum(zp, torch.zeros_like(zp)), q_max)

        view_shape = [1] * x.dim()
        view_shape[ch_dim] = num_channels
        scale  = scale.view(view_shape)
        zp     = zp.view(view_shape)
        q_max  = q_max.view(view_shape)

        x_int = (x / scale + zp).round()
        x_int = torch.maximum(x_int, torch.zeros_like(x_int))
        x_int = torch.minimum(x_int, q_max)
        return (x_int - zp) * scale

class QATWrapper(nn.Module):
    """Wraps model to apply fake quantization."""
    def __init__(self, model, config, activation_config=None):
        super().__init__()
        self.model = model
        self.config = config
        self.activation_config = activation_config
        self._act_hooks = []

        if activation_config:
            module_dict = {n: m for n, m in model.named_modules()}
            for layer_name, bits in activation_config.items():
                if layer_name not in module_dict:
                    continue
                module = module_dict[layer_name]
                if not isinstance(bits, list):
                    continue
                ch_dim = 1 if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) else -1
                quantizer = PerChannelActivationQuantizer(bits, channel_dim=ch_dim)
                quantizer.train() # Enable calibration on first pass
                safe_name = layer_name.replace('.', '_')
                self.add_module(f'_act_q_{safe_name}', quantizer)
                h = module.register_forward_hook(lambda mod, inp, out, q=quantizer: q(out))
                self._act_hooks.append(h)

    def forward(self, x):
        original_weights = {}
        for name, module in self.model.named_modules():
            if name in self.config and hasattr(module, 'weight'):
                bits = self.config[name]
                original_weights[name] = module.weight.data.clone()
                w = module.weight.data
                if isinstance(bits, list):
                    q_w = w.clone()
                    for c, b in enumerate(bits):
                        if c < w.shape[0]:
                            q_w[c] = fake_quantize(w[c:c + 1], int(b), symmetric=True).squeeze(0)
                    module.weight.data = q_w
                else:
                    module.weight.data = fake_quantize(w, bits, symmetric=True)

        output = self.model(x)

        for name, original_w in original_weights.items():
            for module_name, module in self.model.named_modules():
                if module_name == name:
                    module.weight.data = original_w
        return output
