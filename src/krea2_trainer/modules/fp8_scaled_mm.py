"""Native tensorwise FP8 GEMMs for frozen Krea2 projections.

The adapter still sees the original activation. Only the base projection and
its input gradient are computed in E4M3. No base weight gradients are needed.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _cast_e4m3(src, dst, scale, count, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < count
        values = tl.load(src + offsets, mask=valid, other=0.0).to(tl.float32)
        scaled = values / tl.load(scale)
        tl.store(dst + offsets, tl.clamp(scaled, -448.0, 448.0), mask=valid)


def _quantize(x: torch.Tensor):
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    # Inductor already fuses these operations. In eager mode avoid allocating
    # several activation-sized FP32 temporaries for division and saturation.
    if not torch.compiler.is_compiling() and triton is not None:
        lo, hi = torch.aminmax(flat)
        scale = torch.maximum(-lo, hi).float().clamp_min(1e-12) / 448.0
        data = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
        with torch.cuda.device(flat.device):
            _cast_e4m3[(triton.cdiv(flat.numel(), 4096),)](flat, data, scale, flat.numel(), BLOCK=4096)
        return data, scale

    # Compute the decoding scale in FP32, including for tiny backward values.
    scale = flat.abs().amax().float().clamp_min(1e-12) / 448.0
    data = (flat.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return data, scale


@torch.library.custom_op("krea2::fp8_dgrad_mm", mutates_args=())
def _dgrad_mm(
    grad: torch.Tensor, weight: torch.Tensor, grad_scale: torch.Tensor, weight_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    # cuBLASLt on GB10 can consume the original row-major W for dX = dY @ W.
    # Inductor's _scaled_mm lowering currently insists on column-major B.
    # Keep this single GEMM opaque to avoid a model-sized transpose each step.
    return torch._scaled_mm(grad, weight, scale_a=grad_scale, scale_b=weight_scale, out_dtype=dtype)


@_dgrad_mm.register_fake
def _dgrad_mm_fake(grad, weight, grad_scale, weight_scale, dtype):
    return grad.new_empty((grad.shape[0], weight.shape[1]), dtype=dtype)


@torch.no_grad()
def check_scaled_mm(device):
    """Probe both layouts before reading a multi-GB checkpoint, without consuming RNG."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        raise ValueError("--fp8_scaled_mm requires CUDA and torch._scaled_mm. Use --fp8_base --fp8_scaled for storage only.")
    try:
        x = torch.ones((17, 64), device=device).to(torch.float8_e4m3fn)
        w = torch.ones((32, 64), device=device).to(torch.float8_e4m3fn)
        scale = torch.full((), 0.5, device=device, dtype=torch.float32)
        y = torch._scaled_mm(x, w.t(), scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)
        dx = _dgrad_mm(x[:, :32].contiguous(), w, scale, scale, torch.bfloat16)
        if not ((y == 16).all() & (dx == 8).all()):
            raise RuntimeError("Unexpected FP8 GEMM probe result")
    except (RuntimeError, TypeError) as exc:
        raise RuntimeError(
            "--fp8_scaled_mm needs tensorwise CUDA FP8 GEMMs for both W.T and W. "
            "Use --fp8_base --fp8_scaled without --fp8_scaled_mm on this runtime."
        ) from exc


class _FrozenFP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, out_dtype):
        ctx.save_for_backward(weight, scale)
        ctx.input_dtype = x.dtype
        data, input_scale = _quantize(x)
        output = torch._scaled_mm(data, weight.t(), scale_a=input_scale, scale_b=scale, out_dtype=out_dtype)
        return output.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        # _scaled_mm has no native autograd rule. Re-quantize dY with its own
        # scale and propagate through the frozen linear map to earlier adapters.
        weight, scale = ctx.saved_tensors
        grad, grad_scale = _quantize(grad_output)
        dx = _dgrad_mm(grad, weight, grad_scale, scale, grad_output.dtype)
        return dx.view(*grad_output.shape[:-1], weight.shape[1]).to(ctx.input_dtype), None, None, None


def frozen_fp8_linear(layer, x):
    if layer.weight.requires_grad or (layer.bias is not None and layer.bias.requires_grad):
        raise ValueError("--fp8_scaled_mm requires frozen base projections")
    if not x.is_cuda:
        raise ValueError("--fp8_scaled_mm requires CUDA inputs")
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    y = _FrozenFP8Linear.apply(x, layer.weight, layer.scale_weight, dtype)
    if layer.bias is not None:
        y = y + layer.bias.to(dtype)
    return y
