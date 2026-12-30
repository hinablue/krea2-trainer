"""Krea 2 (K2) single-stream MMDiT.

Ported from references/Krea2/mmdit.py, plus musubi training hooks (gradient checkpointing,
block swap) and the shared attention backend. The core attention now goes through
musubi's common ``modules.attention`` (SDPA / flash / sageattn, selectable via attn_mode),
with the combined sequence ordered image-first so that valid tokens form a contiguous
prefix per sample — this lets the shared varlen / cu_seqlens machinery handle text padding.
"""

import math
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange
from torch import Tensor

from krea2_trainer.modules.attention import AttentionParams, attention as common_attention
from krea2_trainer.modules.custom_offloading_utils import BlockSwapConfig, create_offloader


def rope(pos: Tensor, dim: int, theta: float = 1e4, ntk: float = 1.0) -> Tensor:
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / ((theta * ntk) ** scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def ropeapply(xq: Tensor, xk: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
    roplen = freqs.shape[1]
    cos = freqs[:, None, :, :, 0, 0]
    sin = freqs[:, None, :, :, 1, 0]

    def _rotate(x: Tensor) -> Tensor:
        partial = roplen < x.shape[2]
        x_img = x[:, :, :roplen] if partial else x
        xf = x_img.float().reshape(*x_img.shape[:-1], -1, 2)
        x0, x1 = xf.unbind(-1)
        rotated = torch.stack((cos * x0 - sin * x1, sin * x0 + cos * x1), dim=-1).reshape(x_img.shape).to(x.dtype)
        return torch.cat((rotated, x[:, :, roplen:]), dim=2) if partial else rotated

    return _rotate(xq), _rotate(xk)


def temb(
    t: Tensor,
    dim: int,
    period: float = 1e4,
    tfactor: float = 1e3,
    device: torch.device = None,
    dtype: torch.dtype = None,
) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(period) * torch.arange(half, dtype=torch.float32, device=device) / half)
    # t: (B,) -> args: (B, 1, half), so the embedding broadcasts as a per-sample vec.
    args = (t.float() * tfactor)[:, None, None] * freqs
    sin, cos = torch.sin(args), torch.cos(args)
    return torch.cat((cos, sin), dim=-1).to(dtype=dtype)


@dataclass
class SingleMMDiTConfig:
    features: int
    tdim: int
    txtdim: int
    heads: int
    multiplier: int
    layers: int
    patch: int
    channels: int
    bias: bool = False
    theta: float = 1e3
    kvheads: int | None = None
    txtlayers: int = 1
    txtheads: int = 20
    txtkvheads: int = 20


@dataclass(frozen=True)
class TrainingAttentionMetadata:
    text: AttentionParams
    combined: AttentionParams
    freqs: Tensor
    padlen: int
    paired: bool
    image_only_head: bool = True


class SimpleModulation(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = torch.nn.Parameter(torch.zeros(2, dim))
        self.multiplier = 2

    # vec (b d)
    def forward(self, vec: Tensor):
        out = vec + rearrange(self.lin, "two d -> 1 two d")
        scale, shift = out.chunk(self.multiplier, dim=1)
        return scale, shift


class DoubleSharedModulation(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = torch.nn.Parameter(torch.zeros(6 * dim))

    # vec (b (6 d))
    def forward(self, vec: Tensor):
        out = vec + self.lin
        prescale, preshift, pregate, postscale, postshift, postgate = out.chunk(6, dim=-1)
        return prescale, preshift, pregate, postscale, postshift, postgate


class PositionalEncoding(torch.nn.Module):
    def __init__(self, dim, axdims: list[int], theta: float = 1e2, ntk: float = 1.0):
        super().__init__()
        self.axdims = axdims  # how to split the head dimension across the position axes
        self.theta = theta
        self.ntk = ntk

    # @torch.compile(fullgraph=True)
    def forward(self, pos: Tensor) -> Tensor:
        return torch.cat(
            [rope(pos[..., i], d, self.theta, self.ntk) for i, d in enumerate(self.axdims)],
            dim=-3,
        )


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.qnorm(q), self.knorm(k), v


class RMSNorm(torch.nn.Module):
    def __init__(self, features: int, eps: float = 1e-05, device: torch.device = None):
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale = torch.nn.Parameter(torch.zeros(features, device=device, dtype=torch.float32))

    # @torch.compile(fullgraph=True)
    def forward(self, x: Tensor) -> Tensor:
        t, dtype = x.float(), x.dtype
        t = F.rms_norm(t, (self.features,), eps=self.eps, weight=(self.scale.float() + 1.0))
        return t.to(dtype)


class SwiGLU(torch.nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128):
        super().__init__()

        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)

        self.gate = torch.nn.Linear(features, mlpdim, bias=bias)
        self.up = torch.nn.Linear(features, mlpdim, bias=bias)
        self.down = torch.nn.Linear(mlpdim, features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Attention(torch.nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: int = None, bias: bool = False):
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads

        self.wq = torch.nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = torch.nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = torch.nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = torch.nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.wo = torch.nn.Linear(dim, dim, bias=bias)

    def forward(self, qkv: Tensor, freqs: Tensor | None = None, attn_params: AttentionParams | None = None) -> Tensor:
        q, k, v, gate = self.wq(qkv), self.wk(qkv), self.wv(qkv), self.gate(qkv)

        # QKNorm + RoPE run in [B, H, L, D] (K2-native layout) to preserve the reference numerics.
        q, k, v = (
            rearrange(q, "B L (H D) -> B H L D", H=self.heads),
            rearrange(k, "B L (H D) -> B H L D", H=self.kvheads),
            rearrange(v, "B L (H D) -> B H L D", H=self.kvheads),
        )

        q, k, v = self.qknorm(q, k, v)
        if freqs is not None:
            q, k = ropeapply(q, k, freqs)

        # The shared attention expects [B, L, H, D] and returns [B, L, H*D]. GQA (heads != kvheads)
        # is detected and handled inside it (enable_gqa for SDPA; native for flash/sageattn).
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        x = common_attention([q, k, v], attn_params=attn_params)
        out = self.wo(x * F.sigmoid(gate))

        return out


class LastLayer(torch.nn.Module):
    def __init__(self, features: int, patch: int, channels: int):
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = torch.nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    # @torch.compile(fullgraph=True)
    def forward(self, x: Tensor, tvec: Tensor) -> Tensor:
        scale, shift = self.modulation(tvec)
        x = (1 + scale) * self.norm(x) + shift
        x = self.linear(x)
        return x


class TextFusionBlock(torch.nn.Module):
    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x: Tensor, attn_params: AttentionParams | None = None) -> Tensor:
        x = x + self.attn(self.prenorm(x), attn_params=attn_params)
        x = x + self.mlp(self.postnorm(x))

        return x


class TextFusionTransformer(torch.nn.Module):
    # num_txt_layers is the number of selected encoder hidden-state layers fed in
    # (projected down to 1), NOT the transformer depth — that's fixed at 2 + 2 blocks.
    def __init__(
        self,
        num_txt_layers: int,
        txt_dim: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.layerwise_blocks = torch.nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])
        self.projector = torch.nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = torch.nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])

    def forward(
        self,
        x: Tensor,
        attn_params_nomask: AttentionParams | None = None,
        attn_params: AttentionParams | None = None,
    ) -> Tensor:
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x.contiguous(), attn_params=attn_params_nomask)
        x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
        x = self.projector(x)
        x = x.squeeze(-1)

        for block in self.refiner_blocks:
            x = block(x, attn_params=attn_params)

        return x


class SingleStreamBlock(nn.Module):
    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x: Tensor, vec: Tensor, freqs: Tensor, attn_params: AttentionParams | None = None) -> Tensor:
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        x = x + pregate * self.attn((1 + prescale) * self.prenorm(x) + preshift, freqs, attn_params)
        x = x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)

        return x


class SingleStreamDiT(nn.Module):
    def __init__(self, config: SingleMMDiTConfig, attn_mode: str = "torch", split_attn: bool = False):
        super().__init__()
        self.config = config
        # Backend for the shared attention ("torch"=SDPA, "flash", "sageattn", "xformers").
        self.attn_mode = attn_mode
        self.split_attn = split_attn

        headdim = config.features // config.heads
        axes = [
            headdim - 12 * (headdim // 16),
            6 * (headdim // 16),
            6 * (headdim // 16),
        ]
        assert sum(axes) == headdim, f"sum(axes) = {sum(axes)}, headdim = {headdim}"
        assert all(a % 2 == 0 for a in axes), f"axes = {axes}"

        self.posemb = PositionalEncoding(config.features, axes, theta=config.theta, ntk=1.0)
        self.first = nn.Linear(config.channels * config.patch**2, config.features, bias=True)

        self.blocks = nn.ModuleList(
            [
                SingleStreamBlock(
                    config.features,
                    config.heads,
                    config.multiplier,
                    config.bias,
                    config.kvheads,
                )
                for _ in range(config.layers)
            ]
        )
        self.tmlp = nn.Sequential(
            nn.Linear(config.tdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.txtfusion = TextFusionTransformer(
            config.txtlayers,
            config.txtdim,
            config.txtheads,
            config.multiplier,
            config.bias,
            config.txtkvheads,
        )
        self.txtmlp = nn.Sequential(
            RMSNorm(config.txtdim),
            nn.Linear(config.txtdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.last = LastLayer(config.features, config.patch, config.channels)

        self.tproj = nn.Sequential(nn.GELU(approximate="tanh"), nn.Linear(config.features, config.features * 6))

        # musubi training hooks
        self.gradient_checkpointing = False
        self.gradient_checkpointing_interval = 1
        self.activation_cpu_offloading = False
        self.blocks_to_swap = 0
        self.offloader = None
        self._streamed_blocks = frozenset()
        # Geometry only: never cache activations affected by model/LoRA weights.
        # Not buffers, so native checkpoints retain exactly the same keys.
        self._training_metadata_cache = OrderedDict()
        self._rope_cache = OrderedDict()

    def _apply(self, fn, recurse=True):
        self._training_metadata_cache.clear()
        self._rope_cache.clear()
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def _prepare_image_rope(self, height: int, width: int, device: torch.device) -> Tensor:
        """Cache image-only 2D RoPE keyed strictly by spatial geometry (independent of caption length)."""
        rope_key = (height, width, device, tuple(self.posemb.axdims), self.posemb.theta, self.posemb.ntk)
        cached = self._rope_cache.get(rope_key)
        if cached is not None:
            self._rope_cache.move_to_end(rope_key)
            return cached
        imglen = height * width
        positions = torch.zeros(1, imglen, 3, device=device, dtype=torch.float32)
        grid = positions.view(height, width, 3)
        grid[..., 1] = torch.arange(height, device=device)[:, None]
        grid[..., 2] = torch.arange(width, device=device)[None, :]
        freqs = self.posemb(positions)
        self._rope_cache[rope_key] = freqs
        if len(self._rope_cache) > 32:
            self._rope_cache.popitem(last=False)
        return freqs

    @torch.no_grad()
    def prepare_training_metadata(
        self,
        height,
        width,
        text_lengths,
        device,
        *,
        paired=False,
        pad_to_multiple=256,
        image_only_head=True,
        padded_text_width: int | None = None,
    ):
        """Cache masks, CPU lengths and image-only RoPE for at most eight training shapes."""
        text_lengths = tuple(text_lengths)
        device = torch.device(device)
        max_text = max(text_lengths) if padded_text_width is None else int(padded_text_width)
        if max_text < max(text_lengths):
            raise ValueError("padded_text_width must be at least max(text_lengths)")
        key = (
            height,
            width,
            text_lengths,
            max_text,
            device,
            paired,
            pad_to_multiple,
            image_only_head,
            self.attn_mode,
            self.split_attn,
            tuple(self.posemb.axdims),
            self.posemb.theta,
            self.posemb.ntk,
        )
        cached = self._training_metadata_cache.get(key)
        if cached is not None:
            self._training_metadata_cache.move_to_end(key)
            return cached
        imglen = height * width
        lengths = torch.tensor(text_lengths, device=device)
        text_mask = torch.arange(max_text, device=device)[None, :] < lengths[:, None]
        # Under torch SDPA with image-only output head (no dropout), heterogeneous sequence
        # lengths in a batch otherwise fall back to a 4D bool attn_mask (~6x slower than
        # unmasked Flash/cuDNN SDPA). Per-sequence unmasked SDPA is mathematically identical
        # on all valid tokens and produces zero gradients on masked padding tokens.
        auto_split_varlen = self.attn_mode == "torch" and image_only_head and len(set(text_lengths)) > 1
        use_split = self.split_attn or auto_split_varlen
        txt_params = AttentionParams.create_attention_params_from_mask(
            self.attn_mode, use_split, 0, text_mask, text_lengths=text_lengths
        )
        combined_lengths = text_lengths * (2 if paired else 1)
        combined_mask = torch.cat((text_mask, text_mask)) if paired else text_mask
        padlen = (-(imglen + max_text)) % pad_to_multiple
        if padlen:
            combined_mask = F.pad(combined_mask, (0, padlen), value=False)
        main_params = AttentionParams.create_attention_params_from_mask(
            self.attn_mode, use_split, imglen, combined_mask, text_lengths=combined_lengths
        )
        # Text and padding tokens have zero coordinates (identity RoPE), so RoPE only
        # needs image token positions and remains cached across variable caption lengths.
        img_freqs = self._prepare_image_rope(height, width, device)
        metadata = TrainingAttentionMetadata(txt_params, main_params, img_freqs, padlen, paired, image_only_head)
        self._training_metadata_cache[key] = metadata
        if len(self._training_metadata_cache) > 8:
            self._training_metadata_cache.popitem(last=False)
        return metadata

    def enable_gradient_checkpointing(self, cpu_offload: bool = False, interval: int = 1):
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError("gradient_checkpointing_interval must be a positive integer")
        self.gradient_checkpointing = True
        self.gradient_checkpointing_interval = interval
        self.activation_cpu_offloading = cpu_offload

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False
        self.gradient_checkpointing_interval = 1
        self.activation_cpu_offloading = False

    # Block swap (CPU offloading of the main SingleStreamBlocks). Mirrors the other
    # musubi architectures: the trainer calls enable_block_swap + move_to_device_except_swap_blocks
    # at load, and the per-block wait/submit in forward streams blocks between CPU and GPU.
    def enable_block_swap(self, num_blocks: int, config: BlockSwapConfig):
        self.blocks_to_swap = num_blocks
        num_main_blocks = len(self.blocks)
        assert num_blocks <= num_main_blocks - 2, f"Cannot swap more than {num_main_blocks - 2} blocks. Requested {num_blocks}."
        self.offloader = create_offloader("single", self.blocks, num_main_blocks, num_blocks, config)
        # A reused H2D ring slot cannot be saved for backward. Always recompute
        # streamed blocks after the offloader has reloaded their frozen weights.
        self._streamed_blocks = frozenset(self.offloader.stream_idx) if config.h2d_only else frozenset()
        print(
            f"Krea 2: Block swap enabled. Swapping {num_blocks} of {num_main_blocks} blocks "
            f"to device {config.device}. Supports backward: {config.supports_backward}"
        )

    def move_to_device_except_swap_blocks(self, device: torch.device):
        # Assume the model is on CPU; keep the swap blocks on CPU to reduce peak memory.
        if self.blocks_to_swap:
            saved_blocks = self.blocks
            self.blocks = nn.ModuleList()
        self.to(device)
        if self.blocks_to_swap:
            self.blocks = saved_blocks

    def prepare_block_swap_before_forward(self):
        if not self.blocks_to_swap:
            return
        self.offloader.prepare_block_devices_before_forward(self.blocks)

    def switch_block_swap_for_inference(self):
        if self.blocks_to_swap:
            self.offloader.set_forward_only(True)
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_training(self):
        if self.blocks_to_swap:
            self.offloader.set_forward_only(False)
            self.prepare_block_swap_before_forward()

    def forward(
        self,
        img: Tensor,
        context: Tensor,
        t: Tensor,
        pos: Tensor | None,
        mask: Tensor | None = None,
        training_metadata: TrainingAttentionMetadata | None = None,
    ) -> Tensor:
        img = self.first(img)
        paired = training_metadata is not None and training_metadata.paired
        if paired:
            if img.shape[0] != 2 * context.shape[0] or t.shape[0] != img.shape[0]:
                raise ValueError("Paired conditioning requires one context per chosen/rejected pair")
            t = t[: context.shape[0]]
        t = self.tmlp(temb(t, self.config.tdim, device=img.device, dtype=img.dtype))
        tvec = self.tproj(t)

        # `mask`/`pos` arrive in image-first order: [img (all valid), text (valid prefix + pad)].
        # The text-only key-padding mask is therefore the tail beyond the image tokens.
        imglen = img.shape[1]
        txtmask = mask[:, imglen:] if training_metadata is None else None

        # Text fusion is a self-attention over text tokens only (img_len=0). The per-layer
        # blocks see every token (no mask); the refiner masks padding via txtmask.
        txt_attn_params_nomask = AttentionParams.create_attention_params_from_mask(self.attn_mode, self.split_attn, 0, None)
        txt_attn_params = (
            AttentionParams.create_attention_params_from_mask(self.attn_mode, self.split_attn, 0, txtmask)
            if training_metadata is None
            else training_metadata.text
        )
        context = self.txtfusion(context, txt_attn_params_nomask, txt_attn_params)
        context = self.txtmlp(context)
        if paired:
            # cat retains autograd: both images contribute to the same branch.
            context = torch.cat((context, context))
            t, tvec = torch.cat((t, t)), torch.cat((tvec, tvec))

        combined = torch.cat((img, context), dim=1)  # image first, then text

        # Pad the combined sequence to a multiple of 256 to keep compiled kernel shapes stable.
        # The pad lands on the text tail; extending txtmask with False makes the shared attention
        # machinery (cu_seqlens / key-padding mask / trim) exclude it, so it is numerically inert.
        fulllen = combined.shape[1]
        padlen = (-fulllen) % 256 if training_metadata is None else training_metadata.padlen
        if padlen > 0:
            combined = F.pad(combined, (0, 0, 0, padlen))
            if training_metadata is None:
                pos = F.pad(pos, (0, 0, 0, padlen))
                txtmask = F.pad(txtmask, (0, padlen), value=False)

        # Main blocks: bidirectional attention over [image (img_len, all valid) + text (padded)].
        # Image-first ordering keeps each sample's valid tokens a contiguous prefix, which the
        # shared varlen path requires.
        if training_metadata is None:
            attn_params = AttentionParams.create_attention_params_from_mask(self.attn_mode, self.split_attn, imglen, txtmask)
            freqs = self.posemb(pos)
        else:
            attn_params, freqs = training_metadata.combined, training_metadata.freqs

        for index, block in enumerate(self.blocks):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(index)

            if (
                self.gradient_checkpointing
                and self.training
                and (index % self.gradient_checkpointing_interval == 0 or index in self._streamed_blocks)
            ):
                # Offload the checkpoint's saved inputs, keeping the live output
                # on device for any following non-checkpointed blocks.
                offload = self.activation_cpu_offloading and combined.is_cuda and torch.is_grad_enabled()
                with torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext():
                    combined = torch.utils.checkpoint.checkpoint(block, combined, tvec, freqs, attn_params, use_reentrant=False)
            else:
                combined = block(combined, tvec, freqs, attn_params)

            if self.blocks_to_swap:
                self.offloader.submit_move_blocks_forward(self.blocks, index)

        # LastLayer is token-wise. Text/padding outputs never enter the loss.
        # Preserve RNG tensor shapes for TQD adapters using dropout.
        if training_metadata is not None and training_metadata.image_only_head:
            return self.last(combined[:, :imglen, :], t)
        return self.last(combined, t)[:, :imglen, :]
