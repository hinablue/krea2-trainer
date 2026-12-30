#!/usr/bin/env python3
"""Compare frozen Krea2 FP8 projections against BF16 with fixed synthetic inputs.

This diagnostic never reads a dataset, updates a parameter or saves a model.
It measures numerical sensitivity at initialization, not training convergence.
"""

import argparse
import gc
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from krea2_trainer.krea2.krea2_utils import load_krea2_dit
from krea2_trainer.networks.lora_krea2 import create_arch_network


def compare(actual, reference):
    a = actual.flatten().double()
    b = reference.flatten().double()
    return {
        "cosine": F.cosine_similarity(a, b, dim=0).item(),
        "relative_l2": ((a - b).norm() / b.norm()).item(),
    }


def evaluate(path, mode, latent, noise, context):
    device = latent.device
    model = load_krea2_dit(
        str(path),
        device=device,
        dtype=torch.bfloat16,
        fp8_scaled=mode != "bf16",
        fp8_scaled_mm=mode == "fp8-mm",
        attn_mode="torch",
    ).requires_grad_(False)
    model.enable_gradient_checkpointing()
    model.train()
    torch.manual_seed(741)
    policy = create_arch_network(1.0, 32, 16, None, None, model)
    policy.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    policy.to(device=device, dtype=torch.float32)
    meta = model.prepare_training_metadata(64, 64, (96,), device, pad_to_multiple=1)
    rows = {}
    for t in (0.25, 0.60, 0.90):
        policy.zero_grad(set_to_none=True)
        img = latent * (1 - t) + noise * t
        # Training adds one to the scheduler timestep before dividing by 1000.
        time = torch.tensor([t + 0.001], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(img, context, time, None, training_metadata=meta)
        loss = F.mse_loss(pred.float(), noise - latent)
        loss.backward()
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen parameters received gradients")
        # LoRA down gradients vanish at initialization because up starts at zero.
        grad = torch.cat([m.lora_up.weight.grad.detach().flatten() for m in policy.unet_loras])
        if not (torch.isfinite(grad).all() and torch.isfinite(loss) and grad.norm() > 0):
            raise RuntimeError(f"Invalid {mode} loss or gradients for t={t}")
        rows[t] = (loss.item(), pred.detach().float(), grad)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit", required=True, type=Path, help="Local Krea2 RAW BF16 checkpoint")
    parser.add_argument("--include-storage", action="store_true", help="Also run the older block-scaled storage path")
    parser.add_argument("--deterministic", action="store_true", help="Request deterministic kernels for a controlled comparison")
    args = parser.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if not args.dit.is_file() or not torch.cuda.is_available():
        parser.error("Requires a local RAW file and CUDA")
    torch.set_num_threads(1)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.70, 80 * 1024**3 / total))
    torch.manual_seed(82)
    latent = torch.randn(1, 4096, 64, device="cuda", dtype=torch.bfloat16).float()
    noise = torch.randn_like(latent)
    context = torch.randn(1, 96, 12, 2560, device="cuda", dtype=torch.bfloat16).float()
    reference = evaluate(args.dit, "bf16", latent, noise, context)
    result = {}
    modes = ["fp8-mm", "fp8-storage"] if args.include_storage else ["fp8-mm"]
    for mode in modes:
        gc.collect()
        torch.cuda.empty_cache()
        actual = evaluate(args.dit, mode, latent, noise, context)
        result[mode] = {}
        for t, (loss, pred, grad) in actual.items():
            ref_loss, ref_pred, ref_grad = reference[t]
            result[mode][t] = {
                "bf16_loss": ref_loss,
                "loss": loss,
                "output": compare(pred, ref_pred),
                "lora_up_grad": compare(grad, ref_grad),
            }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
