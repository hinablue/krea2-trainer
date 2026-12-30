"""Frozen Krea2 projections, including the input gradient required by upstream LoRAs."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from krea2_trainer.krea2.krea2_mmdit import SingleMMDiTConfig, SingleStreamDiT
from krea2_trainer.krea2.krea2_utils import load_krea2_dit, load_krea2_dit_state_dict
from krea2_trainer.modules.fp8_optimization_utils import apply_fp8_monkey_patch, optimize_state_dict_with_fp8
from krea2_trainer.networks.lora_krea2 import create_arch_network


def small_config():
    return SingleMMDiTConfig(
        features=64,
        tdim=8,
        txtdim=16,
        heads=4,
        kvheads=2,
        multiplier=1,
        layers=2,
        patch=2,
        channels=2,
        txtlayers=2,
        txtheads=2,
        txtkvheads=2,
    )


class FP8LoaderTests(unittest.TestCase):
    def test_native_cli_implies_scaled_loading_and_blocks_post_quantization_merges(self):
        from krea2_trainer.krea2_train_network import Krea2NetworkTrainer, krea2_setup_parser
        from krea2_trainer.training.parser_common import setup_parser_common

        parser = krea2_setup_parser(setup_parser_common())
        trainer = Krea2NetworkTrainer()
        argv = ["--dit", "raw.safetensors", "--dataset_config", "data.toml", "--fp8_scaled_mm"]
        args = parser.parse_args(argv)
        trainer._validate_args_and_init(args)
        self.assertTrue(args.fp8_base and args.fp8_scaled and args.fp8_scaled_mm)
        with self.assertRaisesRegex(ValueError, "base_weights"):
            trainer._validate_args_and_init(parser.parse_args(argv + ["--base_weights", "stage1.safetensors"]))

    def test_native_rejects_block_scales_and_unaligned_features(self):
        base = torch.nn.Sequential(torch.nn.Linear(64, 32))
        sd = optimize_state_dict_with_fp8(base.state_dict(), "cpu")
        with self.assertRaisesRegex(ValueError, "tensorwise FP32"):
            apply_fp8_monkey_patch(base, sd, use_scaled_mm=True)
        base = torch.nn.Sequential(torch.nn.Linear(64, 31))
        sd = optimize_state_dict_with_fp8(base.state_dict(), "cpu", quantization_mode="tensor")
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            apply_fp8_monkey_patch(base, sd, use_scaled_mm=True)

    def test_storage_only_dequantization_matches_activation_dtype_without_autocast(self):
        torch.manual_seed(22)
        model = torch.nn.Sequential(torch.nn.Linear(64, 16, bias=True)).requires_grad_(False)
        sd = optimize_state_dict_with_fp8(model.state_dict(), "cpu")
        apply_fp8_monkey_patch(model, sd)
        model.load_state_dict(sd, assign=True)
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        weight = sd["0.weight"].float() * sd["0.scale_weight"].reshape(16, 1)
        torch.testing.assert_close(model(x), F.linear(x, weight.bfloat16(), sd["0.bias"].bfloat16()))

    def test_native_and_storage_only_layouts_are_distinct_and_swap_safe(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "tiny.safetensors")
            source = SingleStreamDiT(config).to(torch.bfloat16).state_dict()
            save_file(source, path)
            legacy = load_krea2_dit(path, config=config, fp8_scaled=True)
            self.assertEqual(legacy.blocks[0].mlp.up.scale_weight.ndim, 3)
            sd = load_krea2_dit_state_dict(path, fp8_scaled=True, fp8_scaled_mm=True)
            self.assertEqual(set(sd), set(legacy.state_dict()))
            self.assertEqual(sum(name.endswith(".scale_weight") for name in sd), 8 * config.layers)
            for name, value in sd.items():
                if name.endswith(".scale_weight"):
                    self.assertEqual(value.numel(), 1)
                    self.assertEqual(value.dtype, torch.float32)
                    self.assertGreater(value.item(), 0)
                elif name.startswith("blocks.") and name.endswith(".weight"):
                    self.assertEqual(value.dtype, torch.float8_e4m3fn)
                else:
                    torch.testing.assert_close(value, source[name])

    def test_unsupported_device_fails_before_model_load(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            load_krea2_dit("absent.safetensors", config=small_config(), fp8_scaled=True, fp8_scaled_mm=True)


@unittest.skipUnless(os.getenv("RUN_GPU_OPTIMIZATION_TESTS") == "1", "Opt-in CUDA verification")
class NativeFP8Tests(unittest.TestCase):
    def test_streaming_native_weights_from_cpu_matches_resident_gradients(self):
        from krea2_trainer.modules.custom_offloading_utils import BlockSwapConfig
        from tests.test_training_optimizations import inputs

        device = torch.device("cuda")
        config = replace(small_config(), layers=28)
        torch.manual_seed(852)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "tiny.safetensors")
            save_file(SingleStreamDiT(config).state_dict(), path)
            model = load_krea2_dit(path, config=config, device=device, loading_device="cpu", fp8_scaled_mm=True)
        self.assertEqual(model.blocks[0].mod.lin.dtype, torch.bfloat16)
        self.assertTrue(model.blocks[0].attn.wq.weight.is_cpu)
        policy = create_arch_network(1.0, 2, 2, None, None, model)
        policy.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        policy.to(device)
        model.to(device).train()
        img, context, times, _, _ = inputs(device, (3,))
        meta = model.prepare_training_metadata(2, 3, (3,), device, pad_to_multiple=1)

        def gradients():
            policy.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = model(img, context, times, None, training_metadata=meta)
            y.float().square().mean().backward()
            return torch.cat([p.grad.flatten() for p in policy.parameters()])

        model.enable_gradient_checkpointing()
        baseline = gradients()
        self.assertTrue(torch.isfinite(baseline).all())
        self.assertGreater(baseline.norm().item(), 0)
        model.cpu()
        model.enable_block_swap(4, BlockSwapConfig(device, True, h2d_only=True, use_pinned_memory=True))
        model.move_to_device_except_swap_blocks(device)
        model.prepare_block_swap_before_forward()
        model.enable_gradient_checkpointing(interval=2, cpu_offload=True)
        for _ in range(2):
            torch.testing.assert_close(gradients(), baseline, rtol=0, atol=0)

    def test_checkpointed_krea2_adapter_update_and_swap(self):
        from tests.test_training_optimizations import inputs

        torch.manual_seed(851)
        config = small_config()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "tiny.safetensors")
            save_file(SingleStreamDiT(config).bfloat16().state_dict(), path)
            model = load_krea2_dit(path, config=config, device="cuda", fp8_scaled_mm=True)
            swap = load_krea2_dit_state_dict(path, fp8_scaled_mm=True, calc_device="cuda", result_device="cuda")
            model.load_state_dict(swap, strict=True)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        policy = create_arch_network(1.0, 2, 2, None, None, model)
        policy.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        policy.cuda()
        model.train()
        model.enable_gradient_checkpointing(interval=2)
        img, context, times, _, _ = inputs("cuda", (3, 5))
        meta = model.prepare_training_metadata(2, 3, (3, 5), "cuda", pad_to_multiple=1)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
        before = [p._version for p in model.parameters()]
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img, context, times, None, training_metadata=meta)
            pred.float().square().mean().backward()
            grads = torch.cat([p.grad.flatten() for p in policy.parameters()])
            self.assertTrue(grads.isfinite().all())
            self.assertGreater(grads.norm().item(), 0)
            optimizer.step()
        self.assertEqual([p._version for p in model.parameters()], before)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(any(torch.count_nonzero(m.lora_up.weight) for m in policy.unet_loras))

    def test_projection_and_input_gradient_use_scaled_mm(self):
        torch.manual_seed(132)
        base = torch.nn.Sequential(torch.nn.Linear(128, 64, bias=True)).to("cuda", torch.bfloat16).requires_grad_(False)
        original = base[0].weight.clone()
        sd = optimize_state_dict_with_fp8(base.state_dict(), "cuda", quantization_mode="tensor")
        apply_fp8_monkey_patch(base, sd, use_scaled_mm=True)
        base.load_state_dict(sd, assign=True)

        for shape in [(17, 128), (2, 19, 128)]:
            with self.subTest(shape=shape):
                x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
                dy = torch.randn(*shape[:-1], 64, device="cuda", dtype=torch.bfloat16) * 1e-5
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                    y = base(x)
                    (dx,) = torch.autograd.grad(y, x, dy)
                count = sum(row.count for row in profile.key_averages() if row.key == "aten::_scaled_mm")
                self.assertEqual(count, 2)
                self.assertEqual(y.dtype, x.dtype)
                for actual, ref in [(y, F.linear(x, original, base[0].bias)), (dx, dy @ original)]:
                    self.assertLess(((actual.float() - ref).norm() / ref.float().norm()).item(), 0.06)
                self.assertTrue(all(p.grad is None for p in base.parameters()))
        zero = torch.zeros(7, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = base(zero)
        torch.testing.assert_close(y, base[0].bias.expand_as(y))
        y.backward(torch.zeros_like(y))
        torch.testing.assert_close(zero.grad, zero)
