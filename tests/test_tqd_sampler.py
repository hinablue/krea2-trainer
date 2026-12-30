import argparse
import math
import unittest
from unittest.mock import patch

import torch

from krea2_trainer.modules.scheduling_flow_match_discrete import FlowMatchDiscreteScheduler
from krea2_trainer.training.parser_common import _add_timestep_args, setup_parser_common
from krea2_trainer.training.preference import add_post_training_arguments, validate_post_training_args
from krea2_trainer.training.timesteps import (
    compute_global_tqd_quality_normalizer,
    compute_tqd_sample_weights,
    normalized_tqd_quality_weights,
    sample_structure_detail_tqd,
)
from krea2_trainer.training.trainer_base import DiTOutput, NetworkTrainer


class StructureDetailTQDSamplerTests(unittest.TestCase):
    def test_tqd_rejects_invalid_sampling_settings_before_loading_the_model(self):
        from krea2_trainer.krea2_train_network import Krea2NetworkTrainer, krea2_setup_parser

        parser = krea2_setup_parser(setup_parser_common())
        argv = ["--dataset_config", "data.toml", "--dit", "stub", "--timestep_sampling", "tqd_krea2_shift"]
        for extra, error in [
            (["--min_timestep", "800", "--max_timestep", "700"], "min_timestep"),
            (["--max_timestep", "1001"], "max_timestep"),
            (["--sigmoid_scale", "0"], "sigmoid_scale"),
            (["--num_timestep_buckets", "4"], "num_timestep_buckets"),
        ]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, error):
                Krea2NetworkTrainer()._validate_args_and_init(parser.parse_args(argv + extra))

    def test_rejection_normalization_uses_each_bucket_resolution_and_repeats(self):
        from krea2_trainer.training.timesteps import compute_dataset_tqd_quality_normalizer

        args = argparse.Namespace(
            timestep_sampling="tqd_krea2_shift",
            tqd_quality_mode="timestep",
            tqd_quality_power=1,
            tqd_kappa_base=2,
            tqd_kappa_max=3,
            tqd_max_skew=1 / 6,
            sigmoid_scale=1,
            preserve_distribution_shape=True,
            min_timestep=None,
            max_timestep=500,
        )
        buckets = {(256, 256): [(1, 0)] * 2, (1280, 1280): [(1, 0)], (512, 512): [(0, 0)]}

        # At t <= 0.5 the Beta(2,1) quantile is truncated at Phi(-mu).
        def cdf(x):
            return 0.5 * math.erfc(x / math.sqrt(2))

        expected = (2 * cdf(0.5) + cdf(1.15)) * (2 / 3) / 4
        self.assertAlmostEqual(compute_dataset_tqd_quality_normalizer(buckets, args), expected, places=6)
        args.preserve_distribution_shape = False
        self.assertAlmostEqual(compute_dataset_tqd_quality_normalizer(buckets, args), 0.5, places=6)

    def test_bounded_rejection_keeps_the_draw_and_weight_quantile_with_its_image(self):
        trainer = NetworkTrainer()
        trainer.num_timestep_buckets = None
        args = argparse.Namespace(
            timestep_sampling="tqd_krea2_shift",
            tqd_kappa_base=2,
            tqd_kappa_max=8,
            sigmoid_scale=1,
            min_timestep=None,
            max_timestep=800,
            preserve_distribution_shape=True,
        )
        latents = torch.zeros(2, 1, 2, 2)
        # First draw rejects image 0. Image 1 must keep its original draw.
        with patch.object(torch.distributions.Beta, "sample", side_effect=[torch.tensor([0.99, 0.2]), torch.tensor([0.6, 0.25])]):
            _, t, u = trainer.get_noisy_model_input_and_timesteps(
                args,
                torch.ones_like(latents),
                latents,
                None,
                None,
                torch.device("cpu"),
                torch.float32,
                torch.tensor([0.9, 0.1]),
                torch.tensor([0.1, 0.9]),
                return_tqd_cdf=True,
            )
        torch.testing.assert_close(u, torch.tensor([0.6, 0.2]))
        self.assertGreater(t[0], t[1])
        self.assertTrue((t <= 801).all())

    def test_equal_scores_reproduce_native_pre_shift_logit_normal_for_fixed_cdf(self):
        scores = torch.full((3,), 0.5)
        cdf_samples = torch.tensor([0.1, 0.5, 0.9])

        actual = sample_structure_detail_tqd(
            scores,
            scores,
            kappa_base=2.0,
            kappa_max=8.0,
            sigmoid_scale=1.0,
            cdf_samples=cdf_samples,
        )
        expected = torch.sigmoid(math.sqrt(2.0) * torch.erfinv(2.0 * cdf_samples - 1.0))

        torch.testing.assert_close(actual, expected)

    def test_structure_dominant_samples_receive_higher_timesteps_than_detail_dominant_samples(self):
        count = 20_000
        torch.manual_seed(1234)
        structure_dominant = sample_structure_detail_tqd(
            torch.full((count,), 0.95),
            torch.full((count,), 0.05),
            kappa_base=2.0,
            kappa_max=8.0,
            sigmoid_scale=1.0,
        )
        torch.manual_seed(1234)
        detail_dominant = sample_structure_detail_tqd(
            torch.full((count,), 0.05),
            torch.full((count,), 0.95),
            kappa_base=2.0,
            kappa_max=8.0,
            sigmoid_scale=1.0,
        )

        self.assertGreater(structure_dominant.mean().item(), detail_dominant.mean().item())

    def test_rejects_invalid_inputs(self):
        scores = torch.tensor([0.5])
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            sample_structure_detail_tqd(scores, torch.tensor([0.5, 0.5]), kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0)
        with self.assertRaisesRegex(ValueError, "within \\[0, 1\\]"):
            sample_structure_detail_tqd(torch.tensor([1.1]), scores, kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0)
        with self.assertRaisesRegex(ValueError, "kappa_base"):
            sample_structure_detail_tqd(scores, scores, kappa_base=0.0, kappa_max=8.0, sigmoid_scale=1.0)

    def test_quality_weights_are_mean_one_and_downweight_low_quality_samples(self):
        weights = normalized_tqd_quality_weights(torch.tensor([0.9, 0.2]), torch.tensor([0.1, 0.3]))

        torch.testing.assert_close(weights.mean(), torch.tensor(1.0))
        self.assertGreater(weights[0].item(), weights[1].item())
        with self.assertRaisesRegex(ValueError, "at least one non-zero"):
            normalized_tqd_quality_weights(torch.zeros(2), torch.zeros(2))

    def test_tqd_mode_rejects_missing_scores_and_bucketed_timesteps(self):
        trainer = NetworkTrainer()
        scheduler = FlowMatchDiscreteScheduler(shift=1.0, reverse=True, solver="euler")
        args = argparse.Namespace(
            timestep_sampling="tqd_krea2_shift",
            tqd_kappa_base=2.0,
            tqd_kappa_max=8.0,
            sigmoid_scale=1.0,
            min_timestep=None,
            max_timestep=None,
            preserve_distribution_shape=False,
        )
        latents = torch.zeros(2, 1, 2, 2)
        noise = torch.ones_like(latents)

        with self.assertRaisesRegex(ValueError, "requires tqd_structure_score"):
            trainer.get_noisy_model_input_and_timesteps(
                args, noise, latents, None, scheduler, torch.device("cpu"), torch.float32
            )

        with self.assertRaisesRegex(ValueError, "incompatible with num_timestep_buckets"):
            trainer.get_noisy_model_input_and_timesteps(
                args,
                noise,
                latents,
                [1.0, 2.0],
                scheduler,
                torch.device("cpu"),
                torch.float32,
                tqd_structure_scores=torch.full((2,), 0.5),
                tqd_detail_scores=torch.full((2,), 0.5),
            )

    def test_quality_weights_change_compute_loss_without_changing_uniform_loss_scale(self):
        trainer = NetworkTrainer()
        args = argparse.Namespace(weighting_scheme="none")
        output = DiTOutput(pred=torch.tensor([[2.0], [1.0]]), target=torch.zeros(2, 1))
        timesteps = torch.ones(2)

        unweighted_loss, _ = trainer.compute_loss(args, output, timesteps, None, torch.float32, torch.float32, 0)
        weighted_loss, _ = trainer.compute_loss(
            args,
            output,
            timesteps,
            None,
            torch.float32,
            torch.float32,
            0,
            sample_weights=torch.tensor([1.5, 0.5]),
        )
        uniform_loss, _ = trainer.compute_loss(
            args,
            output,
            timesteps,
            None,
            torch.float32,
            torch.float32,
            0,
            sample_weights=torch.ones(2),
        )

        torch.testing.assert_close(unweighted_loss, torch.tensor(2.5))
        torch.testing.assert_close(weighted_loss, torch.tensor(3.25))
        torch.testing.assert_close(uniform_loss, unweighted_loss)

    def test_trainer_routes_structure_dominant_samples_to_higher_noise(self):
        trainer = NetworkTrainer()
        scheduler = FlowMatchDiscreteScheduler(shift=1.0, reverse=True, solver="euler")
        args = argparse.Namespace(
            timestep_sampling="tqd_krea2_shift",
            tqd_kappa_base=2.0,
            tqd_kappa_max=8.0,
            sigmoid_scale=1.0,
            min_timestep=None,
            max_timestep=None,
            preserve_distribution_shape=False,
        )
        latents = torch.zeros(4_000, 1, 2, 2)
        noise = torch.ones_like(latents)

        torch.manual_seed(42)
        _, structure_timesteps = trainer.get_noisy_model_input_and_timesteps(
            args,
            noise,
            latents,
            None,
            scheduler,
            torch.device("cpu"),
            torch.float32,
            tqd_structure_scores=torch.full((4_000,), 0.95),
            tqd_detail_scores=torch.full((4_000,), 0.05),
        )
        torch.manual_seed(42)
        _, detail_timesteps = trainer.get_noisy_model_input_and_timesteps(
            args,
            noise,
            latents,
            None,
            scheduler,
            torch.device("cpu"),
            torch.float32,
            tqd_structure_scores=torch.full((4_000,), 0.05),
            tqd_detail_scores=torch.full((4_000,), 0.95),
        )

        self.assertGreater(
            torch.as_tensor(structure_timesteps, dtype=torch.float32).mean().item(),
            torch.as_tensor(detail_timesteps, dtype=torch.float32).mean().item(),
        )

    def test_parser_accepts_tqd_mode_and_parameters(self):
        parser = argparse.ArgumentParser()
        _add_timestep_args(parser)
        args = parser.parse_args(
            [
                "--timestep_sampling",
                "tqd_krea2_shift",
                "--tqd_kappa_base",
                "3",
                "--tqd_kappa_max",
                "9",
                "--tqd_quality_weighting",
            ]
        )

        self.assertEqual(args.timestep_sampling, "tqd_krea2_shift")
        self.assertEqual(args.tqd_kappa_base, 3.0)
        self.assertEqual(args.tqd_kappa_max, 9.0)
        self.assertTrue(args.tqd_quality_weighting)

    def test_max_skew_prevents_endpoint_collapse_and_preserves_equal_scores(self):
        equal = torch.full((4,), 0.6)
        cdf = torch.tensor([0.1, 0.3, 0.7, 0.9])
        torch.testing.assert_close(
            sample_structure_detail_tqd(equal, equal, kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0, max_skew=0.42, cdf_samples=cdf),
            sample_structure_detail_tqd(equal, equal, kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0, max_skew=0.5, cdf_samples=cdf),
            rtol=0,
            atol=0,
        )
        torch.manual_seed(99)
        unbounded = sample_structure_detail_tqd(
            torch.ones(4000), torch.zeros(4000), kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0, max_skew=0.5
        )
        torch.manual_seed(99)
        bounded = sample_structure_detail_tqd(
            torch.ones(4000), torch.zeros(4000), kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0, max_skew=0.42
        )
        # Unbounded skew=0.5 pins extreme |s-d|=1 draws to pure noise (std ~ 0).
        self.assertLess(unbounded.std().item(), 1e-3)
        self.assertGreater(bounded.std().item(), 0.04)
        self.assertLess(bounded.mean().item(), 0.96)
        self.assertGreater(bounded.mean().item(), 0.75)

        for bad_skew in (0.0, -0.2, 0.51, float("nan"), True):
            with self.assertRaisesRegex(ValueError, "max_skew"):
                sample_structure_detail_tqd(equal, equal, kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0, max_skew=bad_skew)

    def test_timestep_coupled_weights_suppress_weak_regime_and_have_unit_global_expectation(self):
        # High structure (0.95), broken details (0.10): high-noise draw gets strong weight, tail detail draw gets suppressed.
        s = torch.tensor([0.95, 0.95])
        d = torch.tensor([0.10, 0.10])
        u = torch.tensor([0.90, 0.10])
        w = compute_tqd_sample_weights(s, d, quality_mode="timestep", cdf_samples=u, global_normalizer=0.6)
        self.assertGreater((w[0] / w[1]).item(), 4.5)

        # Analytical global normalizer guarantees E[w] == 1.0 across dataset items and Beta draws (even at B=1).
        dataset_pairs = [(0.95, 0.15), (0.20, 0.90), (0.85, 0.85), (0.25, 0.25)]
        for mode in ("max", "mean", "timestep"):
            for power in (1.0, 1.5):
                norm = compute_global_tqd_quality_normalizer(
                    dataset_pairs,
                    quality_mode=mode,
                    quality_power=power,
                    kappa_base=2.0,
                    kappa_max=8.0,
                    max_skew=0.42,
                )
                torch.manual_seed(321)
                n_draws = 8000
                s_rep = torch.tensor([p[0] for p in dataset_pairs]).repeat_interleave(n_draws)
                d_rep = torch.tensor([p[1] for p in dataset_pairs]).repeat_interleave(n_draws)
                _, u_draws = sample_structure_detail_tqd(
                    s_rep, d_rep, kappa_base=2.0, kappa_max=8.0, sigmoid_scale=1.0, max_skew=0.42, return_cdf=True
                )
                weights = compute_tqd_sample_weights(
                    s_rep,
                    d_rep,
                    quality_mode=mode,
                    quality_power=power,
                    cdf_samples=u_draws,
                    global_normalizer=norm,
                )
                self.assertAlmostEqual(weights.mean().item(), 1.0, delta=0.015)

    def test_global_normalizer_integrates_endpoint_concentrated_beta(self):
        for pair in [(1., 0.), (0., 1.)]:
            for power in [2., 1.5, 4.]:
                # E[X**p] = B(a+p,b)/B(a,b) for X ~ Beta(8, 1e-4).
                a, b = 8., 1e-4
                moment = math.exp(math.lgamma(a + power) + math.lgamma(a + b)
                                  - math.lgamma(a) - math.lgamma(a + b + power))
                actual = compute_global_tqd_quality_normalizer([pair], quality_mode="timestep", quality_power=power)
                self.assertAlmostEqual(actual, moment, delta=1e-6)

    def test_global_timestep_weights_use_the_draw_percentile_for_other_samplers(self):
        from tests.test_post_training import arguments, toy_accelerator

        trainer = NetworkTrainer()
        trainer.num_timestep_buckets = None
        trainer._tqd_global_quality_normalizer = compute_global_tqd_quality_normalizer(
            [(1, 0)], quality_mode="timestep", use_tqd_distribution=False,
        )
        args = arguments()
        args.tqd_quality_weighting = True
        args.tqd_quality_mode = "timestep"
        args.tqd_quality_norm = "global"
        args.min_timestep = 500
        args.discrete_flow_shift = 4
        z = torch.zeros(2, 1, 2, 2)
        trainer.call_dit = lambda *a: DiTOutput(pred=z + 1, target=z)
        # The physical times are all > 0.5 but the two quantiles average 0.5.
        batch = dict(timesteps=[.25, .75], tqd_structure_score=torch.ones(2), tqd_detail_score=torch.zeros(2))
        for sampler in ("uniform", "shift", "krea2_shift", "logsnr", "sigmoid"):
            args.timestep_sampling = sampler
            loss, _ = trainer.process_batch(
                args, toy_accelerator(), None, None, batch, z, z + 1, None, torch.float32, torch.float32, None, 0
            )
            self.assertAlmostEqual(float(loss), 1.0, places=5, msg=sampler)

    def test_truncated_tqd_expectation_uses_the_accepted_interval(self):
        # With scores (1,0), skew 1/6 and kappa=3, the CDF draw has density 2u.
        # E[u | u <= .5] = 1/3, instead of the unconditional 2/3.
        norm = compute_global_tqd_quality_normalizer(
            [(1, 0)], quality_mode="timestep", max_skew=1 / 6, kappa_max=3, cdf_bounds=(0, 0.5)
        )
        self.assertAlmostEqual(norm, 1 / 3, delta=1e-6)

    def test_non_tqd_noise_quantiles_follow_the_sampler_including_sigma_direction(self):
        from krea2_trainer.training.timesteps import compute_density_for_timestep_sampling, noise_quantile

        args = argparse.Namespace(timestep_sampling="uniform", preserve_distribution_shape=True, min_timestep=250, max_timestep=750)
        u = noise_quantile(torch.tensor([0.25, 0.375, 0.75]), args, shift=1, latent_shape=(16, 16))
        torch.testing.assert_close(u, torch.tensor([0.0, 0.25, 1.0]))
        draws = torch.tensor([0.25, 0.75])
        for scheme in ("mode", "none"):
            with patch.object(torch, "rand", return_value=draws):
                indices, quantiles = compute_density_for_timestep_sampling(scheme, 2, mode_scale=1.29, return_quantile=True)
            # Larger discrete scheduler indices correspond to less noise.
            self.assertLess((indices.diff() * quantiles.diff()).item(), 0)
            torch.testing.assert_close(quantiles, draws if scheme == "mode" else 1 - draws)
        with patch.object(torch, "normal", return_value=torch.tensor([-1.0, 1.0])):
            _, quantiles = compute_density_for_timestep_sampling("logit_normal", 2, 0.0, 1.0, return_quantile=True)
        torch.testing.assert_close(quantiles, torch.tensor([0.84134475, 0.15865525]))

    def test_global_normalization_makes_batch_size_one_quality_weighting_active(self):
        from tests.test_post_training import TinyDiT, arguments, toy_accelerator

        trainer = NetworkTrainer()
        trainer.call_dit = lambda *a, **kw: DiTOutput(pred=torch.ones(1, 2, 1, 2, 2), target=torch.zeros(1, 2, 1, 2, 2))
        trainer._tqd_global_quality_normalizer = compute_global_tqd_quality_normalizer(
            [(0.9, 0.9), (0.2, 0.2)], quality_mode="timestep", max_skew=0.42
        )
        args = arguments()
        args.timestep_sampling = "tqd_krea2_shift"
        args.tqd_quality_weighting = True
        args.tqd_quality_mode = "timestep"
        args.tqd_quality_norm = "auto"
        args.tqd_quality_power = 1.0
        args.tqd_max_skew = 0.42
        accelerator = toy_accelerator()
        latents = torch.zeros(1, 2, 1, 2, 2)

        def single_item_loss(score: float) -> float:
            batch = dict(
                latents=latents,
                timesteps=None,
                tqd_structure_score=torch.tensor([score]),
                tqd_detail_score=torch.tensor([score]),
                tqd_score_values=((score, score),),
            )
            loss, _ = trainer.process_batch(
                args, accelerator, TinyDiT(), None, batch, latents, torch.ones_like(latents), None, torch.bfloat16, torch.float32, None, 0
            )
            return loss.item()

        high_loss = single_item_loss(0.9)
        low_loss = single_item_loss(0.2)
        self.assertAlmostEqual(high_loss / low_loss, 0.9 / 0.2, places=5)
        self.assertAlmostEqual(0.5 * (high_loss + low_loss), 1.0, places=5)

    def test_charbonnier_and_huber_losses_and_post_training_guards(self):
        trainer = NetworkTrainer()
        pred = torch.tensor([[10.0], [0.2]], requires_grad=True)
        target = torch.zeros_like(pred)
        mse_loss, _ = trainer.compute_loss(
            argparse.Namespace(weighting_scheme="none", loss_type="mse"), DiTOutput(pred, target), torch.ones(2), None, torch.float32, torch.float32, 0
        )
        mse_grad = torch.autograd.grad(mse_loss, pred, retain_graph=True)[0]
        for ltype in ("charbonnier", "huber"):
            robust_loss, _ = trainer.compute_loss(
                argparse.Namespace(weighting_scheme="none", loss_type=ltype, loss_huber_delta=0.1),
                DiTOutput(pred, target),
                torch.ones(2),
                None,
                torch.float32,
                torch.float32,
                0,
                sample_weights=torch.tensor([1.5, 0.5]),
            )
            robust_grad = torch.autograd.grad(robust_loss, pred, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(robust_grad).all())
            # Outlier element [0] (error=10.0) has a much smaller gradient magnitude under robust losses than squared error.
            self.assertLess(robust_grad[0].abs().item(), mse_grad[0].abs().item() * 0.25)

        parser = add_post_training_arguments(setup_parser_common())
        parser.add_argument("--preset", default=None)
        parser.add_argument("--cache_te_every_epoch", action="store_true")
        parser.add_argument("--turbo_dit", default=None)
        parser.add_argument("--turbo_dit_cache", action="store_true")
        base_post = [
            "--post_training", "rft",
            "--mixed_precision", "bf16",
            "--preference_manifest", "pairs.jsonl",
            "--network_module", "krea2_trainer.networks.lora_krea2",
        ]
        for illegal in (
            ["--tqd_max_skew", "0.42"],
            ["--tqd_quality_mode", "timestep"],
            ["--tqd_quality_power", "1.5"],
            ["--loss_type", "charbonnier"],
            ["--merge_dataset_buckets"],
        ):
            with self.assertRaises(ValueError):
                validate_post_training_args(parser.parse_args(base_post + illegal))


if __name__ == "__main__":
    unittest.main()
