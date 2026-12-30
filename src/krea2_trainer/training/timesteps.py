"""Timestep sampling density and loss weighting utilities (SD3-style)."""

import logging
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass

import torch


logger = logging.getLogger(__name__)

TQD_QUALITY_MODES = ("max", "mean", "timestep")
TQD_QUALITY_NORMS = ("auto", "global", "batch")


def _validate_max_skew(max_skew: float) -> float:
    if isinstance(max_skew, bool) or not isinstance(max_skew, (int, float)) or not math.isfinite(max_skew):
        raise ValueError("TQD max_skew must be finite and within (0, 0.5]")
    skew = float(max_skew)
    if skew <= 0.0 or skew > 0.5:
        raise ValueError("TQD max_skew must be finite and within (0, 0.5]")
    return skew


def _validate_quality_power(quality_power: float) -> float:
    if isinstance(quality_power, bool) or not isinstance(quality_power, (int, float)) or not math.isfinite(quality_power):
        raise ValueError("TQD quality_power must be finite and positive")
    power = float(quality_power)
    if power <= 0.0:
        raise ValueError("TQD quality_power must be finite and positive")
    return power


def _checked_tqd_scores(structure_scores, detail_scores):
    if structure_scores.shape != detail_scores.shape:
        raise ValueError("TQD structure and detail score tensors must have matching shapes")
    structure = structure_scores.to(dtype=torch.float32)
    detail = detail_scores.to(device=structure.device, dtype=torch.float32)
    invalid = ~torch.isfinite(structure) | ~torch.isfinite(detail) | (structure < 0) | (structure > 1) | (detail < 0) | (detail > 1)
    if torch.any(invalid):
        raise ValueError("TQD structure and detail scores must be finite and within [0, 1]")
    return structure, detail


def _tqd_beta_params(structure, detail, kappa_base, kappa_max, max_skew: float = 0.5):
    if not math.isfinite(kappa_base) or not math.isfinite(kappa_max) or kappa_base <= 0 or kappa_max < kappa_base:
        raise ValueError("TQD requires finite kappa_base > 0 and kappa_max >= kappa_base")
    if kappa_max > torch.finfo(torch.float32).max:
        raise ValueError("TQD kappa_max must be representable in float32")
    skew = _validate_max_skew(max_skew)
    mu = 0.5 + skew * (structure - detail)
    kappa = kappa_base + (kappa_max - kappa_base) * (structure - detail).abs()
    alpha = (mu * kappa).clamp_min(1e-4)
    beta = ((1.0 - mu) * kappa).clamp_min(1e-4)
    return alpha, beta


def _tqd_distribution(structure, detail, kappa_base, kappa_max, max_skew: float = 0.5):
    alpha, beta = _tqd_beta_params(structure, detail, kappa_base, kappa_max, max_skew=max_skew)
    # Finite bounded scores and practical finite kappas make both positive.
    # Reject float32 overflow before bypassing distribution-internal checks.
    return torch.distributions.Beta(alpha, beta, validate_args=False)


@dataclass(frozen=True)
class PreparedTQDScores:
    structure: torch.Tensor
    detail: torch.Tensor
    distribution: torch.distributions.Beta
    weights: torch.Tensor | None


class TQDScoreCache:
    """Bounded, process-local cache keyed by actual immutable score values.

    Cache distribution parameters, never random draws. Sampling remains on the
    training device at the original point in the RNG stream.
    """

    def __init__(self, max_entries=256):
        self.max_entries = max_entries
        self._entries = OrderedDict()

    @torch.no_grad()
    def get(self, score_values, device, kappa_base, kappa_max, max_skew: float = 0.5):
        skew = _validate_max_skew(max_skew)
        values = tuple(tuple(pair) for pair in score_values)
        key = (values, torch.device(device), kappa_base, kappa_max, skew)
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        # The loader supplies Python score metadata, so validation is CPU-only.
        if not values or any(len(pair) != 2 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in pair) for pair in values):
            raise ValueError("TQD structure and detail scores must be finite and within [0, 1]")
        scores = torch.tensor(values, device=device, dtype=torch.float32)
        structure, detail = scores[:, 0], scores[:, 1]
        distribution = _tqd_distribution(structure, detail, kappa_base, kappa_max, max_skew=skew)
        quality = torch.maximum(structure, detail)
        # The validation decision is already available in the CPU metadata.
        nonzero = sum(max(pair) for pair in values) > len(values) * torch.finfo(torch.float32).tiny
        weights = quality / quality.mean() if nonzero else None
        result = PreparedTQDScores(structure, detail, distribution, weights)
        self._entries[key] = result
        if len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return result


def compute_ideogram4_shift_timestep(
    uniform_samples: torch.Tensor,
    token_grid_height: int,
    token_grid_width: int,
    *,
    image_patch_size: int = 16,
    base_mean: float = 0.0,
    std: float = 1.5,
) -> torch.Tensor:
    """Map uniform samples to Ideogram 4's resolution-aware logit-normal t."""
    eps = 1e-7
    u = torch.clamp(uniform_samples.to(torch.float64), eps, 1.0 - eps)
    image_pixels = token_grid_height * image_patch_size * token_grid_width * image_patch_size
    mean = base_mean + 0.5 * math.log(image_pixels / (512 * 512))
    z = torch.special.ndtri(u)
    # musubi convention: t=1 is pure noise, t=0 is clean. Higher resolution -> larger
    # ``mean`` -> ``t`` skewed toward 1 (more noise). The trainer feeds the model
    # ``model_t = 1 - t``, so this reproduces the inference schedule's
    # ``model_t = 1 - sigmoid(mean + std * z)`` instead of mirroring it.
    t = torch.special.expit(mean + std * z)
    t_min = 1.0 / (1 + math.exp(0.5 * 18.0))
    t_max = 1.0 / (1 + math.exp(0.5 * -15.0))
    return t.clamp(1.0 - t_max, 1.0 - t_min).to(dtype=uniform_samples.dtype)


def compute_tqd_quality_scores(
    structure_scores: torch.Tensor,
    detail_scores: torch.Tensor,
    *,
    quality_mode: str = "max",
    quality_power: float = 1.0,
    cdf_samples: torch.Tensor | None = None,
    prepared: PreparedTQDScores | None = None,
) -> torch.Tensor:
    """Compute raw per-sample TQD quality scores before normalization."""
    if quality_mode not in TQD_QUALITY_MODES:
        raise ValueError(f"Unsupported TQD quality_mode: {quality_mode!r}")
    power = _validate_quality_power(quality_power)
    if prepared is None:
        structure, detail = _checked_tqd_scores(structure_scores, detail_scores)
    else:
        structure, detail = prepared.structure, prepared.detail
    if quality_mode == "max":
        base = torch.maximum(structure, detail)
    elif quality_mode == "mean":
        base = 0.5 * (structure + detail)
    else:
        if cdf_samples is None:
            raise ValueError("TQD timestep quality_mode requires cdf_samples or normalized timesteps in [0, 1]")
        u = cdf_samples.to(device=structure.device, dtype=structure.dtype)
        if u.shape != structure.shape:
            raise ValueError("TQD cdf_samples must match structure/detail score shape")
        if prepared is None and torch.any(~torch.isfinite(u)):
            raise ValueError("TQD cdf_samples must be finite")
        u = u.clamp(0.0, 1.0)
        base = u * structure + (1.0 - u) * detail
    return base.pow(power) if power != 1.0 else base


def compute_tqd_sample_weights(
    structure_scores: torch.Tensor,
    detail_scores: torch.Tensor,
    *,
    quality_mode: str = "max",
    quality_power: float = 1.0,
    cdf_samples: torch.Tensor | None = None,
    global_normalizer: float | None = None,
    prepared: PreparedTQDScores | None = None,
) -> torch.Tensor:
    """Compute normalized TQD loss weights (against dataset expectation or batch mean)."""
    quality = compute_tqd_quality_scores(
        structure_scores,
        detail_scores,
        quality_mode=quality_mode,
        quality_power=quality_power,
        cdf_samples=cdf_samples,
        prepared=prepared,
    )
    eps = torch.finfo(quality.dtype).tiny
    if global_normalizer is not None:
        if not math.isfinite(global_normalizer) or global_normalizer <= eps:
            raise ValueError("TQD global_normalizer must be finite and positive")
        return quality / float(global_normalizer)
    mean_quality = quality.mean()
    if mean_quality <= eps:
        raise ValueError("TQD quality weights require at least one non-zero structure or detail score per batch")
    return quality / mean_quality


def krea2_shift_mu(image_tokens: int) -> float:
    """Same shift for training draws and their normalization, from 256px to 1280px."""
    return 0.5 + (1.15 - 0.5) * (image_tokens - 256) / (6400 - 256)


def tqd_cdf_bounds(min_timestep, max_timestep, mu, sigmoid_scale):
    """Invert Krea2's resolution shift and sigmoid at the rejection boundaries."""
    if not math.isfinite(sigmoid_scale) or sigmoid_scale <= 0:
        raise ValueError("TQD rejection sampling requires a positive sigmoid_scale")
    eps = torch.finfo(torch.float32).eps

    def invert(t):
        if t in (0, 1000):
            return t / 1000
        z = (math.log(t / (1000 - t)) - mu) / sigmoid_scale
        u = 0.5 * math.erfc(-z / math.sqrt(2))
        # The sampler clamps the Beta draw before applying the inverse CDF.
        return 0.0 if u < eps else 1.0 if u > 1 - eps else u

    return invert(min_timestep or 0), invert(1000 if max_timestep is None else max_timestep)


def _beta_quality_expectation(structure, detail, alpha, beta, power, cdf_bounds):
    lo, hi = cdf_bounds
    if not 0 <= lo < hi <= 1:
        raise ValueError("Empty TQD sampling interval. Widen the timestep range.")
    if power == 1.0 and lo == 0 and hi == 1:
        return (alpha * structure + beta * detail) / (alpha + beta)

    # Integrate in logit space. The Jacobian cancels the endpoint singularities
    # of Beta(a,b) when a or b < 1. Beyond +/-32 the remaining integrals are
    # exp(-32*a)/a and exp(-32*b)/b to double precision for typical kappas.
    # Keep those masses: almost all draws can be in one tail when skew=0.5.
    left = math.log(lo / (1 - lo)) if lo else -32
    right = math.log(hi / (1 - hi)) if hi < 1 else 32
    logits = torch.linspace(left, right, 1025, dtype=torch.float64)
    # Simpson weights, in units of one third of a grid interval.
    coeff = torch.full_like(logits, 2)
    coeff[1::2] = 4
    coeff[0] = coeff[-1] = 1
    log_coeff = coeff.log()
    u = logits.sigmoid()
    eps = torch.finfo(torch.float32).eps
    samples = u.clamp(eps, 1 - eps)
    log_u, log_v = u.log(), (-logits).sigmoid().log()
    result = torch.empty_like(alpha)
    tail_scale = 3 * (len(logits) - 1) / (right - left)
    for start in range(0, len(alpha), 1024):
        rows = slice(start, start + 1024)
        a, b = alpha[rows, None], beta[rows, None]
        log_mass = a * log_u + b * log_v + log_coeff
        if lo == 0:
            log_mass[:, 0] += torch.log1p(tail_scale / a[:, 0])
        if hi == 1:
            log_mass[:, -1] += torch.log1p(tail_scale / b[:, 0])
        q = samples * structure[rows, None] + (1 - samples) * detail[rows, None]
        result[rows] = (log_mass.softmax(1) * q.pow(power)).sum(1)
    return result


def compute_global_tqd_quality_normalizer(
    score_pairs,
    *,
    quality_mode: str = "max",
    quality_power: float = 1.0,
    kappa_base: float = 2.0,
    kappa_max: float = 8.0,
    max_skew: float = 0.5,
    use_tqd_distribution: bool = True,
    cdf_bounds: tuple[float, float] = (0.0, 1.0),
) -> float:
    """Compute repeat-weighted E[q], using numerical integration for nonlinear quality."""
    if quality_mode not in TQD_QUALITY_MODES:
        raise ValueError(f"Unsupported TQD quality_mode: {quality_mode!r}")
    power = _validate_quality_power(quality_power)
    skew = _validate_max_skew(max_skew)
    counts = Counter()
    for pair in score_pairs:
        if len(pair) != 2:
            raise ValueError("Each TQD score pair must have two elements (structure, detail)")
        s_val, d_val = float(pair[0]), float(pair[1])
        if not math.isfinite(s_val) or not math.isfinite(d_val) or not (0.0 <= s_val <= 1.0 and 0.0 <= d_val <= 1.0):
            raise ValueError("TQD structure and detail scores must be finite and within [0, 1]")
        counts[(s_val, d_val)] += 1
    if not counts:
        raise ValueError("Cannot compute global TQD normalizer on an empty score collection")

    unique_pairs = torch.tensor(list(counts.keys()), dtype=torch.float64)
    multiplicities = torch.tensor(list(counts.values()), dtype=torch.float64)
    structure, detail = unique_pairs[:, 0], unique_pairs[:, 1]

    if quality_mode == "max":
        expected_per_pair = torch.maximum(structure, detail).pow(power)
    elif quality_mode == "mean":
        expected_per_pair = (0.5 * (structure + detail)).pow(power)
    else:
        if use_tqd_distribution:
            alpha, beta = _tqd_beta_params(structure.float(), detail.float(), kappa_base, kappa_max, max_skew=skew)
            alpha, beta = alpha.double(), beta.double()
        else:
            alpha = torch.ones_like(structure)
            beta = torch.ones_like(detail)
        expected_per_pair = _beta_quality_expectation(structure, detail, alpha, beta, power, cdf_bounds)

    normalizer = float((expected_per_pair * multiplicities).sum().item() / multiplicities.sum().item())
    if not math.isfinite(normalizer) or normalizer <= torch.finfo(torch.float32).tiny:
        raise ValueError("TQD quality weights require at least one non-zero structure or detail score in the dataset")
    return normalizer


def compute_dataset_tqd_quality_normalizer(score_buckets, args) -> float:
    """Average over repeated training images, accounting for per-resolution rejection."""
    tqd_sampling = args.timestep_sampling == "tqd_krea2_shift"
    truncated = tqd_sampling and args.tqd_quality_mode == "timestep" and args.preserve_distribution_shape
    grouped = {}
    for (width, height), pairs in score_buckets.items():
        bounds = (0.0, 1.0)
        if truncated:
            mu = krea2_shift_mu((width // 16) * (height // 16))
            bounds = tqd_cdf_bounds(args.min_timestep, args.max_timestep, mu, args.sigmoid_scale)
        grouped.setdefault(bounds, []).extend(pairs)

    total = sum(len(pairs) for pairs in grouped.values())
    mass = 0.0
    for bounds, pairs in grouped.items():
        if any(s or d for s, d in pairs):
            mass += len(pairs) * compute_global_tqd_quality_normalizer(
                pairs,
                quality_mode=args.tqd_quality_mode,
                quality_power=args.tqd_quality_power,
                kappa_base=args.tqd_kappa_base,
                kappa_max=args.tqd_kappa_max,
                max_skew=args.tqd_max_skew,
                use_tqd_distribution=tqd_sampling,
                cdf_bounds=bounds,
            )
    if mass <= total * torch.finfo(torch.float32).tiny:
        raise ValueError("TQD quality weights require at least one non-zero score in the dataset")
    return mass / total


def normalized_tqd_quality_weights(structure_scores: torch.Tensor, detail_scores: torch.Tensor) -> torch.Tensor:
    """Return mean-one deterministic weights approximating TQD sample retention."""
    return compute_tqd_sample_weights(structure_scores, detail_scores, quality_mode="max", quality_power=1.0)


def sample_structure_detail_tqd(
    structure_scores: torch.Tensor,
    detail_scores: torch.Tensor,
    *,
    kappa_base: float,
    kappa_max: float,
    sigmoid_scale: float,
    max_skew: float = 0.5,
    cdf_samples: torch.Tensor | None = None,
    prepared: PreparedTQDScores | None = None,
    return_cdf: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sample Krea2's pre-shift timestep from per-sample structure/detail scores.

    The Beta draw happens in CDF space. When scores are equal and
    ``kappa_base == 2``, it is uniform; applying the inverse normal CDF then
    reproduces Krea2's native logit-normal sample before resolution shifting.
    """
    if prepared is None:
        structure, detail = _checked_tqd_scores(structure_scores, detail_scores)
        distribution = _tqd_distribution(structure, detail, kappa_base, kappa_max, max_skew=max_skew)
    else:
        structure, distribution = prepared.structure, prepared.distribution

    if cdf_samples is None:
        cdf_samples = distribution.sample()
    else:
        if cdf_samples.shape != structure.shape:
            raise ValueError("TQD CDF samples must match the score tensor shape")

    assert cdf_samples is not None
    eps = torch.finfo(structure.dtype).eps
    u = cdf_samples.to(device=structure.device, dtype=structure.dtype).clamp(eps, 1.0 - eps)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    pre_shift_t = torch.sigmoid(sigmoid_scale * z)
    if return_cdf:
        return pre_shift_t, u
    return pre_shift_t


def noise_quantile(t, args, *, shift, latent_shape):
    """Percentile of a non-TQD draw before affine scaling, or after rejection sampling."""
    sampler = args.timestep_sampling

    def cdf(x):
        if sampler == "uniform":
            return x
        logit = x.logit()
        if sampler == "logsnr":
            return torch.special.ndtr((2 * logit + args.logit_mean) / args.logit_std)
        if sampler == "ideogram4_shift":
            h, w = latent_shape
            return torch.special.ndtr((logit - 0.5 * math.log(h * w / 1024)) / 1.5)
        normal = torch.special.ndtr((logit - math.log(shift)) / args.sigmoid_scale)
        if sampler in ("qinglong_flux", "qinglong_qwen"):
            tail = torch.special.ndtr(2 * logit + 5.36)
            if sampler == "qinglong_qwen":
                return 0.95 * normal + 0.05 * tail
            logsnr = torch.special.ndtr((2 * logit + args.logit_mean) / args.logit_std)
            return 0.79 * normal + 0.11 * logsnr + 0.10 * tail
        return normal

    u = cdf(t)
    if args.preserve_distribution_shape and (args.min_timestep or args.max_timestep is not None):
        lower = 0 if args.min_timestep is None else args.min_timestep
        upper = 1000 if args.max_timestep is None else args.max_timestep
        limits = t.new_tensor([lower / 1000, upper / 1000])
        lo, hi = cdf(limits).unbind()
        u = (u - lo) / (hi - lo)
    return u.clamp(0, 1)


def compute_density_for_timestep_sampling(
    weighting_scheme: str,
    batch_size: int,
    logit_mean: float = None,
    logit_std: float = None,
    mode_scale: float = None,
    *,
    return_quantile=False,
):
    """Compute the density for sampling the timesteps when doing SD3 training.

    Courtesy: This was contributed by Rafie Walker in https://github.com/huggingface/diffusers/pull/8528.

    SD3 paper reference: https://arxiv.org/abs/2403.03206v1.
    """
    if weighting_scheme == "logit_normal":
        # See 3.1 in the SD3 paper ($rf/lognorm(0.00,1.00)$).
        u = torch.normal(mean=logit_mean, std=logit_std, size=(batch_size,), device="cpu")
        if return_quantile:
            quantile = torch.special.ndtr((logit_mean - u) / logit_std)
        u = torch.nn.functional.sigmoid(u)
    elif weighting_scheme == "mode":
        u = torch.rand(size=(batch_size,), device="cpu")
        quantile = u
        u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
    else:
        u = torch.rand(size=(batch_size,), device="cpu")
        if return_quantile:
            quantile = 1 - u  # scheduler indices run from noisy to clean
    if return_quantile:
        return u, quantile
    return u


def get_sigmas(noise_scheduler, timesteps, device, n_dim=4, dtype=torch.float32):
    sigmas = noise_scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = noise_scheduler.timesteps.to(device)
    timesteps = timesteps.to(device)

    # if sum([(schedule_timesteps == t) for t in timesteps]) < len(timesteps):
    if any([(schedule_timesteps == t).sum() == 0 for t in timesteps]):
        # raise ValueError("Some timesteps are not in the schedule / 一部のtimestepsがスケジュールに含まれていません")
        # round to nearest timestep
        logger.warning("Some timesteps are not in the schedule / 一部のtimestepsがスケジュールに含まれていません")
        step_indices = [torch.argmin(torch.abs(schedule_timesteps - t)).item() for t in timesteps]
    else:
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def compute_loss_weighting_for_sd3(weighting_scheme: str, noise_scheduler, timesteps, device, dtype):
    """Computes loss weighting scheme for SD3 training.

    Courtesy: This was contributed by Rafie Walker in https://github.com/huggingface/diffusers/pull/8528.

    SD3 paper reference: https://arxiv.org/abs/2403.03206v1.
    """
    if weighting_scheme == "sigma_sqrt" or weighting_scheme == "cosmap":
        sigmas = get_sigmas(noise_scheduler, timesteps, device, n_dim=5, dtype=dtype)
        if weighting_scheme == "sigma_sqrt":
            weighting = (sigmas**-2.0).float()
        else:
            bot = 1 - 2 * sigmas + 2 * sigmas**2
            weighting = 2 / (math.pi * bot)
    else:
        weighting = None  # torch.ones_like(sigmas)
    return weighting
