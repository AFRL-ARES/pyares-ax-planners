"""Pure-NumPy synthetic response surface generator for SOBO and MOBO benchmarking.

Replaces the legacy C-extension `noise` dependency with deterministic multi-octave
Fourier/trigonometric smooth noise so benchmarks install cleanly on Python 3.11-3.13+.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


class SyntheticProcessResponse:
    """N-dimensional Gaussian mixture + smooth multi-octave Fourier noise landscape."""

    def __init__(
        self,
        param_bounds: Mapping[str, tuple[float, float]],
        output_bounds: tuple[float, float] = (0.0, 1.0),
        num_gaussians: int = 5,
        noise_scale: float = 0.1,
        noise_frequency: float = 2.0,
        noise_octaves: int = 3,
        seed: int | None = None,
        calibration_samples: int = 4096,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.param_bounds = {k: (float(v[0]), float(v[1])) for k, v in param_bounds.items()}
        self.param_names = sorted(self.param_bounds.keys())
        self.dims = len(self.param_names)
        self.output_bounds = (float(output_bounds[0]), float(output_bounds[1]))
        self.noise_scale = float(noise_scale)
        self.noise_frequency = float(noise_frequency)
        self.noise_octaves = max(1, int(noise_octaves))

        lows = np.array([self.param_bounds[p][0] for p in self.param_names], dtype=float)
        highs = np.array([self.param_bounds[p][1] for p in self.param_names], dtype=float)
        self._lows = lows
        self._spans = np.maximum(highs - lows, 1e-12)

        # Gaussian mixture peaks/valleys
        self._centers = self.rng.uniform(lows, highs, size=(num_gaussians, self.dims))
        self._bandwidths = self._spans[None, :] * self.rng.uniform(0.1, 0.5, size=(num_gaussians, self.dims))
        self._amplitudes = self.rng.uniform(-1.0, 2.0, size=(num_gaussians,))

        # Deterministic smooth multi-octave Fourier noise parameters
        self._wave_vectors: list[np.ndarray] = []
        self._wave_phases: list[np.ndarray] = []
        self._wave_weights: list[float] = []
        n_modes = max(4, 2 * self.dims)
        for octave in range(self.noise_octaves):
            freq = self.noise_frequency * (2.0**octave)
            self._wave_vectors.append(self.rng.normal(scale=freq * np.pi, size=(n_modes, self.dims)))
            self._wave_phases.append(self.rng.uniform(0.0, 2.0 * np.pi, size=(n_modes,)))
            self._wave_weights.append(0.5**octave)
        self._weight_norm = sum(self._wave_weights) * np.sqrt(n_modes)

        self.raw_min = 0.0
        self.raw_max = 1.0
        self._calibrate_bounds(calibration_samples)

    def _raw_evaluate_batch(self, points: np.ndarray) -> np.ndarray:
        """Evaluate shape (N, D) array of physical parameter points."""
        # Gaussian component: (N, G, D)
        diff = points[:, None, :] - self._centers[None, :, :]
        denom = 2.0 * (self._bandwidths[None, :, :] ** 2)
        gaussian_sum = np.exp(-np.sum((diff**2) / denom, axis=2)) @ self._amplitudes

        # Normalized [0, 1] coordinates for smooth Fourier noise
        norm_pts = (points - self._lows[None, :]) / self._spans[None, :]
        noise_sum = np.zeros(len(points), dtype=float)
        for k_mat, phases, weight in zip(self._wave_vectors, self._wave_phases, self._wave_weights):
            proj = norm_pts @ k_mat.T + phases[None, :]
            noise_sum += weight * np.sum(np.sin(proj), axis=1)
        noise_val = noise_sum / self._weight_norm
        return gaussian_sum + self.noise_scale * noise_val

    def _calibrate_bounds(self, num_samples: int) -> None:
        samples = self.rng.uniform(self._lows, self._lows + self._spans, size=(num_samples, self.dims))
        raw = self._raw_evaluate_batch(samples)
        self.raw_min = float(np.min(raw))
        self.raw_max = float(np.max(raw))
        if np.isclose(self.raw_min, self.raw_max):
            self.raw_max = self.raw_min + 1e-9

    def evaluate(self, params: Mapping[str, float]) -> float:
        """Evaluate a single parameter mapping and return a scaled float in `output_bounds`."""
        pt = np.array([[float(params[k]) for k in self.param_names]], dtype=float)
        raw = float(self._raw_evaluate_batch(pt)[0])
        t_min, t_max = self.output_bounds
        scaled = t_min + ((raw - self.raw_min) * (t_max - t_min)) / (self.raw_max - self.raw_min)
        return float(np.clip(scaled, t_min, t_max))


class MultiObjectiveSyntheticResponse:
    """Wrapper producing multiple competing objectives over the same parameter space."""

    def __init__(
        self,
        param_bounds: Mapping[str, tuple[float, float]],
        objective_names: tuple[str, ...] = ("score", "cost"),
        seed: int | None = None,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.surfaces = {
            name: SyntheticProcessResponse(
                param_bounds=param_bounds,
                output_bounds=(0.0, 1.0),
                num_gaussians=int(rng.integers(3, 8)),
                noise_scale=float(rng.uniform(0.05, 0.15)),
                noise_frequency=float(rng.uniform(1.0, 4.0)),
                seed=int(rng.integers(1, 10**9)),
            )
            for name in objective_names
        }

    def evaluate(self, params: Mapping[str, float]) -> dict[str, float]:
        return {name: surface.evaluate(params) for name, surface in self.surfaces.items()}
