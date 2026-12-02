"""Writes sampler_ref.json: ComfyUI's schedulers and `sample_er_sde` / `sample_euler` on a mock
flow model with injected noise, as the reference for `semantic-image-local/tests/sampler.rs`.

Run from a ComfyUI checkout (rev 77a66bf3) with its requirements and CPU torch installed:

    cd ComfyUI && python -I path/to/sampler_ref.py path/to/sampler_ref.json
"""
import json
import os
import sys

out = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.getcwd())
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()

import torch  # noqa: E402
import comfy.model_sampling as ms  # noqa: E402
import comfy.samplers as samplers  # noqa: E402
import comfy.k_diffusion.sampling as kds  # noqa: E402


class FluxConst(ms.ModelSamplingFlux, ms.CONST):
    pass


sampling = FluxConst()
sampling.set_parameters(shift=1.15)

schedules = {}
for steps in (1, 4, 10, 25):
    schedules[f"normal_{steps}"] = samplers.normal_scheduler(sampling, steps).tolist()
    schedules[f"simple_{steps}"] = samplers.simple_scheduler(sampling, steps).tolist()


class Patcher:
    def get_model_object(self, name):
        assert name == "model_sampling"
        return sampling


class Inner:
    model_patcher = Patcher()


class Model:
    """Denoised of the mock velocity v = 0.3 x + sigma (+ a fixed spatial pattern)."""

    inner_model = Inner()

    def __init__(self, pattern):
        self.pattern = pattern
        self.calls = []

    def __call__(self, x, sigma, **kwargs):
        s = sigma.reshape(-1, 1, 1, 1)
        self.calls.append(float(sigma[0]))
        v = 0.3 * x + s + self.pattern
        return x - s * v


shape = (1, 4, 3, 5)
g = torch.Generator().manual_seed(7)
dtype = torch.float64
x0 = torch.randn(shape, generator=g, dtype=dtype)
pattern = torch.randn(shape, generator=g, dtype=dtype) * 0.1

runs = {}
for steps in (4, 10):
    sigmas = samplers.normal_scheduler(sampling, steps).to(dtype)
    eps = [torch.randn(shape, generator=g, dtype=dtype) for _ in range(steps)]
    it = iter(eps)
    model = Model(pattern)
    x = kds.sample_er_sde(model, x0.clone(), sigmas, disable=True,
                          noise_sampler=lambda s, sn: next(it))
    model_e = Model(pattern)
    xe = kds.sample_euler(model_e, x0.clone(), sigmas, disable=True)
    runs[f"normal_{steps}"] = {
        "sigmas": sigmas.tolist(),
        "eps": [e.flatten().tolist() for e in eps],
        "er_sde": x.flatten().tolist(),
        "er_sde_model_sigmas": model.calls,
        "euler": xe.flatten().tolist(),
    }

with open(out, "w") as f:
    json.dump({
        "shift": 1.15,
        "schedules": schedules,
        "shape": list(shape),
        "x0": x0.flatten().tolist(),
        "pattern": pattern.flatten().tolist(),
        "runs": runs,
    }, f)
print("wrote", out)
