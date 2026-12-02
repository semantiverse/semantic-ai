"""Krea 2 txt2img reference fixtures, computed with ComfyUI's own modules.

ComfyUI (and ComfyUI-GGUF under custom_nodes/) is imported in-process from --comfy, so every
number comes from the exact implementation the ComfyUI workflow runs. No server, no node graph:
loaders and nodes are called directly. See README.md for the fixture layouts.

    python krea2_ref.py --comfy <ComfyUI dir> --out <dir> tokens
    python krea2_ref.py ... sampler
    python krea2_ref.py ... te   --te <qwen3vl_4b*.safetensors>
    python krea2_ref.py ... vae  --vae <qwen_image_vae.safetensors>
    python krea2_ref.py ... dit  --dit <krea2 *.gguf>              (needs te.safetensors in --out)
    python krea2_ref.py ... e2e  --size 1024 --steps 10 [--cpu] [--cfg 5 --negative "blurry"]   (full workflow)

Every subcommand except e2e forces ComfyUI onto the CPU in float32.
"""

import argparse
import json
import os
import sys
import threading
import time

PROMPTS = [
    "A casual smartphone photo of a red fox sitting in a snowy forest, natural light",
    "a cat",
]
TOKEN_PROMPTS = PROMPTS + [
    "",
    " leading and  double  spaces, tabs\tand\nnewlines \n",
    "Ünïcödé: café, naïve, Straße, 東京タワー, 你好世界, Привет, 🦊🌲❄️ emoji and ½ ™",
    "Numbers 1234567890 3.14159 1,000,000 and 2026-11-30, CAPS, MiXeD, don't, it's, we'll",
    "comfy escapes: \\(not weighted\\) (weighted:1.2) [brackets] {braces} <angle> a\\b",
    "code-ish: fn main() { println!(\"hi\"); } // x+=1; <|im_end|> literal",
]
FOX = PROMPTS[0]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- comfy bootstrap

def setup_comfy(comfy_dir, comfy_args):
    """Imports ComfyUI with the given CLI flags (parsed exactly like main.py does)."""
    comfy_dir = os.path.realpath(comfy_dir)
    sys.path.insert(0, comfy_dir)
    os.chdir(comfy_dir)
    import comfy.options
    comfy.options.enable_args_parsing()
    argv, sys.argv = sys.argv, [os.path.join(comfy_dir, "main.py")] + comfy_args
    try:
        import comfy.cli_args  # noqa: F401  (parses sys.argv on import)
    finally:
        sys.argv = argv
    import torch
    torch.manual_seed(0)
    return comfy_dir


def load_gguf_module(comfy_dir):
    import importlib
    sys.path.insert(0, os.path.join(comfy_dir, "custom_nodes"))
    return importlib.import_module("ComfyUI-GGUF")


def cpu_f32():
    return ["--cpu", "--force-fp32", "--fp32-unet", "--fp32-vae", "--fp32-text-enc",
            "--disable-smart-memory"]


def save(path, tensors, meta=None):
    import torch
    from safetensors.torch import save_file
    out = {}
    for k, v in tensors.items():
        v = v.detach().to("cpu")
        if v.is_floating_point() and v.dtype != torch.float64:
            v = v.to(torch.float32)
        out[k] = v.contiguous().clone()
    meta = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in (meta or {}).items()}
    save_file(out, path, metadata=meta)
    size = os.path.getsize(path)
    log(f"wrote {path} ({len(out)} tensors, {size / 1e6:.1f} MB)")


def comfy_rev(comfy_dir):
    import subprocess
    def rev(d):
        try:
            return subprocess.check_output(["git", "-C", d, "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            return "unknown"
    return {"comfyui_rev": rev(comfy_dir),
            "comfyui_gguf_rev": rev(os.path.join(comfy_dir, "custom_nodes", "ComfyUI-GGUF"))}


class Hooks:
    """Records forward outputs of named submodules."""

    def __init__(self):
        self.out = {}
        self.handles = []

    def add(self, name, module, pick=lambda o: o, squeeze_t=False):
        def hook(_m, _i, o):
            o = pick(o)
            if squeeze_t and o.ndim == 5:
                o = o[:, :, 0]
            self.out[name] = o.detach().float().cpu().clone()
        self.handles.append(module.register_forward_hook(hook))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# --------------------------------------------------------------------------- tokens

def krea2_tokenizer():
    import comfy.text_encoders.krea2
    return comfy.text_encoders.krea2.Krea2Tokenizer()


def template_end(ids):
    """Same logic as Krea2TEModel.encode_token_weights."""
    te, count = -1, 0
    for i, v in enumerate(ids):
        if v == 151644 and count < 2:
            te, count = i, count + 1
    if len(ids) > te + 3 and ids[te + 1] == 872 and ids[te + 2] == 198:
        te += 3
    return te


def cmd_tokens(a):
    setup_comfy(a.comfy, cpu_f32())
    import torch
    tok = krea2_tokenizer()
    inner = tok.qwen3vl_4b  # SDTokenizer wrapping transformers' Qwen2Tokenizer
    entries, tensors = [], {}
    for i, p in enumerate(TOKEN_PROMPTS):
        pairs = tok.tokenize_with_weights(p)["qwen3vl_4b"]
        assert len(pairs) == 1, "Krea2 tokenizer never splits into chunks"
        ids = [int(t[0]) for t in pairs[0]]
        raw = list(inner.tokenizer(p)["input_ids"]) if p else []
        te_ = template_end(ids)
        entries.append({"prompt": p, "ids": ids, "template_end": te_, "kept_ids": ids[te_:], "raw_prompt_ids": raw})
        tensors[f"p{i}.ids"] = torch.tensor(ids, dtype=torch.int64)
        tensors[f"p{i}.raw_prompt_ids"] = torch.tensor(raw, dtype=torch.int64)
        log(f"p{i}: {len(ids)} tokens, template_end {te_}")
    meta = {"prompts": TOKEN_PROMPTS, **comfy_rev(a.comfy)}
    with open(os.path.join(a.out, "tokens.json"), "w") as f:
        json.dump({"meta": meta, "entries": entries}, f, ensure_ascii=False, indent=1)
    save(os.path.join(a.out, "tokens.safetensors"), tensors, meta)


# --------------------------------------------------------------------------- text encoder

def find_llama(root):
    for _n, m in root.named_modules():
        if hasattr(m, "layers") and hasattr(m, "embed_tokens") and len(m.layers) == 36:
            return m
    raise RuntimeError("Qwen3 text model not found")


def cmd_te(a):
    setup_comfy(a.comfy, cpu_f32())
    import torch
    import comfy.sd
    clip = comfy.sd.load_clip(ckpt_paths=[a.te], clip_type=comfy.sd.CLIPType.KREA2,
                              model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")})
    llama = find_llama(clip.cond_stage_model)
    log("TE param dtypes:", sorted({str(p.dtype) for p in llama.parameters()}))
    tensors, meta = {}, {"prompts": PROMPTS, "te_file": os.path.basename(a.te), **comfy_rev(a.comfy)}
    for pi, prompt in enumerate(PROMPTS):
        hooks = Hooks()
        hooks.add("embed", llama.embed_tokens)
        for li in (0, 1, 34):
            hooks.add(f"layer{li}_out", llama.layers[li], pick=lambda o: o[0] if isinstance(o, tuple) else o)
        tokens = clip.tokenize(prompt)
        ids = [int(t[0]) for t in tokens["qwen3vl_4b"][0]]
        t0 = time.time()
        with torch.inference_mode():
            cond = clip.encode_from_tokens_scheduled(tokens)[0][0]
        hooks.remove()
        te_ = template_end(ids)
        b, seq, flat = cond.shape
        assert flat == 12 * 2560 and seq == len(ids) - te_, (cond.shape, len(ids), te_)
        log(f"p{pi}: {len(ids)} tokens, cond {tuple(cond.shape)} {cond.dtype}, {time.time() - t0:.1f}s")
        tensors[f"p{pi}.ids"] = torch.tensor(ids, dtype=torch.int64)
        tensors[f"p{pi}.template_end"] = torch.tensor([te_], dtype=torch.int64)
        tensors[f"p{pi}.cond"] = cond.reshape(b, seq, 12, 2560)
        for k, v in hooks.out.items():
            tensors[f"p{pi}.{k}"] = v
    save(os.path.join(a.out, "te.safetensors"), tensors, meta)


# --------------------------------------------------------------------------- sampler

def flux_model_sampling(shift=1.15):
    import types
    import comfy.model_base
    cfg = types.SimpleNamespace(sampling_settings={"shift": shift, "multiplier": 1.0})
    return comfy.model_base.model_sampling(cfg, comfy.model_base.ModelType.FLUX)


class MockDenoiser:
    """Deterministic stand-in for the CFGGuider-wrapped model passed to k-diffusion samplers.

    velocity v(x, s) = (x - x0) / s + 0.2 * tanh(x);  denoised = CONST.calculate_denoised = x - s * v
    """

    def __init__(self, ms, x0):
        import types
        self.ms, self.x0 = ms, x0
        self.inner_model = types.SimpleNamespace(model_patcher=types.SimpleNamespace(get_model_object=lambda _n: ms))
        self.calls = []

    def __call__(self, x, sigma, **_kw):
        import torch
        s = sigma.reshape(-1, *([1] * (x.ndim - 1)))
        v = (x - self.x0) / s + 0.2 * torch.tanh(x)
        self.calls.append(float(sigma[0]))
        return self.ms.calculate_denoised(sigma, v, x)


def run_sampler(sample_fn, ms, x0, noise, sigmas, eps):
    calls = {"i": 0}

    def noise_sampler(_s, _sn):
        e = eps[calls["i"]]
        calls["i"] += 1
        return e.clone()

    xs, ds = [], []
    model = MockDenoiser(ms, x0)
    cb = lambda d: (xs.append(d["x"].clone()), ds.append(d["denoised"].clone()))
    kw = {"noise_sampler": noise_sampler} if sample_fn.__name__ == "sample_er_sde" else {}
    out = sample_fn(model, noise.clone(), sigmas, extra_args={}, callback=cb, disable=True, **kw)
    import torch
    return torch.stack(xs + [out]), torch.stack(ds), calls["i"], model.calls


def cmd_sampler(a):
    setup_comfy(a.comfy, cpu_f32())
    import torch
    import comfy.samplers
    import comfy.k_diffusion.sampling as kds
    here = os.path.dirname(os.path.realpath(__file__))
    sys.path.insert(0, here)
    import er_sde_coeffs

    ms = flux_model_sampling(1.15)
    tensors = {
        "ms.sigmas_table": ms.sigmas,
        "ms.sigma_min": ms.sigma_min.reshape(1),
        "ms.sigma_max": ms.sigma_max.reshape(1),
        "ms.percent_to_sigma_1e-4": torch.tensor([ms.percent_to_sigma(1e-4)]),
    }
    for sched in ("normal", "simple"):
        for steps in (1, 2, 4, 10, 20, 30):
            tensors[f"sigmas.{sched}.{steps}"] = comfy.samplers.calculate_sigmas(ms, sched, steps)

    shape = (1, 16, 8, 8)
    g = torch.Generator().manual_seed(1234)
    noise = torch.randn(shape, generator=g)
    x0 = torch.randn(shape, generator=g) * 0.5
    steps = 10
    eps = torch.randn((steps,) + shape, generator=g)
    sigmas = tensors["sigmas.normal.10"]
    tensors.update({"mock.x0": x0, "noise": noise, "eps": eps, "sigmas": sigmas})
    meta = {"mock": "v = (x - x0)/sigma + 0.2*tanh(x); denoised = x - sigma*v", "steps": steps,
            "scheduler": "normal", "shift": 1.15, **comfy_rev(a.comfy)}

    for dt, tag in ((torch.float32, "f32"), (torch.float64, "f64")):
        ms_d = flux_model_sampling(1.15).to(dt) if dt == torch.float64 else ms
        sig = sigmas.to(dt)
        xs, ds, n_eps, calls = run_sampler(kds.sample_er_sde, ms_d, x0.to(dt), noise.to(dt), sig, eps.to(dt))
        assert n_eps == steps - 1, n_eps  # no noise is drawn on the last (sigma_next == 0) step
        tensors[f"er_sde.{tag}.x"] = xs
        tensors[f"er_sde.{tag}.denoised"] = ds
        tensors[f"er_sde.{tag}.model_sigmas"] = torch.tensor(calls, dtype=torch.float64)
        sig_off = kds.offset_first_sigma_for_snr(sig, ms_d)
        tensors[f"er_sde.{tag}.sigmas_offset"] = sig_off
        tensors[f"er_sde.{tag}.er_lambdas"] = kds.sigma_to_half_log_snr(sig_off, ms_d).neg().exp()
        xs_e, ds_e, _, _ = run_sampler(kds.sample_euler, ms_d, x0.to(dt), noise.to(dt), sig, eps.to(dt))
        tensors[f"euler.{tag}.x"] = xs_e
        tensors[f"euler.{tag}.denoised"] = ds_e
    # The pure-Python (float64, torch-free) port's per-step coefficients for the same sigmas.
    coeffs = er_sde_coeffs.coefficients([float(s) for s in sigmas], float(ms.percent_to_sigma(1e-4)))
    tensors["er_sde.coeffs"] = torch.tensor([[c[k] for k in er_sde_coeffs.COLUMNS] for c in coeffs], dtype=torch.float64)
    meta["er_sde.coeffs.columns"] = er_sde_coeffs.COLUMNS
    save(os.path.join(a.out, "sampler.safetensors"), tensors, meta)


# --------------------------------------------------------------------------- VAE

def vae_taps(vae):
    m = vae.first_stage_model
    d = m.decoder
    hooks = Hooks()
    hooks.add("conv2", m.conv2, squeeze_t=True)
    hooks.add("dec.conv1", d.conv1, squeeze_t=True)
    hooks.add("dec.middle", d.middle[-1], squeeze_t=True)  # middle/head are iterated, not called
    for i in (2, 3, 7, 11, 14):
        hooks.add(f"dec.up{i}", d.upsamples[i], squeeze_t=True)
    hooks.add("dec.head_norm", d.head[0], squeeze_t=True)
    hooks.add("raw", d.head[-1], squeeze_t=True)
    return hooks


def decode_case(vae, latent, taps):
    """latent: model-space [1,16,h,w]. Returns tensors dict."""
    import numpy as np
    import torch
    import comfy.latent_formats
    fmt = comfy.latent_formats.Wan21()
    z = fmt.process_out(latent.unsqueeze(2))  # what KSampler hands to VAEDecode is process_out'ed
    hooks = vae_taps(vae) if taps else Hooks()
    if not taps:
        hooks.add("raw", vae.first_stage_model.decoder.head[-1], squeeze_t=True)
    t0 = time.time()
    with torch.inference_mode():
        img = vae.decode(z)
    log(f"decode {tuple(latent.shape)} -> {tuple(img.shape)} in {time.time() - t0:.1f}s")
    hooks.remove()
    img = img.reshape(-1, *img.shape[-3:])  # VAEDecode: [B,H,W,3]
    u8 = np.clip(255.0 * img[0].float().numpy(), 0, 255).astype(np.uint8)  # SaveImage
    out = {"latent": latent, "z": z[:, :, 0], "image": img, "image_u8": torch.from_numpy(u8)}
    out.update(hooks.out)
    return out


def load_vae(path):
    import comfy.sd
    import comfy.utils
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    return vae


def cmd_vae(a):
    setup_comfy(a.comfy, cpu_f32())
    import torch
    vae = load_vae(a.vae)
    log("VAE dtype", vae.vae_dtype, "device", vae.device)
    tensors, meta = {}, {"vae_file": os.path.basename(a.vae), **comfy_rev(a.comfy)}
    g = torch.Generator().manual_seed(42)
    lat256 = torch.randn((1, 16, 32, 32), generator=g)
    for k, v in decode_case(vae, lat256, taps=True).items():
        tensors[f"d256.{k}"] = v
    src = "randn(seed 42)"
    if a.latent_from and os.path.exists(a.latent_from):
        from safetensors.torch import load_file
        full = load_file(a.latent_from)["latent"]
        h, w = full.shape[-2:]
        lat512 = full[:, :, (h - 64) // 2:(h - 64) // 2 + 64, (w - 64) // 2:(w - 64) // 2 + 64].contiguous()
        src = f"center 64x64 crop of {os.path.basename(a.latent_from)}:latent"
    else:
        lat512 = torch.randn((1, 16, 64, 64), generator=g)
    for k, v in decode_case(vae, lat512, taps=False).items():
        if k != "image":  # image_u8 + raw are enough at 512
            tensors[f"d512.{k}"] = v
    meta["d256.latent"] = "randn(seed 42)"
    meta["d512.latent"] = src
    save(os.path.join(a.out, "vae.safetensors"), tensors, meta)


# --------------------------------------------------------------------------- DiT

def load_dit_gguf(comfy_dir, path):
    gg = load_gguf_module(comfy_dir)
    import comfy.sd
    ops = gg.nodes.GGMLOps()
    ops.Linear.dequant_dtype = None
    ops.Linear.patch_dtype = None
    sd, extra = gg.loader.gguf_sd_loader(path)
    model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"custom_operations": ops},
                                                     metadata=extra.get("metadata", {}))
    return gg.nodes.GGUFModelPatcher.clone(model)


def cmd_dit(a):
    setup_comfy(a.comfy, cpu_f32())
    import torch
    from safetensors.torch import load_file
    te = load_file(os.path.join(a.out, "te.safetensors"))
    cond = te["p0.cond"]  # [1, L', 12, 2560]
    patcher = load_dit_gguf(a.comfy, a.dit)
    dm = patcher.model.diffusion_model
    log("DiT", type(dm).__name__, "blocks", len(dm.blocks), "manual_cast", patcher.model.manual_cast_dtype,
        "dtype", patcher.model.get_dtype())
    g = torch.Generator().manual_seed(7)
    h = a.size // 8
    x = torch.randn((1, 16, h, h), generator=g)
    sigma = torch.tensor([a.sigma])
    ctx = cond.reshape(1, cond.shape[1], -1)
    tensors = {"x": x, "sigma": sigma, "context_in": cond}
    blocks = sorted({0, 1, len(dm.blocks) // 2, len(dm.blocks) - 1})

    def forward(tag, block_taps):
        hooks = Hooks()
        hooks.add("img_in", dm.first)
        hooks.add("t", dm.tmlp)
        hooks.add("tvec", dm.tproj)
        hooks.add("pe", dm.pe_embedder)
        tf = dm.txtfusion
        hooks.add("txtfusion.layerwise0", tf.layerwise_blocks[0])
        hooks.add("txtfusion.layerwise1", tf.layerwise_blocks[1])
        hooks.add("txtfusion.projector", tf.projector)
        hooks.add("txtfusion.out", tf)
        hooks.add("context", dm.txtmlp)
        hooks.add("block0.attn", dm.blocks[0].attn)
        hooks.add("block0.mlp", dm.blocks[0].mlp)
        for bi in block_taps:
            hooks.add(f"block{bi}", dm.blocks[bi])
        hooks.add("last", dm.last)
        t0 = time.time()
        with torch.inference_mode():
            out = dm(x, sigma, ctx)
        log(f"{tag}: forward with {len(dm.blocks)} blocks in {time.time() - t0:.1f}s")
        hooks.remove()
        return out, hooks.out

    full_blocks = dm.blocks
    out, taps = forward("full", blocks)
    tensors["out"] = out
    tensors.update(taps)
    if a.layers:
        dm.blocks = torch.nn.ModuleList(list(full_blocks)[:a.layers])
        out_n, taps_n = forward(f"l{a.layers}", [])
        dm.blocks = full_blocks
        tensors[f"l{a.layers}.last"] = taps_n["last"]
        tensors[f"l{a.layers}.out"] = out_n
    meta = {"dit_file": os.path.basename(a.dit), "size": a.size, "sigma": a.sigma, "block_taps": blocks,
            "layers_variant": a.layers, "context": "te.safetensors p0.cond (prompt 0)",
            "dequant": "ComfyUI-GGUF default (Q4_0 scale*q computed in float16, then cast to f32)",
            **comfy_rev(a.comfy)}
    save(os.path.join(a.out, "dit.safetensors"), tensors, meta)


# --------------------------------------------------------------------------- end to end

class MemSampler:
    """Samples process RSS / phys footprint and MPS allocations in the background."""

    def __init__(self, period=0.1):
        import psutil
        self.proc = psutil.Process()
        self.peak = {"rss": 0, "mps_driver": 0, "mps_current": 0}
        self.period, self.stop_ev = period, threading.Event()
        self.th = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        import torch
        self.peak["rss"] = max(self.peak["rss"], self.proc.memory_info().rss)
        if torch.backends.mps.is_available():
            self.peak["mps_driver"] = max(self.peak["mps_driver"], torch.mps.driver_allocated_memory())
            self.peak["mps_current"] = max(self.peak["mps_current"], torch.mps.current_allocated_memory())

    def run(self):
        while not self.stop_ev.is_set():
            try:
                self.sample()
            except Exception:
                pass
            time.sleep(self.period)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *e):
        self.stop_ev.set()
        self.th.join()
        self.sample()


def cmd_e2e(a):
    flags = ["--force-fp16", "--use-pytorch-cross-attention", "--disable-xformers"]  # the Mac server's flags
    if a.cpu:
        flags = cpu_f32()
    comfy_dir = setup_comfy(a.comfy, flags)
    import numpy as np
    import torch
    from PIL import Image
    import folder_paths
    import utils.extra_config
    for f in [os.path.join(comfy_dir, "extra_model_paths.yaml")] + ([a.extra_paths] if a.extra_paths else []):
        if os.path.isfile(f):
            utils.extra_config.load_extra_path_config(f)
    folder_paths.add_model_folder_path("diffusion_models", os.path.dirname(a.dit))
    folder_paths.add_model_folder_path("text_encoders", os.path.dirname(a.te))
    folder_paths.add_model_folder_path("vae", os.path.dirname(a.vae))
    import nodes
    import latent_preview
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.k_diffusion.sampling as kds
    gg = load_gguf_module(comfy_dir)
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    # Record what the sampler draws, without changing it.
    drawn, steps_x, steps_d = [], [], []
    orig_ns = kds.default_noise_sampler

    def recording_noise_sampler(x, seed=None):
        ns = orig_ns(x, seed=seed)

        def f(s, sn):
            e = ns(s, sn)
            drawn.append(e.detach().float().cpu().clone())
            return e
        return f
    kds.default_noise_sampler = recording_noise_sampler
    orig_cb = latent_preview.prepare_callback

    def recording_callback(model, steps, x0_output_dict=None):
        cb = orig_cb(model, steps, x0_output_dict)

        def f(step, x0, x, total):
            steps_x.append(x.detach().float().cpu().clone())
            steps_d.append(x0.detach().float().cpu().clone())
            return cb(step, x0, x, total)
        return f
    latent_preview.prepare_callback = recording_callback

    times = {}
    seed, steps, cfg = a.seed, a.steps, a.cfg
    with MemSampler() as mem, torch.inference_mode():
        t_all = time.time()
        t = time.time()
        clip = nodes.CLIPLoader().load_clip(os.path.basename(a.te), type="krea2")[0]
        times["te_load"] = time.time() - t
        t = time.time()
        positive = nodes.CLIPTextEncode().encode(clip, a.prompt)[0]
        negative = nodes.CLIPTextEncode().encode(clip, a.negative)[0]
        times["te_encode"] = time.time() - t
        t = time.time()
        model = gg.nodes.UnetLoaderGGUF().load_unet(os.path.basename(a.dit))[0]
        times["dit_load"] = time.time() - t
        # With guidance, record the conditional and unconditional predictions of every step.
        cond_d, uncond_d = [], []
        if cfg != 1.0:
            model = model.clone()

            def post_cfg(args):
                cond_d.append(args["cond_denoised"].detach().float().cpu().clone())
                uncond_d.append(args["uncond_denoised"].detach().float().cpu().clone())
                return args["denoised"]
            model.set_model_sampler_post_cfg_function(post_cfg)
        try:
            latent = EmptySD3LatentImage.execute(width=a.size, height=a.size, batch_size=1)[0]
        except Exception:
            latent = {"samples": torch.zeros([1, 16, a.size // 8, a.size // 8], device=mm.intermediate_device(),
                                             dtype=mm.intermediate_dtype()), "downscale_ratio_spacial": 8}
        t = time.time()
        samples = nodes.common_ksampler(model, seed, steps, cfg, "er_sde", "normal", positive, negative, latent)[0]
        times["sample"] = time.time() - t
        t = time.time()
        vae = nodes.VAELoader().load_vae(os.path.basename(a.vae))[0]
        times["vae_load"] = time.time() - t
        t = time.time()
        image = nodes.VAEDecode().decode(vae, samples)[0]
        times["vae_decode"] = time.time() - t
        times["total"] = time.time() - t_all
    kds.default_noise_sampler = orig_ns
    latent_preview.prepare_callback = orig_cb

    # Reconstruct the initial noise and the sigmas exactly as common_ksampler/KSampler do.
    lat_in = comfy.sample.fix_empty_latent_channels(model, latent["samples"], 8, None)
    noise = comfy.sample.prepare_noise(lat_in, seed, None)
    ksampler = comfy.samplers.KSampler(model, steps=steps, device=model.load_device, sampler="er_sde",
                                       scheduler="normal", denoise=1.0, model_options=model.model_options)
    sigmas = ksampler.sigmas.cpu()
    x0_vs_noise = float((steps_x[0].float() - noise.float()).abs().max())
    cond = positive[0][0]
    b, seq, flat = cond.shape
    tensors = {
        "noise": noise[:, :, 0], "sigmas": sigmas, "cond": cond.reshape(b, seq, 12, 2560),
        "eps": torch.stack(drawn)[:, :, :, 0] if drawn else torch.zeros(0),
        "x_steps": torch.stack(steps_x)[:, :, :, 0], "denoised_steps": torch.stack(steps_d)[:, :, :, 0],
        "latent": samples["samples"][:, :, 0], "image": image,
    }
    tok = clip.tokenize(a.prompt)
    tensors["ids"] = torch.tensor([int(t_[0]) for t_ in tok["qwen3vl_4b"][0]], dtype=torch.int64)
    if cfg != 1.0:
        unc = negative[0][0]
        ub, useq, _ = unc.shape
        tensors["uncond"] = unc.reshape(ub, useq, 12, 2560)
        tok = clip.tokenize(a.negative)
        tensors["negative_ids"] = torch.tensor([int(t_[0]) for t_ in tok["qwen3vl_4b"][0]], dtype=torch.int64)
        tensors["cond_denoised_steps"] = torch.stack(cond_d)[:, :, :, 0]
        tensors["uncond_denoised_steps"] = torch.stack(uncond_d)[:, :, :, 0]
    tag = f"e2e_{a.size}" + ("_cpu" if a.cpu else "") + (f"_cfg{a.cfg:g}" if cfg != 1.0 else "")
    png = os.path.join(a.out, tag + ".png")
    Image.fromarray(np.clip(255.0 * image[0].float().cpu().numpy(), 0, 255).astype(np.uint8)).save(png)
    dev = mm.get_torch_device()
    meta = {
        "prompt": a.prompt, "negative": a.negative, "seed": seed, "steps": steps, "cfg": cfg, "sampler": "er_sde",
        "scheduler": "normal", "size": a.size, "device": str(dev), "comfy_flags": flags,
        "unet_dtype": str(model.model.get_dtype()), "manual_cast_dtype": str(model.model.manual_cast_dtype),
        "vae_dtype": str(vae.vae_dtype), "te_dtype": str(clip.cond_stage_model.dtypes if hasattr(clip.cond_stage_model, "dtypes") else ""),
        "x_steps0_minus_noise_maxabs": x0_vs_noise, "times_s": times, "peak_bytes": mem.peak, "torch": torch.__version__,
        "files": {"dit": os.path.basename(a.dit), "te": os.path.basename(a.te), "vae": os.path.basename(a.vae)},
        **comfy_rev(comfy_dir),
    }
    log(json.dumps({k: meta[k] for k in ("device", "unet_dtype", "manual_cast_dtype", "vae_dtype", "times_s", "peak_bytes")}, indent=1))
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    save(os.path.join(a.out, tag + ".safetensors"), tensors, meta)


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comfy", default=os.environ.get("COMFYUI_DIR"), required="COMFYUI_DIR" not in os.environ)
    p.add_argument("--out", required=True)
    p.add_argument("--dit", default=os.environ.get("KREA2_DIT"))
    p.add_argument("--te", default=os.environ.get("KREA2_TE"))
    p.add_argument("--vae", default=os.environ.get("KREA2_VAE"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens")
    sub.add_parser("te")
    sub.add_parser("sampler")
    v = sub.add_parser("vae")
    v.add_argument("--latent-from", help="e2e_*.safetensors whose latent is center-cropped for the 512 case")
    d = sub.add_parser("dit")
    d.add_argument("--size", type=int, default=256)
    d.add_argument("--sigma", type=float, default=0.7)
    d.add_argument("--layers", type=int, default=2, help="also run a variant with only the first N blocks (0: skip)")
    e = sub.add_parser("e2e")
    e.add_argument("--size", type=int, default=1024)
    e.add_argument("--steps", type=int, default=10)
    e.add_argument("--seed", type=int, default=1550003098)
    e.add_argument("--prompt", default=FOX)
    e.add_argument("--cpu", action="store_true", help="CPU float32 instead of the server's MPS fp16 flags")
    e.add_argument("--cfg", type=float, default=1.0)
    e.add_argument("--negative", default="")
    e.add_argument("--extra-paths", help="extra_model_paths.yaml to load")
    a = p.parse_args()
    a.out = os.path.realpath(a.out)
    if getattr(a, "latent_from", None):
        a.latent_from = os.path.realpath(a.latent_from)
    for k in ("dit", "te", "vae"):
        if getattr(a, k):
            setattr(a, k, os.path.realpath(getattr(a, k)))
    os.makedirs(a.out, exist_ok=True)
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
