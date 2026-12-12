# Faster MOSS-Image quality mode (M2 Pro, 1024²)

Research note, 4 December 2026. Web research and arithmetic only. Nothing in this file was
run on the Mac or with real weights; every speedup here is a projection until the A/B in
§7 has run. Context: [MOSS.md](MOSS.md), [SPEEDUP_RESEARCH.md](SPEEDUP_RESEARCH.md) (Krea
and Anima, ideas already ruled out), [ANE_SPIKE.md](ANE_SPIKE.md) (ANE is a no-go),
[TODO.md](TODO.md).

**Decision summary.**
- The DiT already runs at ~90% of the measured f16 peak, so the gains have to come from
  fewer or cheaper evaluations.
- MOSS's sampling budget is lopsided. With shift 5, **17 of the 25 steps sit above
  σ = 0.7**, the composition phase, and all 25 pay for a second (uncond) forward. Only 4
  steps lie below σ = 0.5, where texture and detail form.
- The cheap wins all exploit this. Guide less often and reuse the guidance delta. Run the
  high-σ phase at 768². Use fewer, better-placed steps. Or use the one community LoRA
  distilled to 12 CFG-free steps against the full teacher.
- Two recipes should reach **≈140–150 s** at native 1024², a 3.6–3.8× speedup on 535 s and
  7× on the official 50-step setting. Run both in the same blind A/B (§8).

## 1. The cost model

| Quantity | Value | Source |
|---|---|---|
| One DiT evaluation, 1024² (4096 image + ~60 text tokens) | **≈10.5 s** (MOSS.md: 20.9 s per guided step) | measured |
| Fixed cost per image: TE load+encode 3.4 s, DiT load 4.2 s, prepare, VAE 1.9 s | **≈10 s** | measured |
| Quality mode (25 ER-SDE/simple steps, cfg 2.5, SLG block 22) | 50 evaluations → **535 s** | measured |
| Official recipe (50 Euler steps, cfg 3, SLG block 22) | 100 evaluations → **≈1,060–1,070 s** | projected |
| FLOPs per evaluation (42 blocks, width 3072, FFN 8192) | 48.4 TF at 1024², 18% of it attention | computed |

The cost of one evaluation at lower resolutions, from FLOPs (linear in tokens, plus N² for
attention), scaled to the measured 10.5 s:

| Resolution | Tokens | TF | Relative | ≈ s/eval |
|---|---:|---:|---:|---:|
| 1024² | 4156 | 48.4 | 1.00 | 10.5 |
| 896² | 3196 | 35.7 | 0.74 | 7.8 |
| **768²** | 2364 | 25.4 | **0.52** | **5.5** |
| 640² | 1660 | 17.2 | 0.36 | 3.8 |

**Budget for ≤150 s:** 140 s of DiT time, that is **13 full-resolution evaluations**, or
an equivalent mix of cheaper ones.

**Where the 25 steps go** (ComfyUI `simple`, shift 5, computed from the 1000-entry table):

```
σ: 1.000 .992 .983 .973 .963 .952 .941 .928 .914 .899 .882 .864 .844 | .822 .797 .769 .738 .702 | .660 .612 .556 | .488 .405 .303 .172 → 0
   └──────────── 13 steps σ ≥ 0.833 (template SLG window) ───────────┘ └── 5 steps to 0.70 ──┘                └─ 4 steps < 0.5 ─┘
Δσ per step: 0.008 … 0.022 at the top, 0.068 … 0.172 in the last four steps
```

Three consequences carry most of this note:
1. **Guidance and composition time dominate.** 34 of the 50 evaluations happen above
   σ = 0.7.
2. **Adjacent high-σ steps are nearly identical** (Δσ ≈ 0.01). Reuse and caching are much
   safer there than in Krea's 10-step schedule, where every step was large. The last 4–5
   steps are not.
3. **Our final step jumps from 0.172 to 0.** Krea's "skip the near-zero terminal step"
   trick (SPEEDUP_RESEARCH §1) does not apply to the ComfyUI `simple` grid. It does apply
   to the official grid, which ends at σ = 0.024 (§2).

## 2. The baselines: 25 ER-SDE steps vs the official 50 Euler steps

### What the official code does
Read from `OpenMOSS-Team/MOSS-Image-SFT/pipeline_moss_image.py`.
- Defaults: `num_inference_steps=50, guidance_scale=3.0, uncond_skip_layers=(22,),
  slg_start=0.0, slg_stop=1.0`.
- Skipping is active where `slg_start <= step_index / num_steps < slg_stop`. **With the
  defaults, block 22 is skipped in the negative branch at every step.** The interval is in
  step fractions, not σ.
- `MOSSImageScheduler`: `linspace(1, 5/1004, n)` is shifted by 5, snapped to the training
  grid, and then 0 is appended. The 50-step grid ends `… .193 .115 .024 → 0`. It has **34
  steps above σ 0.7 and only 8 below 0.5**.
- Plain Euler: `x += (σ_next − σ)·v` with CFG `uncond + g·(cond − uncond)` in fp32.

### What our quality mode does
It follows the ComfyUI template: 25 ER-SDE/simple steps at cfg 2.5, with
`SkipLayerGuidanceDiTSimple(22, 0, 0.5)`. ComfyUI's percents map to σ ≥ 0.8333, so block 22
is skipped in the first 13 of 25 steps. Our `uncond_skip` copies ComfyUI's semantics;
`end: 1.0` reproduces the official every-step behaviour.

### The skip-window trade-off
- Skipping a block in the uncond pass turns the negative prediction into a *weakened
  model*. The guidance term then contains an autoguidance/SLG-style "good model minus
  damaged model" component. That strengthens structure, anatomy and text coherence.
- At low σ the same term mostly acts on fine detail: it raises contrast and sharpens edges.
  The likely reason the template stops at σ 0.833 is to avoid an over-processed look late.
  This is not documented anywhere I found.
- **Speed is identical either way.** A skipped block saves 1/42 of an uncond forward,
  ≈0.25 s.
- So this is purely a look decision. Add an "official window" arm (`end: 1.0`, cfg 3) to
  the A/B. It costs nothing at runtime.

### Steps vs quality: what the evidence says

| Evidence | Finding |
|---|---|
| HaDeS MOSS Turbo card ([HF](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo)), MOSS **Base**, same seed, MAE at 512 px against Base at 25 steps | **Base at 50 steps: 10.5.** "Faithful" 8-step LoRA (cfg 2, 16 evaluations): 13.1. Turbo-class 4–8-step LoRAs: 37–40. 25 → 50 steps changes the image less than any distillation does; it is the same picture, refined. |
| FLUX.1-dev, Bottleneck Sampling Table 1 ([arXiv 2503.18940](https://arxiv.org/html/2503.18940v2)) | 50 → 25 steps: ImageReward 1.258 → 1.239 (−1.5%), GenEval 0.681 → 0.670. 50 → 17 steps: ImageReward 1.048 (−17%). **The knee is between ~15 and ~25 steps.** |
| FLUX.1-dev, RALU Table 1 ([arXiv 2507.08422](https://arxiv.org/html/2507.08422v2)) | 50 → 12 steps: FID 30.1 → 28.4, NIQE 6.75 → 7.49 (worse), CLIP-IQA 0.707 → 0.691. Distribution metrics barely move; per-image detail metrics degrade first. |
| Optimal Stepsize (OSS) ([arXiv 2503.21774](https://arxiv.org/abs/2503.21774)) | With a searched schedule, 10 FLUX steps keep 99.4% of the 100-step GenEval. Schedule placement matters as much as step count. |
| Community MOSS references | The Comfy-Org template, photoreal finetunes and the Fast-12 author's benchmark all use **25 er_sde, cfg 2.5** as the quality reference. note.com used 50 Euler, cfg 3 ([article](https://note.com/sepiablue/n/n72a1afe74f72?hl=en)). Nobody published a 25-vs-50 blind test for SFT. |

**Verdict: our 25-step ER-SDE baseline is sensible, not under-cooked.**
- ER-SDE is a multistep solver with x0 reuse, so per evaluation it integrates far more
  accurately than first-order Euler. 25 ER-SDE steps are roughly on par with 50 Euler
  steps in truncation error.
- Its stochastic term gives a slightly crisper, less "plastic" finish than the
  deterministic official run.
- The official 50 is a conservative default for a plain Euler solver, not evidence that 25
  is short.
- Unmeasured on our engine: whether 50-step Euler at cfg 3 with the full skip window *looks
  better* to the user. That is a look difference (cfg 3, full SLG window, ODE vs SDE) more
  than a step-count one. Add it as a reference arm on a subset (§7); it costs 1,070 s per
  image.

**Speedups are quoted against both baselines:** 535 s (25 ER-SDE) and 1,070 s (50 Euler).

## 3. Ideas, with numbers

"Evals" are full-resolution-equivalent DiT evaluations. Time = 10.5 s × evals + 10 s.
"Effort" is for our Rust/Metal engine.

### A. CFG cost (the uncond half of the work)

| # | Idea | Speedup (vs 535 s / 1,070 s) | Quality risk | Evidence | Effort |
|---|---|---|---|---|---|
| A1 | **Guidance-delta reuse ("C" steps).** On some steps, run cond only and reuse the last measured `Δ = cond − uncond` (x0 space). Patterns from [comfyui-moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel), measured *on MOSS, 25 er_sde, cfg 2.5*: `light` (warmup 32%, then `CF`) **42 evals → 451 s**; `balanced` (`CCF`) **39 → 420 s**; `fast` (36%, then `CSF`, S = linear extrapolation) **35 → 378 s** (1.4×). | Low–medium. RTX 5080, 14 cells: latent drift 0.135–0.16, **sharpness ratio 1.00** (EasyCache 0.954 by comparison). The author's caveat: the negative prompt is weaker late, so watch hands and fine defects. | Measured on MOSS, self-reported. I read the code: C returns `uncond := cond − Δ_stored`, the last step is always full, and nothing is reused across resolutions or requests. Same family as FasterCache's CFG-Cache ([ICLR 2025](https://arxiv.org/abs/2410.19355)). | **Low.** In `exec/ops/sample.rs`, keep `Δ` in denoised space after each full step and add a per-step action (F/C/N/S) to the sampling plan. ER-SDE stays unchanged because it only sees the guided x0. Δ includes the SLG effect, as in ComfyUI. |
| A2 | **Guidance truncation / interval (tcfg).** Guided only above a σ cutoff (≈0.70), cond-only below. At 25 steps that leaves 17 F + 8 N = **42 evals → 451 s** (`tcfg_20` analogue). Also drop guidance at σ = 1 ("zero-init" step): −1 eval. | Low–medium. Late CFG is largely redundant ([Adaptive Guidance](https://arxiv.org/abs/2312.12487): −25% NFE "without compromising quality"; [interval guidance](https://arxiv.org/abs/2404.07724) even improves FID). Flow-model studies agree that late removal is safe and early removal is not ([CFG-Zero*](https://arxiv.org/abs/2503.18886), [RAAG](https://arxiv.org/html/2508.03442v2)). [How Much To Guide](https://arxiv.org/html/2506.08351v1) warns that one fixed rule doesn't generalize: calibrate on MOSS. | Literature plus the MOSS Base `tcfg_*` presets (24/24 clean hands in the author's audit). | Low (same plan machinery as A1). **With shift 5, truncation alone saves little**, because 68% of the steps are above 0.7. It pays mainly combined with fewer steps (§3C). |
| A3 | **CFG-Zero\* zero-init.** Velocity 0 on the first step (σ 1 → 0.992), saving 2 evals; optionally the CFG-Zero\* projected scale `s*`, which is free. | Very low. The first Δσ is 0.008. The paper reports flow models gain from it (FLUX, SD3, Wan). | [arXiv 2503.18886](https://arxiv.org/abs/2503.18886) | Trivial. **−21 s** (4%), or −2 of 100 on the official grid. |
| A4 | **Batch cond and uncond** (B = 2) with one weight unpack and M = 8312 GEMMs. | None (exact up to reduction order). | Unpack is ≈25 ms per evaluation (MOSS.md); larger M can lift GEMM efficiency by a few %. TODO already lists it. | Medium. Activations double, ≈+0.5–1 GB at 1024². Gain **≈2–5% of guided steps: 10–25 s**. Low priority. |
| A5 | **Cheaper uncond: more blocks skipped.** E.g. blocks 20–25 instead of only 22. Each skipped block saves 0.25 s per uncond. | Medium. This changes what the guidance does (stronger SLG/autoguidance). It might suit MOSS, since its official recipe already guides against a damaged model. | Inference from the official SLG design; no MOSS measurement. | Trivial (an `uncond_skip` list). 6 blocks ≈ −1.5 s per guided step, **≈−37 s** at 25 guided steps. Taste-dependent; A/B arm only. |
| A6 | **Uncond at 768² during high σ** (guidance delta upsampled). | Medium–high. Downsampling a noisy latent changes its noise statistics (the σ label would be wrong), and Δ gains high frequencies late ([FasterCache](https://arxiv.org/html/2410.19355v2) frequency analysis). | None on MOSS. | Medium. It saves ≈5 s per guided step, but **multires (C2) captures most of the same gain more cleanly**. Not recommended. |
| A7 | **Distilled-guidance LoRA** (cfg 1 at quality step counts). | Depends on training. | The HaDeS "Turbo Faithful" (Base only, 8 steps, cfg 2, shift 9) reaches MAE 13.1 to Base-25 vs 10.5 for Base-50 ([card](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo)). There is no SFT equivalent; Fast-12 (B1) is the closest. | Training is out of scope for this engine (rented GPU). **Skip unless B1 fails.** |
| — | APG and other guidance reshapers | No evaluation saved by themselves. Useful only to make a *lower* cfg or truncated CFG look like cfg 2.5. | [APG](https://arxiv.org/abs/2410.02416) | Not a speedup. |

### B. Distilled LoRAs and hybrids

| # | Idea | Speedup | Quality risk | Evidence | Effort |
|---|---|---|---|---|---|
| B1 | **Fast-12 OPD LoRA** (Civitai [3063613](https://civitai.com/models/3063613), `moss_opd_fast12_v1`, rank 64 bf16, 310 MB). **SFT only**, 12 steps, cfg 1, euler/**normal**, shift 5. Trained by on-policy distillation *against the 50-step teacher trajectory*, so it is not a DMD turbo. **12 evals → ≈140 s** (3.8× / 7.6×). Fast-16 variant: 16 evals → ≈180 s. | Medium. The author reports (RTX 5080) tone shifts vs **25-step er_sde cfg 2.5 SFT** of +3.8% anime, −0.6% media and −7.2% hands, and occasionally doubled piano keys at 12 steps (fixed at 16). It targets exactly the "washed-out, flattened texture" complaint about DMD turbos. Self-reported only. It loses negative-prompt control (cfg 1). | Civitai card; same author as comfyui-moss-accel. | **Very low.** Our Merge (dithered Q8_0) and Side paths already load kohya MOSS LoRAs, and `normal` exists. Add a catalog mode. Check the key names (q/k/v vs fused) on the header first. |
| B2 | **Hybrid: guided SFT head + Fast-12 tail** (LoRA strength 0 → 1 by σ). The first 2–3 steps without the LoRA at cfg 2.5 fix composition and negative-prompt adherence; the LoRA finishes. +3 uncond evals → **≈175 s**. | Medium. A distilled LoRA entering mid-trajectory sees "teacher" marginals, which is roughly what OPD trains on. | Analogue: the widespread Wan 2.2 "3-KSampler" pattern, first steps with CFG and no Lightning LoRA ([lightx2v discussion](https://huggingface.co/lightx2v/Wan2.2-Lightning/discussions/20)). Anecdotal. | Low with the **Side** path: toggling `s` per step is free, at a +~4–8% side-path cost per LoRA step. Merge mode cannot toggle. Use it as a fix if B1 shows adherence loss. |
| B3 | **Reverse hybrid: turbo draft, then SFT refine** (two-pass). 4-step turbo (cfg 1) gives x̂0. Re-noise to σ ≈ 0.70 and run 6 SFT steps: F, C, then N×4. **≈4.3 + 7 evals → ≈125 s** (4.3×). | Medium. The composition is the turbo's. The note.com test found the DMD 8-step keeps the 50-step composition, but akhaliq's 4-step changes poses. The detail is SFT's own at 1024². A refine at σ 0.7 replaces most texture. | MOSS two-pass `refine` (N steps at denoise 0.35): sharpness 0.999 ([moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel)). Civitai two-pass workflows ([Kiko Jib Mix](https://civarchive.com/models/3059581?modelVersionId=3481587)). | Medium. Needs a LoRA toggle between passes (Side mode for the draft) and the existing img2img/denoise path with fresh noise. The HaDeS SFT 8-step v0.7 (rank 2, ≈free side path, 14:4 blind win vs akhaliq) is a better draft model if 8 draft steps fit. |
| B4 | **HaDeS 8-step SFT v0.7 / lodestones 8-step DMD as "fast-lite"**. 8 evals → **≈95 s**. | Medium–high. Still DMD-style smoothing (Lab chroma 1.01 vs SFT-25, good). Same class as the current turbo. | [HaDeS card](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo), note.com | Very low. Belongs to turbo, not "quality". |

### C. Fewer or cheaper evaluations without LoRAs

| # | Idea | Speedup | Quality risk | Evidence | Effort |
|---|---|---|---|---|---|
| C1 | **Fewer ER-SDE steps** (25 → 14–15, simple, shift 5) plus A1/A2. Example: `tcfg_15` (9 guided to σ 0.70, then 6 N) **24 evals → 262 s**; `tcfg_15_reuse20` **20 → 220 s** (2.4× / 4.8×). | Medium. FLUX loses ~1.5% ImageReward at 50% of the steps and ~17% at 33% (§2). The detail tail gets 4–5 steps instead of 8. | MOSS **Base**: `tcfg_15_reuse20`, 20 NFE, "4.7×" vs the 100-NFE gold, `r` 0.83 (metric undefined), 24/24 clean hands. The author's restarted AB2 sampler is a 2nd-order variable-step Adams–Bashforth that restarts at the CFG cutoff; ER-SDE already covers this. | Low (schedule plus A1). An OSS/AYS-style searched grid for MOSS is medium effort (it needs teacher trajectories on the Mac). |
| C2 | **Bottleneck multires: high-σ phase at 768², detail phase at 1024².** The switch uses our `MultiResMode::Renoise` at σ ≈ 0.74–0.80. On the 25-step grid: 17 steps at 768 (17 × 2 × 5.5 s) + 8 at 1024 → **≈365 s** (1.5×). Combined with C1 and A1, see recipe A. | Medium. The final image is **native 1024² denoising from σ ≈ 0.75**, where the latent is mostly noise, so all texture is synthesized at full resolution. This is *not* 512² + upscale, which the user rejected. Risks: composition and framing differences (rope positions are absolute, so 768² is a smaller canvas), and edge aliasing (RALU's finding). | FLUX: [Bottleneck Sampling](https://arxiv.org/html/2503.18940v2) (1024 → 512 → 1024) beats equal-compute fewer-step baselines (ImageReward 1.254 vs 1.048 at 3× FLOPs). [RALU](https://arxiv.org/html/2507.08422v2) (half-res start, edge-region-first upsampling, noise rescheduling): 4× with FID 28.3, NIQE 6.54, better than 50-step. MOSS trains ≤1 MP multi-aspect over 3 resolution stages (tech report), so 768² is in distribution. | **Low**. Multires and Renoise exist (Krea's fast preset). Check that guidance and uncond-skip work per stage. RALU's edge-first partial upsampling and its NT-DM noise rescheduling are medium-effort upgrades if Renoise shows edge artifacts. |
| C3 | **Step caching** (FBCache/TeaCache/MagCache/EasyCache/LazyCache/Spectrum) on full 25-step CFG runs. | Medium–high, and the failure mode is **softening**, the same complaint as turbo. MOSS measurements: EasyCache 0.2 at 25 steps gave 1.30× at sharpness 0.954; Spectrum M1 0.952. | MOSS at 50 steps, cfg 3 (RTX 3060, 2 scenes): LazyCache 1.6–1.8×, Spectrum 1.9–2.1×, "about the same" ([note.com](https://note.com/sepiablue/n/n72a1afe74f72?hl=en)). Spectrum = [arXiv 2603.01623](https://arxiv.org/abs/2603.01623). | Medium. **Does 25 steps change the Krea verdict? Partly.** Above σ 0.83, Δσ is 0.008–0.022 per step (Krea's 10-step steps were 0.05–0.28), so first-block residual changes will be small and skips are plausible there. The last 5 steps (Δσ 0.07–0.17) must not be cached. But A1, C1 and C2 harvest the same high-σ redundancy more cheaply and predictably, so caching is redundant once they are in. Use it only as an add-on to the plain 25-step mode. |
| C4 | **Token merging, region-adaptive sampling, sparse/windowed attention** | Medium–high | Attention is **18%** of FLOPs at 1024², so even 2× faster attention saves ≤9%. ToCa-style token caching produced artifacts on FLUX (RALU Table 1: FID 51.8 at 4×). RAS ([arXiv 2502.10389](https://arxiv.org/abs/2502.10389)) updates only focus regions per step; it is unproven on single-stream joint attention. | High (gather/scatter around dense GEMMs, stale K/V). Not worth it at 1024². |
| C5 | **Terminal step** (official grid only: σ 0.024 → 0) | Very low | SPEEDUP_RESEARCH §1 | Trivial. −2 evals (−21 s) on an official-schedule mode. Not applicable to `simple` (last σ 0.172). |

### D. Text side and fixed cost
- **TE/context cache across requests:** same prompt, different seed.
  - It skips TE load and encode (3.4 s) and the DiT reload (4.2 s) if the DiT stays
    resident: **≤7.6 s per repeat**, ≈1.4%.
  - Already planned (`EncodeText::cache_key` in TODO). Worth doing for "seed gacha".
- **The text refiner** runs once per prompt, so it costs nothing per step.
- **Prompt length.** MOSS is single-stream, so text tokens ride along in every block.
  - At ~60 tokens that is 1.4% of the tokens. A 600-token layout prompt adds ≈13% per
    evaluation.
  - p1atdev's KV-Cache LoRA helps only with very long prompts (2,941 tokens: 8.0 → 5.3 s)
    and was slower at 53 tokens.
  - Not a lever for normal prompts.
- **Ruled out earlier, no new arguments found:** ANE offload (ANE_SPIKE), GEMM and unpack
  kernel tuning (≤8% ceiling), Q4 vs Q8 (same speed).

## 4. Interactions
- **A1 and A2 combine with everything.** In a multires run, Δ must be reset at the
  resolution switch: the first full-resolution step is always F.
- **C2 and C1 stack:** fewer steps, with most of the remaining guided steps at 768².
- **C3 overlaps A1, C1 and C2.** Don't stack it on the recipes before measuring.
- **B1 excludes A1 and A2** (cfg 1). B2 re-adds a few guided steps.
- **SLG window:** reused Δ inherits whichever window the F steps used.

## 5. Ranked shortlist

| Rank | Change | Alone vs 535 s | Effort | Why this rank |
|---:|---|---|---|---|
| 1 | **Guidance budget: delta reuse plus truncation** (A1 + A2 + A3) | 1.3–1.4× (≈380–420 s) | Low | Measured on MOSS at exactly our 25 er_sde / cfg 2.5 settings with no sharpness loss. A building block for every guided recipe. |
| 2 | **768² bottleneck for the high-σ phase** (C2) | ≈1.5× | Low (multires exists) | Shift 5 spends 17/25 steps on composition, and 768² halves their cost. The final detail stays native 1024². |
| 3 | **Fast-12 OPD LoRA** (B1) | **3.8×, ≈140 s on its own** | Very low | The only distillation aimed at the 25-step quality look (trained on teacher trajectories, 12 steps). Self-reported quality, so it must pass the blind A/B. |
| 4 | **Fewer ER-SDE steps, 14–15** (C1) | 1.8× with the same guidance; 2.4× with rank 1 | Low | The literature knee is 15–25 steps; MOSS Base tcfg_15 data. |
| 5 | **Turbo draft + SFT refine** (B3) | ≈4.3× (≈125 s) | Medium | Fastest "quality-ish" path with SFT's own 1024² detail. The composition comes from the turbo. |

Secondary: TE cache for repeats, batched CFG, wider uncond skip as a look option, step
caching only for the plain 25-step mode.

## 6. Recipe: "fast quality" ≤150 s at native 1024²

### Recipe A (zero-training, primary): 14-step ER-SDE, 768² composition, guidance budget

The grid is ComfyUI `simple`, shift 5, 14 steps:
`1.000 .985 .968 .948 .926 .900 .870 .833 | .790 .736 .667 .578 .455 .280 → 0`.

| Step | σ | Resolution | Action | Evals (1024²-equiv.) |
|---:|---|---|---|---:|
| 0 | 1.000 | 768² | N (cond only; CFG-Zero\* style, Δσ tiny) | 0.52 |
| 1, 2 | .985, .968 | 768² | F, F (cfg 2.5, block 22 skipped in uncond) | 2.10 |
| 3 | .948 | 768² | C (reuse Δ) | 0.52 |
| 4 | .926 | 768² | F | 1.05 |
| 5 | .900 | 768² | C | 0.52 |
| 6 | .870 | 768² | F | 1.05 |
| 7 | .833 | 768² | C | 0.52 |
| *switch* | | | Renoise: up(x̂0 at .833) → `x = (1−.790)·up + .790·ε`; reset Δ and the ER-SDE history | 0 |
| 8 | .790 | 1024² | F (re-measure guidance at full resolution) | 2 |
| 9 | .736 | 1024² | C | 1 |
| 10–13 | .667 … .280 | 1024² | N (guidance off below σ ≈ 0.7) | 4 |
| **Total** | | | **12 low + 7 high evaluations** | **≈13.3** |

**Time:** 66 s (low) + 74 s (high) + 10 s fixed ≈ **150 s** (3.6× vs 535 s, 7.1× vs
1,070 s). Peak memory is unchanged: the same weights, and smaller activations in stage 1.

**Knobs if quality falls short, in order:**
1. Make step 9 an F (+10 s).
2. Move the switch to σ 0.87, spending 1 more step at 1024².
3. Use 15 steps.

**Knobs if it is too slow:** zero-init step 0 (−6 s), then turn step 2 into a C (−3 s).

**Engine work:**
- An F/C/N action per step in the sampling plan, and Δ storage in `exec/ops/sample.rs`.
- Multires with guidance and SLG per stage.
- A catalog mode `moss-fast-quality`.

All of it builds on the existing `SamplingPlan` and `MultiResMode::Renoise`.

### Recipe B (distilled, run in parallel): Fast-12 OPD
- SFT + `moss_opd_fast12_v1` at strength 1.0 (Merge on Q8_0), 12 Euler/**normal** steps,
  cfg 1, shift 5: ≈ **140 s**.
- If prompt or negative adherence is weak: B2, 2 guided no-LoRA steps first (Side mode),
  ≈160 s.
- If hands or instruments double: 16 steps (≈180 s).

### Recipe C (fallback if both soften detail): turbo draft + SFT refine (B3), ≈125–135 s.

## 7. Validation on the Mac (later, only with the user's permission, under the GPU lock, otherwise idle)

1. **Numerical screening** (cheap, no human).
   - Log the baseline's per-step x0 and Δ = cond − uncond on 8 prompts × 1 seed.
   - Offline, measure: rel-L2 of Δ between adjacent steps (does C hold?), rel-L2 of the
     final latent, and the RGB Laplacian sharpness ratio (catches softening). Add Lab
     chroma, and LPIPS/DreamSim vs the 25-step image.
   - Gate: median sharpness ≥ 0.97, no step with Δ change > 0.3 inside a C window, no
     NaNs.
2. **Ablation ladder**, so each approximation is judged alone before stacking. All arms
   at 1024², same seeds:
   1. Baseline 25 (template)
   2. Official 50 Euler, cfg 3, full skip window (reference; subset only, 1,070 s each)
   3. 25 with the official window (`end 1.0`)
   4. 25 + rank-1 guidance budget
   5. 14 steps, full CFG
   6. 14 steps + 768² switch
   7. Recipe A
   8. Recipe B
   9. Recipe C (optional)
3. **Blind A/B.**
   - Prompt set: 16 prompts × 2 seeds, split into an 8-prompt calibration set (allowed for
     tuning) and an 8-prompt holdout (final verdict).
   - Categories: skin/pores, hands, small and large text including CJK, a layout-JSON
     prompt, patterned fabric, low-light gradients, crowded multi-subject scenes, and
     anime/illustration.
   - A script renders pairs (baseline vs candidate) with random left/right and hashed
     filenames into a local HTML sheet: full frame plus 1:1 crops of face, hands and text.
   - The user rates each pair "left / right / tie" and ticks defect flags (anatomy, text,
     softness, colour).
   - **Accept** a candidate if, on the holdout:
     - the baseline wins ≤ 60% of the non-tie votes;
     - no category has a systematic defect;
     - median sharpness ratio ≥ 0.97.
4. **Timing.**
   - Record cold and warm to PNG, per-stage GPU-completed time, and peak footprint.
   - Alternate candidate and baseline runs.
   - Log the actual action string (`N F F C …`) and σ of every evaluation.
5. **Mac time budget.**
   - Baselines: 32 × 535 s ≈ 4.8 h, best overnight. Official-50 on 8 images ≈ 2.4 h.
   - Each ≈150 s candidate: 32 × 150 s ≈ 80 min.

## 8. What to do first
1. Implement the per-step **F/C/N plan** with Δ reuse (A1–A3). It is cheap, measured on
   MOSS, and needed for Recipe A.
2. Add the **Fast-12 catalog mode** (B1). It is nearly free to wire up.
3. Make multires guidance-aware and add **Recipe A**.
4. Run §7's screening, then the blind A/B of A vs B vs baseline. Promote the winner as
   `fast-quality` and keep `quality` (25 steps) as the reproducible reference.

## Sources
- Official pipeline and scheduler: `huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/pipeline_moss_image.py`; [MOSS-Image repo](https://github.com/OpenMOSS/MOSS-Image); [tech report](https://arxiv.org/abs/2610.23374)
- [comfyui-moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel) and [HF mirror](https://huggingface.co/kefallrain/comfyui-moss-accel) (code read: `runtime.py`, `plan.py`, `ab2.py`)
- [Fast-12 OPD LoRA](https://civitai.com/models/3063613); [HaDeS MOSS Turbo](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo); [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite); [M1 Max timings with the suite](https://lilting.ch/en/articles/hades-moss-suite-comfyui-m1-max) (574.65 s for SFT at 25 steps, cfg 2.5 on M1 Max: consistent with our 535 s)
- [note.com caching and distillation comparison on MOSS](https://note.com/sepiablue/n/n72a1afe74f72?hl=en); [MOSS derivatives overview](https://lilting.ch/en/articles/moss-image-derivatives-workflows-2026-11)
- Guidance: [Interval guidance](https://arxiv.org/abs/2404.07724), [Adaptive Guidance](https://arxiv.org/abs/2312.12487), [How Much To Guide](https://arxiv.org/html/2506.08351v1), [CFG-Zero*](https://arxiv.org/abs/2503.18886), [RAAG](https://arxiv.org/html/2508.03442v2), [APG](https://arxiv.org/abs/2410.02416), [FasterCache](https://arxiv.org/abs/2410.19355)
- Resolution: [Bottleneck Sampling](https://arxiv.org/html/2503.18940v2), [RALU](https://arxiv.org/html/2507.08422v2) ([code](https://github.com/ignoww/ralu))
- Schedules and solvers: [OSS](https://arxiv.org/abs/2503.21774), [ER-SDE](https://arxiv.org/abs/2309.06169)
- Caching: [Spectrum](https://arxiv.org/abs/2603.01623), [few-step cache target selection](https://arxiv.org/abs/2610.03577), [Cache-DiT/DBCache](https://huggingface.co/docs/diffusers/main/optimization/cache_dit)
- Hybrid analogue: [Wan 2.2 Lightning 3-sampler discussion](https://huggingface.co/lightx2v/Wan2.2-Lightning/discussions/20)
