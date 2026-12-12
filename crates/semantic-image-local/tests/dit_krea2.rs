//! Krea 2 DiT on a tiny random configuration: shapes, prepare vs direct, a naive reference
//! written straight from `comfy/ldm/krea2/model.py`, quantized weights, and detection.

use candle_core::quantized::GgmlDType;
use candle_core::{D, DType, Device, Tensor};
use semantic_image_core::config::krea2::Krea2DitConfig;
use semantic_image_local::dit::{Krea2Dit, Krea2Options, Krea2RefKv, detect};
use semantic_image_local::test_util::{GgufWriter, randn, rel_l2, tempdir};
use semantic_image_local::weights::{WeightSource, open};
use semantic_image_local::{Cond, Denoiser};

const F: usize = 256;
const HEADS: usize = 2;
const KV: usize = 1;
const HD: usize = 128;
const LAYERS: usize = 2;
const MLP: usize = 768;
const TDIM: usize = 256;
const TXT: usize = 128;
const TXT_MLP: usize = 384;
const TAPS: usize = 3;
const C: usize = 16;

type Add<'a> = dyn FnMut(&str, &[usize], f64, GgmlDType) + 'a;

/// Writes a tiny Krea 2 GGUF; big matrices in `qdtype`, the rest F32.
fn write_model(path: &std::path::Path, qdtype: GgmlDType, prefix: &str) {
    let mut seed = 100;
    let mut w = GgufWriter::new();
    let mut add = |name: &str, shape: &[usize], scale: f64, dtype: GgmlDType| {
        seed += 1;
        let t = (randn(shape, seed) * scale).unwrap();
        w.tensor(&format!("{prefix}{name}"), &t, dtype).unwrap();
    };
    let lin = |i: usize| 1.0 / (i as f64).sqrt();
    let attn = |add: &mut Add, p: &str, dim: usize, heads: usize, kv: usize| {
        add(
            &format!("{p}.wq.weight"),
            &[heads * HD, dim],
            lin(dim),
            qdtype,
        );
        add(&format!("{p}.wk.weight"), &[kv * HD, dim], lin(dim), qdtype);
        add(&format!("{p}.wv.weight"), &[kv * HD, dim], lin(dim), qdtype);
        add(&format!("{p}.gate.weight"), &[dim, dim], lin(dim), qdtype);
        add(&format!("{p}.wo.weight"), &[dim, dim], lin(dim), qdtype);
        add(
            &format!("{p}.qknorm.qnorm.scale"),
            &[HD],
            0.2,
            GgmlDType::F32,
        );
        add(
            &format!("{p}.qknorm.knorm.scale"),
            &[HD],
            0.2,
            GgmlDType::F32,
        );
    };
    let mlp = |add: &mut Add, p: &str, dim: usize, hid: usize| {
        add(&format!("{p}.gate.weight"), &[hid, dim], lin(dim), qdtype);
        add(&format!("{p}.up.weight"), &[hid, dim], lin(dim), qdtype);
        add(&format!("{p}.down.weight"), &[dim, hid], lin(hid), qdtype);
    };
    for i in 0..LAYERS {
        let p = format!("blocks.{i}");
        attn(&mut add, &format!("{p}.attn"), F, HEADS, KV);
        mlp(&mut add, &format!("{p}.mlp"), F, MLP);
        add(&format!("{p}.mod.lin"), &[6 * F], 0.2, GgmlDType::F32);
        add(&format!("{p}.prenorm.scale"), &[F], 0.2, GgmlDType::F32);
        add(&format!("{p}.postnorm.scale"), &[F], 0.2, GgmlDType::F32);
    }
    for kind in ["layerwise_blocks", "refiner_blocks"] {
        for i in 0..2 {
            let p = format!("txtfusion.{kind}.{i}");
            attn(&mut add, &format!("{p}.attn"), TXT, TXT / HD, TXT / HD);
            mlp(&mut add, &format!("{p}.mlp"), TXT, TXT_MLP);
            add(&format!("{p}.prenorm.scale"), &[TXT], 0.2, GgmlDType::F32);
            add(&format!("{p}.postnorm.scale"), &[TXT], 0.2, GgmlDType::F32);
        }
    }
    add(
        "txtfusion.projector.weight",
        &[1, TAPS],
        0.5,
        GgmlDType::F32,
    );
    add("txtmlp.0.scale", &[TXT], 0.2, GgmlDType::F32);
    add("txtmlp.1.weight", &[F, TXT], lin(TXT), GgmlDType::F32);
    add("txtmlp.1.bias", &[F], 0.1, GgmlDType::F32);
    add("txtmlp.3.weight", &[F, F], lin(F), GgmlDType::F32);
    add("txtmlp.3.bias", &[F], 0.1, GgmlDType::F32);
    add("first.weight", &[F, C * 4], lin(C * 4), GgmlDType::F32);
    add("first.bias", &[F], 0.1, GgmlDType::F32);
    add("tmlp.0.weight", &[F, TDIM], lin(TDIM), GgmlDType::F32);
    add("tmlp.0.bias", &[F], 0.1, GgmlDType::F32);
    add("tmlp.2.weight", &[F, F], lin(F), GgmlDType::F32);
    add("tmlp.2.bias", &[F], 0.1, GgmlDType::F32);
    add("tproj.1.weight", &[6 * F, F], 0.3 * lin(F), GgmlDType::F32);
    add("tproj.1.bias", &[6 * F], 0.1, GgmlDType::F32);
    add("last.norm.scale", &[F], 0.2, GgmlDType::F32);
    add("last.modulation.lin", &[2, F], 0.2, GgmlDType::F32);
    add("last.linear.weight", &[C * 4, F], lin(F), GgmlDType::F32);
    add("last.linear.bias", &[C * 4], 0.1, GgmlDType::F32);
    w.write(path).unwrap();
}

// ---------------------------------------------------------------------------------------------
// Naive reference, f32 on the CPU, from dequantized weights.

struct Ref {
    src: Box<dyn WeightSource>,
    prefix: String,
}

impl Ref {
    fn w(&self, name: &str) -> Tensor {
        self.src
            .tensor(&format!("{}{name}", self.prefix), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
    }

    fn linear(&self, p: &str, x: &Tensor) -> Tensor {
        let y = x
            .broadcast_matmul(&self.w(&format!("{p}.weight")).t().unwrap())
            .unwrap();
        if self.src.contains(&format!("{}{p}.bias", self.prefix)) {
            y.broadcast_add(&self.w(&format!("{p}.bias"))).unwrap()
        } else {
            y
        }
    }

    fn rms(&self, scale: &str, x: &Tensor) -> Tensor {
        let ms = x.sqr().unwrap().mean_keepdim(D::Minus1).unwrap();
        let y = x
            .broadcast_div(&(ms + 1e-5).unwrap().sqrt().unwrap())
            .unwrap();
        y.broadcast_mul(&(self.w(scale) + 1.0).unwrap()).unwrap()
    }

    /// Interleaved Flux rope on `[B, H, L, D]` with angles `[L, D/2]`.
    fn rope(x: &Tensor, ang: &Tensor) -> Tensor {
        let (b, h, l, d) = x.dims4().unwrap();
        let x = x.reshape((b, h, l, d / 2, 2)).unwrap();
        let x0 = x.narrow(4, 0, 1).unwrap().squeeze(4).unwrap();
        let x1 = x.narrow(4, 1, 1).unwrap().squeeze(4).unwrap();
        let (c, s) = (ang.cos().unwrap(), ang.sin().unwrap());
        let o0 = (x0.broadcast_mul(&c).unwrap() - x1.broadcast_mul(&s).unwrap()).unwrap();
        let o1 = (x0.broadcast_mul(&s).unwrap() + x1.broadcast_mul(&c).unwrap()).unwrap();
        Tensor::stack(&[o0, o1], 4)
            .unwrap()
            .reshape((b, h, l, d))
            .unwrap()
    }

    fn attn(&self, p: &str, x: &Tensor, heads: usize, kv: usize, ang: Option<&Tensor>) -> Tensor {
        self.attn_masked(p, x, heads, kv, ang, None)
    }

    /// With `iso = Some(split)`, queries from `split` on see only keys from `split` on (the
    /// isolated references); the others see everything.
    fn attn_masked(
        &self,
        p: &str,
        x: &Tensor,
        heads: usize,
        kv: usize,
        ang: Option<&Tensor>,
        iso: Option<usize>,
    ) -> Tensor {
        let (b, l, dim) = x.dims3().unwrap();
        let split = |t: Tensor, n: usize| {
            t.reshape((b, l, n, HD))
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
        };
        let q = split(self.linear(&format!("{p}.wq"), x), heads);
        let k = split(self.linear(&format!("{p}.wk"), x), kv);
        let v = split(self.linear(&format!("{p}.wv"), x), kv);
        let g = self.linear(&format!("{p}.gate"), x);
        let q = self.rms(&format!("{p}.qknorm.qnorm.scale"), &q);
        let k = self.rms(&format!("{p}.qknorm.knorm.scale"), &k);
        let (q, k) = match ang {
            Some(a) => (Self::rope(&q, a), Self::rope(&k, a)),
            None => (q, k),
        };
        // repeat_interleave over heads
        let idx: Vec<u32> = (0..heads).map(|h| (h / (heads / kv)) as u32).collect();
        let idx = Tensor::new(idx, &Device::Cpu).unwrap();
        let k = k.index_select(&idx, 1).unwrap();
        let v = v.index_select(&idx, 1).unwrap();
        let s = (q.matmul(&k.t().unwrap().contiguous().unwrap()).unwrap() / (HD as f64).sqrt())
            .unwrap();
        let s = match iso {
            Some(split) => {
                let mask: Vec<f32> = (0..l)
                    .flat_map(|r| {
                        (0..l).map(move |c| {
                            if r >= split && c < split {
                                f32::NEG_INFINITY
                            } else {
                                0.0
                            }
                        })
                    })
                    .collect();
                let mask = Tensor::from_vec(mask, (l, l), &Device::Cpu).unwrap();
                s.broadcast_add(&mask).unwrap()
            }
            None => s,
        };
        let pr = candle_nn::ops::softmax(&s, D::Minus1).unwrap();
        let o = pr
            .matmul(&v)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .reshape((b, l, dim))
            .unwrap();
        let o = (o * candle_nn::ops::sigmoid(&g).unwrap()).unwrap();
        self.linear(&format!("{p}.wo"), &o)
    }

    fn mlp(&self, p: &str, x: &Tensor) -> Tensor {
        let g = self.linear(&format!("{p}.gate"), x).silu().unwrap();
        let u = self.linear(&format!("{p}.up"), x);
        self.linear(&format!("{p}.down"), &(g * u).unwrap())
    }

    fn txt_block(&self, p: &str, x: &Tensor) -> Tensor {
        let h = TXT / HD;
        let x = (x + self.attn(
            &format!("{p}.attn"),
            &self.rms(&format!("{p}.prenorm.scale"), x),
            h,
            h,
            None,
        ))
        .unwrap();
        (&x + self.mlp(
            &format!("{p}.mlp"),
            &self.rms(&format!("{p}.postnorm.scale"), &x),
        ))
        .unwrap()
    }

    fn forward(&self, x: &Tensor, sigma: f64, cond: &Tensor) -> Tensor {
        self.forward_refs(x, sigma, cond, &[], false)
    }

    /// `process_img`: circular pad, patchify, `first`.
    fn patchify(&self, x: &Tensor) -> (Tensor, usize, usize) {
        let (b, c, _, _) = x.dims4().unwrap();
        let mut xp = x.clone();
        for dim in [2, 3] {
            let n = xp.dim(dim).unwrap();
            if n % 2 == 1 {
                xp = Tensor::cat(&[&xp, &xp.narrow(dim, 0, 1).unwrap()], dim).unwrap();
            }
        }
        let (hp, wp) = (xp.dim(2).unwrap() / 2, xp.dim(3).unwrap() / 2);
        let img = xp
            .reshape((b, c, hp, 2, wp, 2))
            .unwrap()
            .permute((0, 2, 4, 1, 3, 5))
            .unwrap()
            .reshape((b, hp * wp, c * 4))
            .unwrap();
        (self.linear("first", &img), hp, wp)
    }

    fn temb(&self, sigma: f64) -> (Tensor, Tensor) {
        let half = TDIM / 2;
        let mut emb = vec![0f32; TDIM];
        for k in 0..half {
            let a = 1000.0 * sigma * (-(10000f64.ln()) * k as f64 / half as f64).exp();
            emb[k] = a.cos() as f32;
            emb[half + k] = a.sin() as f32;
        }
        let emb = Tensor::from_vec(emb, (1, 1, TDIM), &Device::Cpu).unwrap();
        let t = self.linear("tmlp.2", &self.linear("tmlp.0", &emb).gelu().unwrap());
        let tvec = self.linear("tproj.1", &t.gelu().unwrap());
        (t, tvec)
    }

    /// With reference latents (index `1..`); `zero`: `index_timestep_zero`.
    fn forward_refs(
        &self,
        x: &Tensor,
        sigma: f64,
        cond: &Tensor,
        refs: &[Tensor],
        zero: bool,
    ) -> Tensor {
        self.forward_refs_iso(x, sigma, cond, refs, zero, false)
    }

    /// With `isolated`, the reference tokens attend only to each other (ReID).
    fn forward_refs_iso(
        &self,
        x: &Tensor,
        sigma: f64,
        cond: &Tensor,
        refs: &[Tensor],
        zero: bool,
        isolated: bool,
    ) -> Tensor {
        let (b, c, h, w) = x.dims4().unwrap();
        // pad circular
        let mut xp = x.clone();
        for dim in [2, 3] {
            let n = xp.dim(dim).unwrap();
            if n % 2 == 1 {
                xp = Tensor::cat(&[&xp, &xp.narrow(dim, 0, 1).unwrap()], dim).unwrap();
            }
        }
        let (hp, wp) = (xp.dim(2).unwrap() / 2, xp.dim(3).unwrap() / 2);
        let img = xp
            .reshape((b, c, hp, 2, wp, 2))
            .unwrap()
            .permute((0, 2, 4, 1, 3, 5))
            .unwrap()
            .reshape((b, hp * wp, c * 4))
            .unwrap();
        let img = self.linear("first", &img);

        let (t, tvec) = self.temb(sigma);
        let tvec0 = zero.then(|| self.temb(0.0).1);
        let mut ref_tokens = Vec::new();
        let mut ref_ids = Vec::new();
        for (i, r) in refs.iter().enumerate() {
            let (tok, rh, rw) = self.patchify(&r.repeat((b, 1, 1, 1)).unwrap());
            ref_tokens.push(tok);
            for y in 0..rh {
                for x in 0..rw {
                    ref_ids.push([(i + 1) as f64, y as f64, x as f64]);
                }
            }
        }

        // text
        let (cb, l, n, td) = cond.dims4().unwrap();
        let mut ctx = cond.reshape((cb * l, n, td)).unwrap();
        for i in 0..2 {
            ctx = self.txt_block(&format!("txtfusion.layerwise_blocks.{i}"), &ctx);
        }
        let ctx = ctx
            .reshape((cb, l, n, td))
            .unwrap()
            .transpose(2, 3)
            .unwrap()
            .contiguous()
            .unwrap();
        let mut ctx = self.linear("txtfusion.projector", &ctx).squeeze(3).unwrap();
        for i in 0..2 {
            ctx = self.txt_block(&format!("txtfusion.refiner_blocks.{i}"), &ctx);
        }
        let ctx = self.rms("txtmlp.0.scale", &ctx);
        let ctx = self.linear("txtmlp.3", &self.linear("txtmlp.1", &ctx).gelu().unwrap());
        let ctx = ctx.repeat((b / cb, 1, 1)).unwrap();

        // rope angles, ids (0,0,0) for text and (0,r,c) for image, axes [32,48,48]
        let axes = [32usize, 48, 48];
        let mut ang = Vec::new();
        let ids: Vec<[f64; 3]> = (0..l)
            .map(|_| [0.0; 3])
            .chain((0..hp).flat_map(|r| (0..wp).map(move |c| [0.0, r as f64, c as f64])))
            .chain(ref_ids)
            .collect();
        for id in &ids {
            for (a, &d) in axes.iter().enumerate() {
                for j in 0..d / 2 {
                    ang.push((id[a] / 1000f64.powf(2.0 * j as f64 / d as f64)) as f32);
                }
            }
        }
        let ang = Tensor::from_vec(ang, (ids.len(), HD / 2), &Device::Cpu).unwrap();

        let mut parts = vec![ctx, img];
        parts.extend(ref_tokens);
        let mut xs = Tensor::cat(&parts, 1).unwrap();
        let split = l + hp * wp;
        let total = xs.dim(1).unwrap();
        for i in 0..LAYERS {
            let p = format!("blocks.{i}");
            let lin = self.w(&format!("{p}.mod.lin"));
            let ch: Vec<Tensor> = tvec
                .broadcast_add(&lin)
                .unwrap()
                .chunk(6, D::Minus1)
                .unwrap();
            let ch0: Option<Vec<Tensor>> = tvec0
                .as_ref()
                .map(|t0| t0.broadcast_add(&lin).unwrap().chunk(6, D::Minus1).unwrap());
            // Like Comfy's timestep_zero_index branch: tokens from `split` on use t = 0.
            let apply = |x: &Tensor, f: &dyn Fn(&Tensor, &[Tensor]) -> Tensor| -> Tensor {
                match &ch0 {
                    None => f(x, &ch),
                    Some(c0) => Tensor::cat(
                        &[
                            f(&x.narrow(1, 0, split).unwrap(), &ch),
                            f(&x.narrow(1, split, total - split).unwrap(), c0),
                        ],
                        1,
                    )
                    .unwrap(),
                }
            };
            let modl = |k: usize| {
                move |x: &Tensor, c: &[Tensor]| {
                    x.broadcast_mul(&(&c[k] + 1.0).unwrap())
                        .unwrap()
                        .broadcast_add(&c[k + 1])
                        .unwrap()
                }
            };
            let gate = |k: usize| move |x: &Tensor, c: &[Tensor]| x.broadcast_mul(&c[k]).unwrap();
            let pre = apply(&self.rms(&format!("{p}.prenorm.scale"), &xs), &modl(0));
            let a = self.attn_masked(
                &format!("{p}.attn"),
                &pre,
                HEADS,
                KV,
                Some(&ang),
                isolated.then_some(split),
            );
            xs = (&xs + apply(&a, &gate(2))).unwrap();
            let post = apply(&self.rms(&format!("{p}.postnorm.scale"), &xs), &modl(3));
            let y = self.mlp(&format!("{p}.mlp"), &post);
            xs = (&xs + apply(&y, &gate(5))).unwrap();
        }
        let m = t
            .broadcast_add(&self.w("last.modulation.lin").unsqueeze(0).unwrap())
            .unwrap();
        let (scale, shift) = (m.narrow(1, 0, 1).unwrap(), m.narrow(1, 1, 1).unwrap());
        let y = self
            .rms("last.norm.scale", &xs)
            .broadcast_mul(&(scale + 1.0).unwrap())
            .unwrap()
            .broadcast_add(&shift)
            .unwrap();
        let y = self.linear("last.linear", &y);
        let y = y.narrow(1, l, hp * wp).unwrap();
        y.reshape((b, hp, wp, c, 2, 2))
            .unwrap()
            .permute((0, 3, 1, 4, 2, 5))
            .unwrap()
            .reshape((b, c, hp * 2, wp * 2))
            .unwrap()
            .narrow(2, 0, h)
            .unwrap()
            .narrow(3, 0, w)
            .unwrap()
    }
}

fn reference(path: &std::path::Path) -> Ref {
    let src = open(path).unwrap();
    let prefix = detect(src.as_ref()).unwrap().prefix;
    Ref { src, prefix }
}

fn cond(seed: u64) -> Cond {
    Cond {
        context: randn(&[1, 5, TAPS, TXT], seed),
    }
}

// ---------------------------------------------------------------------------------------------

#[test]
fn config_and_prefix_detection() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "model.diffusion_model.");
    let src = open(&path).unwrap();
    assert_eq!(
        detect(src.as_ref()).unwrap().prefix,
        "model.diffusion_model."
    );
    let dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    let expected = Krea2DitConfig {
        features: F,
        layers: LAYERS,
        heads: HEADS,
        kv_heads: KV,
        mlp_hidden: MLP,
        txt_layers: TAPS,
        txt_dim: TXT,
        txt_heads: 1,
        txt_kv_heads: 1,
        txt_mlp_hidden: TXT_MLP,
        ..Default::default()
    };
    assert_eq!(dit.config(), &expected);
}

#[test]
fn matches_naive_reference_f32() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    let r = reference(&path);
    let c = cond(1);
    // Odd latent size: circular padding and cropping.
    let x = randn(&[1, C, 7, 9], 2);
    let y = dit.forward(&x, 0.7, &c).unwrap();
    assert_eq!(y.dims(), [1, C, 7, 9]);
    let expected = r.forward(&x, 0.7, &c.context);
    let err = rel_l2(&y, &expected);
    assert!(err < 1e-4, "rel l2 {err}");
}

#[test]
fn quantized_matches_reference() {
    for q in [GgmlDType::Q4_0, GgmlDType::Q8_0] {
        let dir = tempdir().unwrap();
        let path = dir.path().join("k.gguf");
        write_model(&path, q, "");
        let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
        let r = reference(&path);
        let c = cond(3);
        let x = randn(&[1, C, 8, 6], 4);
        let y = dit.forward(&x, 0.3, &c).unwrap();
        let expected = r.forward(&x, 0.3, &c.context);
        let err = rel_l2(&y, &expected);
        // The CPU QMatMul quantizes activations to Q8_0.
        assert!(err < 2e-2, "{q:?}: rel l2 {err}");
    }
}

#[test]
fn prepare_matches_direct_and_frees_prep_weights() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    // Dense weights: the CPU QMatMul quantizes activations, which turns rounding-level
    // differences between batched and single-sigma prep into visible ones.
    write_model(&path, GgmlDType::F32, "");
    let c = cond(5);
    let x = randn(&[1, C, 6, 8], 6);
    let sigmas = [1.0, 0.6, 0.25, 0.0];

    let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    dit.prepare(&c, &sigmas).unwrap();
    assert!(!dit.prep_weights_resident());
    let prepared: Vec<Tensor> = (0..sigmas.len())
        .map(|i| dit.velocity(&x, i).unwrap())
        .collect();
    assert!(dit.velocity(&x, sigmas.len()).is_err());

    let opts = Krea2Options {
        retain_prep_weights: true,
        ..Default::default()
    };
    let mut direct_dit = Krea2Dit::load(&path, &Device::Cpu, opts).unwrap();
    for (i, &s) in sigmas.iter().enumerate() {
        let direct = direct_dit.forward(&x, s, &c).unwrap();
        assert!(direct_dit.prep_weights_resident());
        let err = rel_l2(&prepared[i], &direct);
        assert!(err < 1e-5, "step {i}: {err}");
    }
    // A second prepare reloads the dropped weights.
    dit.prepare(&cond(7), &sigmas[1..2]).unwrap();
    let y = dit.velocity(&x, 0).unwrap();
    let direct = direct_dit.forward(&x, sigmas[1], &cond(7)).unwrap();
    assert!(rel_l2(&y, &direct) < 1e-5);
}

#[test]
fn batch_broadcasts_conditioning() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    let c = cond(8);
    let x = randn(&[2, C, 4, 4], 9);
    dit.prepare(&c, &[0.5]).unwrap();
    let y = dit.velocity(&x, 0).unwrap();
    for i in 0..2 {
        let yi = dit.velocity(&x.narrow(0, i, 1).unwrap(), 0).unwrap();
        assert!(rel_l2(&y.narrow(0, i, 1).unwrap(), &yi) < 1e-5);
    }
}

#[test]
fn f16_activations_close_to_f32() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let c = cond(10);
    let x = randn(&[1, C, 4, 6], 11);
    let mut a = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    let opts = Krea2Options {
        dtype: DType::F16,
        ..Default::default()
    };
    let mut b = Krea2Dit::load(&path, &Device::Cpu, opts).unwrap();
    let ya = a.forward(&x, 0.5, &c).unwrap();
    let yb = b.forward(&x, 0.5, &c).unwrap();
    assert_eq!(yb.dtype(), DType::F32);
    let err = rel_l2(&yb, &ya);
    assert!(err < 1e-2, "{err}");
}

#[test]
fn max_layers_slices() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let opts = Krea2Options {
        max_layers: Some(1),
        ..Default::default()
    };
    let dit = Krea2Dit::load(&path, &Device::Cpu, opts).unwrap();
    assert_eq!(dit.config().layers, 1);
}

/// The tiny model on Metal against the CPU, with dense and Q4_0 weights.
#[cfg(feature = "metal")]
#[test]
fn metal_matches_cpu() {
    let metal = Device::new_metal(0).unwrap();
    for q in [GgmlDType::F32, GgmlDType::Q4_0] {
        let dir = tempdir().unwrap();
        let path = dir.path().join("k.gguf");
        write_model(&path, q, "");
        let c = cond(12);
        let x = randn(&[1, C, 7, 10], 13);
        let mut cpu = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
        let exact = Krea2Options {
            tuning: semantic_image_local::dit::ops::Tuning::exact(),
            ..Default::default()
        };
        let sigmas = [0.9, 0.4];
        cpu.prepare(&c, &sigmas).unwrap();
        // Exact f32 path, then the default fast path (f16 attention and f16 GEMM).
        for (opts, f32_tol) in [(exact, 1e-4), (Krea2Options::default(), 1e-2)] {
            let mut gpu = Krea2Dit::load(&path, &metal, opts).unwrap();
            gpu.prepare(&c, &sigmas).unwrap();
            for step in 0..2 {
                let a = cpu.velocity(&x, step).unwrap();
                let b = gpu
                    .velocity(&x, step)
                    .unwrap()
                    .to_device(&Device::Cpu)
                    .unwrap();
                let err = rel_l2(&b, &a);
                // Q4_0: the CPU quantizes activations to Q8_0, Metal does not.
                let tol = if q == GgmlDType::F32 { f32_tol } else { 2e-2 };
                assert!(err < tol, "{q:?} step {step}: {err}");
            }
        }
        let f16 = Krea2Options {
            dtype: DType::F16,
            ..Default::default()
        };
        let mut gpu16 = Krea2Dit::load(&path, &metal, f16).unwrap();
        gpu16.prepare(&c, &sigmas).unwrap();
        let a = cpu.velocity(&x, 0).unwrap();
        let b = gpu16
            .velocity(&x, 0)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let err = rel_l2(&b, &a);
        assert!(err < 3e-2, "{q:?} f16: {err}");
    }
}

#[test]
fn reference_latents_match_reference() {
    use semantic_image_local::model::RefMethod;
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let r = reference(&path);
    let c = cond(20);
    let x = randn(&[2, C, 6, 8], 21);
    let refs = [randn(&[1, C, 5, 4], 22), randn(&[1, C, 4, 6], 23)];
    let sigmas = [0.8, 0.3];
    for (method, zero) in [
        (RefMethod::IndexTimestepZero, true),
        (RefMethod::Index, false),
    ] {
        let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
        dit.set_reference_latents(&refs, method).unwrap();
        dit.prepare(&c, &sigmas).unwrap();
        for (step, &s) in sigmas.iter().enumerate() {
            let y = dit.velocity(&x, step).unwrap();
            assert_eq!(y.dims(), x.dims());
            let expected = r.forward_refs(&x, s, &c.context, &refs, zero);
            let err = rel_l2(&y, &expected);
            assert!(err < 1e-4, "{method:?} step {step}: {err}");
        }
        // The refs change the output.
        let plain = r.forward(&x, sigmas[0], &c.context);
        assert!(rel_l2(&dit.velocity(&x, 0).unwrap(), &plain) > 1e-3);
    }
    // Clearing them restores the plain model.
    let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    dit.set_reference_latents(&refs, RefMethod::Index).unwrap();
    dit.set_reference_latents(&[], RefMethod::Index).unwrap();
    dit.prepare(&c, &sigmas).unwrap();
    let plain = r.forward(&x, sigmas[1], &c.context);
    assert!(rel_l2(&dit.velocity(&x, 1).unwrap(), &plain) < 1e-4);
}

#[test]
fn guided_prepares_both_conditionings() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let r = reference(&path);
    let (c, u) = (
        cond(30),
        Cond {
            context: randn(&[1, 3, TAPS, TXT], 31),
        },
    );
    let x = randn(&[1, C, 4, 6], 32);
    let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    assert!(dit.velocity_uncond(&x, 0).is_err());
    dit.prepare_guided(&c, &u, &[0.7, 0.2]).unwrap();
    assert!(!dit.prep_weights_resident());
    for (step, s) in [0.7, 0.2].into_iter().enumerate() {
        let yc = dit.velocity(&x, step).unwrap();
        let yu = dit.velocity_uncond(&x, step).unwrap();
        assert!(rel_l2(&yc, &r.forward(&x, s, &c.context)) < 1e-4);
        assert!(rel_l2(&yu, &r.forward(&x, s, &u.context)) < 1e-4);
    }
}

/// One `prepare`, then latents of different sizes (multi-resolution sampling).
#[test]
fn latent_size_can_change_between_steps() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let r = reference(&path);
    let c = cond(40);
    let sigmas = [0.9, 0.5, 0.1];
    let mut dit = Krea2Dit::load(&path, &Device::Cpu, Krea2Options::default()).unwrap();
    dit.prepare(&c, &sigmas).unwrap();
    for (step, (h, w)) in [(4, 6), (8, 12), (8, 12)].into_iter().enumerate() {
        let x = randn(&[1, C, h, w], 41 + step as u64);
        let y = dit.velocity(&x, step).unwrap();
        let expected = r.forward(&x, sigmas[step], &c.context);
        assert!(rel_l2(&y, &expected) < 1e-4, "step {step}");
    }
}

/// The MLP tiled by weight slabs (several slabs and token passes) equals the token-chunked MLP.
#[test]
fn mlp_slabs_match_token_chunks() {
    use semantic_image_local::dit::ops::Tuning;
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let c = cond(50);
    let x = randn(&[1, C, 6, 10], 51);
    let run = |tuning: Tuning| {
        let opts = Krea2Options {
            tuning,
            ..Default::default()
        };
        let mut dit = Krea2Dit::load(&path, &Device::Cpu, opts).unwrap();
        dit.forward(&x, 0.6, &c).unwrap()
    };
    let chunks = run(Tuning {
        mlp_slabs: false,
        mlp_chunk: 7,
        ..Tuning::default()
    });
    // Hidden 768 in slabs of 160 (the last one 128), down slabs of the default size,
    // tokens in 3 passes.
    let slabs = run(Tuning {
        mlp_slabs: true,
        mlp_slab_rows: 160,
        mlp_chunk: 8,
        ..Tuning::default()
    });
    let err = rel_l2(&slabs, &chunks);
    assert!(err < 1e-6, "{err}");
}

/// First-block step caching: an unchanged first-block residual reuses the later blocks'
/// residual exactly; guards and the per-image reset apply.
#[test]
fn step_cache_reuses_unchanged_steps() {
    step_cache_on(&Device::Cpu);
    #[cfg(feature = "metal")]
    step_cache_on(&Device::new_metal(0).unwrap());
}

fn step_cache_on(dev: &Device) {
    use semantic_image_local::StepCache;
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let c = cond(60);
    let x = randn(&[1, C, 4, 6], 61);
    let y = randn(&[1, C, 4, 6], 62);
    let sigmas = [0.5, 0.5, 0.5, 0.5];
    let mut plain = Krea2Dit::load(&path, dev, Krea2Options::default()).unwrap();
    plain.prepare(&c, &sigmas).unwrap();
    let mut dit = Krea2Dit::load(&path, dev, Krea2Options::default()).unwrap();
    dit.set_step_cache(Some(StepCache {
        threshold: 1e-3,
        warmup_steps: 1,
        max_consecutive: 1,
    }))
    .unwrap();
    dit.prepare(&c, &sigmas).unwrap();
    // Same input and sigma: the first block's residual is unchanged, so step 1 reuses the
    // cache and matches the full computation; step 2 must compute (max 1 in a row); step 3
    // with a different input computes.
    let expected = plain.velocity(&x, 0).unwrap();
    for step in 0..3 {
        let v = dit.velocity(&x, step).unwrap();
        // The cached residual is stored in f16 on Metal.
        let tol = if dev.is_metal() { 2e-3 } else { 1e-5 };
        assert!(rel_l2(&v, &expected) < tol, "step {step}");
    }
    let v3 = dit.velocity(&y, 3).unwrap();
    assert!(rel_l2(&v3, &plain.velocity(&y, 3).unwrap()) < 1e-4);
    assert_eq!(dit.skipped_steps(), [1]);
    // A new trajectory (step 0 again) starts without a cache.
    dit.velocity(&x, 0).unwrap();
    dit.velocity(&y, 1).unwrap();
    assert_eq!(dit.skipped_steps(), [1]);
    // A new prepare clears the record.
    dit.prepare(&c, &sigmas).unwrap();
    assert!(dit.skipped_steps().is_empty());
}

/// Writes a LoRA for the tiny model (every target in all three namespaces, rank 4) and the
/// tiny model with the same updates merged (`W + strength * B A`), for the naive reference.
fn write_lora_and_merged(
    model: &std::path::Path,
    lora: &std::path::Path,
    merged: &std::path::Path,
    strength: f32,
) {
    use semantic_image_local::test_util::SafetensorsWriter;
    use semantic_image_local::weights::GgufWeights;
    let src = GgufWeights::open(model).unwrap();
    let mut prefixes: Vec<String> = (0..LAYERS).map(|i| format!("blocks.{i}")).collect();
    for kind in ["layerwise_blocks", "refiner_blocks"] {
        for i in 0..2 {
            prefixes.push(format!("txtfusion.{kind}.{i}"));
        }
    }
    let targets = [
        "attn.gate",
        "attn.wq",
        "attn.wk",
        "attn.wv",
        "attn.wo",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    ];
    let rank = 4;
    let mut lw = SafetensorsWriter::new();
    let mut deltas = std::collections::HashMap::new();
    let mut seed = 900;
    for p in &prefixes {
        for t in targets {
            let name = format!("{p}.{t}");
            let w = src.tensor(&format!("{name}.weight"), &Device::Cpu).unwrap();
            let (o, i) = w.dims2().unwrap();
            seed += 2;
            let a = (randn(&[rank, i], seed) * (0.3 / (i as f64).sqrt())).unwrap();
            let b = (randn(&[o, rank], seed + 1) * 0.3).unwrap();
            let delta = (b.matmul(&a).unwrap() * strength as f64).unwrap();
            deltas.insert(format!("{name}.weight"), delta);
            lw.tensor(&format!("diffusion_model.{name}.lora_A.weight"), a)
                .tensor(&format!("diffusion_model.{name}.lora_B.weight"), b);
        }
    }
    lw.write(lora).unwrap();
    let mut mw = GgufWriter::new();
    for m in src.list() {
        let t = src.tensor(&m.name, &Device::Cpu).unwrap();
        let t = match deltas.get(&m.name) {
            Some(d) => (t + d).unwrap(),
            None => t,
        };
        mw.tensor(&m.name, &t, GgmlDType::F32).unwrap();
    }
    mw.write(merged).unwrap();
}

/// The unmerged LoRA side paths equal merged weights: all three namespaces, the fused and
/// permuted projections (wq/wk rope order, gate/up, also tiled in several slabs).
#[test]
fn lora_side_path_matches_merged_weights() {
    use semantic_image_local::LoraSpec;
    use semantic_image_local::dit::ops::Tuning;
    let dir = tempdir().unwrap();
    let (model, lora, merged) = (
        dir.path().join("k.gguf"),
        dir.path().join("l.safetensors"),
        dir.path().join("m.gguf"),
    );
    write_model(&model, GgmlDType::F32, "");
    write_lora_and_merged(&model, &lora, &merged, 0.7);
    let r = reference(&merged);
    let c = cond(70);
    let x = randn(&[1, C, 6, 8], 71);
    let expected = r.forward(&x, 0.6, &c.context);
    let base = reference(&model).forward(&x, 0.6, &c.context);
    assert!(
        rel_l2(&expected, &base) > 1e-2,
        "the LoRA changes the output"
    );
    for tuning in [
        Tuning::default(),
        Tuning {
            mlp_slab_rows: 160,
            mlp_chunk: 8,
            ..Tuning::default()
        },
        Tuning {
            mlp_slabs: false,
            ..Tuning::default()
        },
    ] {
        let opts = Krea2Options {
            lora: Some(LoraSpec::new(&lora, 0.7)),
            tuning,
            ..Default::default()
        };
        let mut dit = Krea2Dit::load(&model, &Device::Cpu, opts).unwrap();
        let y = dit.forward(&x, 0.6, &c).unwrap();
        let err = rel_l2(&y, &expected);
        assert!(err < 1e-4, "{tuning:?}: {err}");
        // Removing it restores the base model.
        dit.set_lora(None).unwrap();
        assert!(rel_l2(&dit.forward(&x, 0.6, &c).unwrap(), &base) < 1e-4);
    }
}

#[test]
fn lora_rejects_unmapped_and_mismatched_updates() {
    use semantic_image_local::test_util::SafetensorsWriter;
    let dir = tempdir().unwrap();
    let model = dir.path().join("k.gguf");
    write_model(&model, GgmlDType::F32, "");
    let dit = Krea2Dit::load(&model, &Device::Cpu, Krea2Options::default()).unwrap();
    let write = |name: &str, a: &[usize], b: &[usize]| {
        let path = dir
            .path()
            .join(format!("{}.safetensors", name.replace('.', "_")));
        let mut w = SafetensorsWriter::new();
        w.tensor(
            &format!("diffusion_model.{name}.lora_A.weight"),
            randn(a, 1),
        )
        .tensor(
            &format!("diffusion_model.{name}.lora_B.weight"),
            randn(b, 2),
        );
        w.write(&path).unwrap();
        path
    };
    // A good one loads.
    let ok = write("blocks.0.attn.wq", &[4, F], &[HEADS * HD, 4]);
    assert_eq!(dit.load_lora(&ok, None).unwrap().pairs.len(), 1);
    // Unknown target, wrong input dim, wrong output dim.
    for (name, a, b) in [
        ("blocks.0.attn.nope", vec![4, F], vec![F, 4]),
        ("blocks.9.attn.wq", vec![4, F], vec![F, 4]),
        ("blocks.0.attn.wk", vec![4, F + 1], vec![KV * HD, 4]),
        ("blocks.0.attn.wk", vec![4, F], vec![HEADS * HD, 4]),
    ] {
        let path = write(name, &a, &b);
        assert!(dit.load_lora(&path, None).is_err(), "{name} {a:?} {b:?}");
    }
}

/// Reference views `[1, C, h, w]` of unequal aspect ratios.
fn ref_views(seed: u64) -> Vec<Tensor> {
    vec![randn(&[1, C, 4, 6], seed), randn(&[1, C, 6, 4], seed + 1)]
}

/// The isolated-reference cache (ReID): prefilled reference K/V attended by the live tokens
/// equals an explicit forward over [text, target, refs] in which the reference queries see
/// only the references (t = 0 for them), for two prompts, two noises, several steps, one and
/// two views, with and without a LoRA.
#[test]
fn isolated_reference_cache_matches_masked_forward() {
    use semantic_image_local::LoraSpec;
    let dir = tempdir().unwrap();
    let (model, lora, merged) = (
        dir.path().join("k.gguf"),
        dir.path().join("l.safetensors"),
        dir.path().join("m.gguf"),
    );
    write_model(&model, GgmlDType::F32, "");
    write_lora_and_merged(&model, &lora, &merged, 1.0);
    let sigmas = [0.9, 0.5, 0.2];
    for with_lora in [false, true] {
        let opts = Krea2Options {
            lora: with_lora.then(|| LoraSpec::new(&lora, 1.0)),
            ..Default::default()
        };
        let r = reference(if with_lora { &merged } else { &model });
        let mut dit = Krea2Dit::load(&model, &Device::Cpu, opts).unwrap();
        for views in [1, 2] {
            let refs = &ref_views(80)[..views];
            let kv = std::sync::Arc::new(dit.prefill_reference_kv(refs).unwrap());
            assert_eq!(kv.grids().len(), views);
            assert!(kv.bytes() > 0);
            dit.use_reference_kv(Some(kv.clone())).unwrap();
            for (ci, ni) in [(81, 82), (83, 84)] {
                let c = cond(ci);
                let x = randn(&[1, C, 6, 8], ni);
                dit.prepare(&c, &sigmas).unwrap();
                for (step, &s) in sigmas.iter().enumerate() {
                    let v = dit.velocity(&x, step).unwrap();
                    assert_eq!(v.dims(), x.dims());
                    let expected = r.forward_refs_iso(&x, s, &c.context, refs, true, true);
                    let err = rel_l2(&v, &expected);
                    assert!(
                        err < 1e-4,
                        "lora {with_lora} views {views} step {step}: {err}"
                    );
                    // The references matter, and isolation matters.
                    let plain = r.forward(&x, s, &c.context);
                    assert!(rel_l2(&v, &plain) > 1e-3);
                    let joint = r.forward_refs_iso(&x, s, &c.context, refs, true, false);
                    assert!(rel_l2(&v, &joint) > 1e-4);
                }
            }
        }
        // Off again: the text-only model.
        dit.use_reference_kv(None).unwrap();
        let c = cond(85);
        let x = randn(&[1, C, 4, 4], 86);
        let plain = r.forward(&x, 0.5, &c.context);
        assert!(rel_l2(&dit.forward(&x, 0.5, &c).unwrap(), &plain) < 1e-4);
    }
}

/// The cache depends only on the ordered references: not on prompts or noise used in
/// between; reordering the views changes it.
#[test]
fn reference_cache_depends_only_on_ordered_refs() {
    let dir = tempdir().unwrap();
    let model = dir.path().join("k.gguf");
    write_model(&model, GgmlDType::F32, "");
    let mut dit = Krea2Dit::load(&model, &Device::Cpu, Krea2Options::default()).unwrap();
    let refs = ref_views(90);
    let a = dit.prefill_reference_kv(&refs).unwrap();
    dit.prepare(&cond(91), &[0.7]).unwrap();
    dit.velocity(&randn(&[1, C, 4, 4], 92), 0).unwrap();
    let b = dit.prefill_reference_kv(&refs).unwrap();
    for i in 0..LAYERS {
        let ((ka, va), (kb, vb)) = (a.layer(i).unwrap(), b.layer(i).unwrap());
        assert_eq!(rel_l2(ka, kb), 0.0, "layer {i}");
        assert_eq!(rel_l2(va, vb), 0.0, "layer {i}");
    }
    // [1, R, KV, D], R = 2*3 + 3*2 patches.
    assert_eq!(a.layer(0).unwrap().0.dims(), [1, 12, KV, HD]);
    let swapped = dit
        .prefill_reference_kv(&[refs[1].clone(), refs[0].clone()])
        .unwrap();
    // The first view's tokens: different position ids and attention context.
    let k0 = a.layer(LAYERS - 1).unwrap().0.narrow(1, 0, 6).unwrap();
    let k0s = swapped
        .layer(LAYERS - 1)
        .unwrap()
        .0
        .narrow(1, 6, 6)
        .unwrap();
    assert!(rel_l2(&k0s, &k0) > 1e-3);
    // Joint reference latents and an isolated cache are exclusive.
    dit.use_reference_kv(Some(std::sync::Arc::new(a))).unwrap();
    assert!(
        dit.set_reference_latents(&refs, semantic_image_local::RefMethod::Index)
            .is_err()
    );
}

/// Compacting the reference cache (copying every key and value into storage of exactly its
/// size, what the prefill does to leave the pooled scratch buffers) keeps the K/V and the
/// sampling identical. The CPU stand-in for the Metal pinning: the K/V as views into larger
/// tensors, which hold their parents until compacted.
#[test]
fn compacted_reference_cache_is_identical() {
    let dir = tempdir().unwrap();
    let model = dir.path().join("k.gguf");
    write_model(&model, GgmlDType::F32, "");
    let mut dit = Krea2Dit::load(&model, &Device::Cpu, Krea2Options::default()).unwrap();
    let refs = ref_views(70);
    let raw = dit.prefill_reference_kv_uncompacted(&refs).unwrap();
    let kv = dit.prefill_reference_kv(&refs).unwrap();
    assert_eq!(kv.held_bytes(), kv.bytes());
    // Each tensor in the middle of a 3x larger one.
    let pinned = raw
        .map_tensors(|t| {
            let padded = Tensor::cat(&[t, t, t], 1)?;
            Ok(padded.narrow(1, t.dim(1)?, t.dim(1)?)?)
        })
        .unwrap();
    assert_eq!(pinned.held_bytes(), 3 * pinned.bytes());
    let compact = pinned.compact().unwrap();
    assert_eq!(compact.held_bytes(), compact.bytes());
    assert_eq!(compact.bytes(), raw.bytes());
    assert_eq!(compact.grids(), raw.grids());
    for i in 0..LAYERS {
        let (k, v) = compact.layer(i).unwrap();
        assert!(k.is_contiguous() && v.is_contiguous());
        for (a, b) in [(k, raw.layer(i).unwrap().0), (v, raw.layer(i).unwrap().1)] {
            assert_eq!(a.dims(), b.dims());
            let (a, b) = (a.flatten_all().unwrap(), b.flatten_all().unwrap());
            assert_eq!(
                a.to_vec1::<f32>().unwrap(),
                b.to_vec1::<f32>().unwrap(),
                "layer {i}"
            );
        }
        let (k, v) = kv.layer(i).unwrap();
        assert_eq!(rel_l2(k, raw.layer(i).unwrap().0), 0.0);
        assert_eq!(rel_l2(v, raw.layer(i).unwrap().1), 0.0);
    }
    // Sampling with each: bit-identical velocities.
    let sigmas = [0.8, 0.3];
    let c = cond(71);
    let x = randn(&[1, C, 6, 8], 72);
    let mut run = |kv: Krea2RefKv| {
        dit.use_reference_kv(Some(std::sync::Arc::new(kv))).unwrap();
        dit.prepare(&c, &sigmas).unwrap();
        let v: Vec<Vec<f32>> = (0..sigmas.len())
            .map(|step| {
                let v = dit.velocity(&x, step).unwrap();
                v.flatten_all().unwrap().to_vec1().unwrap()
            })
            .collect();
        dit.use_reference_kv(None).unwrap();
        v
    };
    let expected = run(raw);
    assert_eq!(run(pinned), expected);
    assert_eq!(run(compact), expected);
    assert_eq!(run(kv), expected);
}

/// The isolated-reference cache on Metal (f32 grouped attention and f16 attention) against
/// the CPU.
#[cfg(feature = "metal")]
#[test]
fn isolated_reference_cache_metal_matches_cpu() {
    use semantic_image_local::dit::ops::Tuning;
    let metal = Device::new_metal(0).unwrap();
    let dir = tempdir().unwrap();
    let path = dir.path().join("k.gguf");
    write_model(&path, GgmlDType::F32, "");
    let refs = ref_views(95);
    let c = cond(96);
    let x = randn(&[1, C, 6, 8], 97);
    let sigmas = [0.8, 0.4];
    let lora = dir.path().join("l.safetensors");
    write_lora_and_merged(&path, &lora, &dir.path().join("m.gguf"), 1.0);
    let run = |dev: &Device, tuning: Tuning, with_lora: bool| {
        let opts = Krea2Options {
            tuning,
            lora: with_lora.then(|| semantic_image_local::lora::LoraSpec::new(&lora, 1.0)),
            ..Default::default()
        };
        let mut dit = Krea2Dit::load(&path, dev, opts).unwrap();
        let refs: Vec<Tensor> = refs.iter().map(|r| r.to_device(dev).unwrap()).collect();
        let kv = std::sync::Arc::new(dit.prefill_reference_kv(&refs).unwrap());
        dit.use_reference_kv(Some(kv)).unwrap();
        dit.prepare(&c, &sigmas).unwrap();
        dit.velocity(&x.to_device(dev).unwrap(), 1)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
    };
    for with_lora in [false, true] {
        let cpu = run(&Device::Cpu, Tuning::exact(), with_lora);
        for (tuning, tol) in [
            (
                Tuning {
                    attn_f16: false,
                    ..Tuning::default()
                },
                1e-3,
            ),
            (Tuning::default(), 2e-2),
        ] {
            let m = run(&metal, tuning, with_lora);
            let err = rel_l2(&m, &cpu);
            println!("refs on metal, lora {with_lora}, {tuning:?}: rel L2 {err:.2e}");
            assert!(err < tol, "lora {with_lora} {tuning:?}: {err}");
        }
    }
}
