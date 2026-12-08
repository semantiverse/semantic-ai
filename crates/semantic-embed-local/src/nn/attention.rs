use candle_core::{Error, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::softmax_last_dim};

use super::rope::Rope;

pub(super) struct Attention {
    qkv: Linear,
    output: Linear,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    pub(super) fn load(hidden: usize, heads: usize, vb: VarBuilder<'_>) -> Result<Self, Error> {
        Ok(Self {
            qkv: linear(hidden, 3 * hidden, vb.pp("qkv_proj"))?,
            output: linear(hidden, hidden, vb.pp("o_proj"))?,
            heads,
            head_dim: hidden / heads,
        })
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        rope: &Rope,
    ) -> Result<Tensor, Error> {
        let (batch, len, hidden) = x.dims3()?;
        // Split the packed projection into dense [batch, head, token, channel] tensors.
        let packed = self
            .qkv
            .forward(x)?
            .reshape((batch, len, 3, self.heads, self.head_dim))?;
        let split = |part| {
            packed
                .narrow(2, part, 1)?
                .squeeze(2)?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = rope
            .apply(&split(0)?)?
            .affine((self.head_dim as f64).sqrt().recip(), 0.0)?;
        let k = rope.apply(&split(1)?)?.transpose(2, 3)?;
        let v = split(2)?;
        drop(packed);
        let context = attend(&q, &k, &v, mask)?;
        self.output
            .forward(&context.transpose(1, 2)?.reshape((batch, len, hidden))?)
    }
}

fn attend(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor, Error> {
    let (batch, heads, len, _) = q.dims4()?;
    // Bound the temporary score matrix even for a single full-context input.
    // Typical short batches use one batched matmul per attention operation.
    let rows = (16 * 1024 * 1024 / (batch * heads * len)).max(1);
    let forward = |q: &Tensor| {
        let mut scores = q.matmul(k)?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }
        softmax_last_dim(&scores)?.matmul(v)
    };
    if rows >= len {
        return forward(q);
    }

    let blocks = (0..len)
        .step_by(rows)
        .map(|start| forward(&q.narrow(2, start, rows.min(len - start))?.contiguous()?))
        .collect::<Result<Vec<_>, _>>()?;
    Tensor::cat(&blocks, 2)
}
