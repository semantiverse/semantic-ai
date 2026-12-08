use candle_core::{Error, Tensor};
use candle_nn::{Linear, VarBuilder, linear, ops::softmax_last_dim};

use super::rope::Rope;

pub(super) struct Attention {
    qkv: Linear,
    output: Linear,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    pub(super) fn load(hidden: usize, heads: usize, vb: VarBuilder<'_>) -> Result<Self, Error> {
        let head_dim = hidden / heads;
        let scale = (head_dim as f64).sqrt().recip();
        // Scale the query projection once. The scalar commutes with the rotary transform.
        let scale_query = |tensor: Tensor| {
            let query = tensor.narrow(0, 0, hidden)?.affine(scale, 0.0)?;
            let key_value = tensor.narrow(0, hidden, 2 * hidden)?;
            Tensor::cat(&[query, key_value], 0)
        };
        let qkv = vb.pp("qkv_proj");
        let weight = scale_query(qkv.get((3 * hidden, hidden), "weight")?)?;
        let bias = scale_query(qkv.get(3 * hidden, "bias")?)?;
        Ok(Self {
            qkv: Linear::new(weight, Some(bias)),
            output: linear(hidden, hidden, vb.pp("o_proj"))?,
            heads,
            head_dim,
        })
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        rope: &Rope,
        score_budget: usize,
    ) -> Result<Tensor, Error> {
        let (batch, len, hidden) = x.dims3()?;
        let (q, k, v) = project_qkv(&self.qkv, x, self.heads, self.head_dim)?;
        let q = rope.apply(&q)?;
        let k = rope.apply(&k)?.transpose(2, 3)?;
        let context = attend(&q, &k, &v, mask, score_budget)?;
        super::project(
            &self.output,
            &context.transpose(1, 2)?.reshape((batch, len, hidden))?,
        )
    }
}

// Split the packed projection into dense [batch, head, token, channel] tensors.
pub(super) fn project_qkv(
    qkv: &Linear,
    x: &Tensor,
    heads: usize,
    head_dim: usize,
) -> Result<(Tensor, Tensor, Tensor), Error> {
    let (batch, len, _) = x.dims3()?;
    let packed = super::project(qkv, x)?.reshape((batch, len, 3, heads, head_dim))?;
    let split = |part| {
        packed
            .narrow(2, part, 1)?
            .squeeze(2)?
            .transpose(1, 2)?
            .contiguous()
    };
    Ok((split(0)?, split(1)?, split(2)?))
}

pub(super) fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    score_budget: usize,
) -> Result<Tensor, Error> {
    let (batch, heads, len, _) = q.dims4()?;
    // Bound the temporary score matrix even for a single full-context input.
    // Typical short batches use one batched matmul per attention operation.
    let rows = (score_budget / (batch * heads * len)).max(1);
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
