mod attention;
pub(crate) mod bert;
pub(crate) mod gte;
mod rope;
#[cfg(target_arch = "x86_64")]
mod small_linear;

use candle_core::{Error, Tensor};
use candle_nn::{Linear, Module};

fn project(layer: &Linear, x: &Tensor) -> Result<Tensor, Error> {
    #[cfg(target_arch = "x86_64")]
    if let Some(output) = small_linear::forward(layer, x)? {
        return Ok(output);
    }
    layer.forward(x)
}
