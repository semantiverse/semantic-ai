//! The VAE: latent decoder and encoder, and reference views.

pub mod flux2;
pub mod reference;
pub mod wan;

pub(crate) use wan::kernels as conv_kernels;

pub use flux2::{Flux2VaeDecoder, Flux2VaeEncoder, Flux2VaeOptions};
pub use wan::{Profile, Tiling, WanVaeDecoder, WanVaeEncoder, WanVaeOptions};
