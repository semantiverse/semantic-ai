//! The VAE: latent decoder and encoder, and reference views.

pub mod reference;
pub mod wan;

pub(crate) use wan::kernels as conv_kernels;

pub use wan::{Profile, Tiling, WanVaeDecoder, WanVaeEncoder, WanVaeOptions};
