//! Helpers for tests: synthetic GGUF and safetensors files, and seeded random tensors.
//!
//! Enabled by the `test-util` feature (on for this crate's own tests).

use std::collections::HashMap;
use std::path::Path;

use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
use candle_core::{DType, Device, Tensor};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::{Error, Result};

pub use tempfile::{TempDir, tempdir};

/// A standard normal f32 tensor on the CPU, deterministic in `seed`.
pub fn randn(shape: &[usize], seed: u64) -> Tensor {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let n = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| StandardNormal.sample(&mut rng)).collect();
    Tensor::from_vec(data, shape, &Device::Cpu).expect("shape matches the data")
}

/// `||a - b|| / ||b||`, computed in f32.
pub fn rel_l2(a: &Tensor, b: &Tensor) -> f32 {
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
    let (a, b) = (f(a), f(b));
    let diff = (&a - &b).unwrap().sqr().unwrap().sum_all().unwrap();
    let norm = b.sqr().unwrap().sum_all().unwrap();
    (diff.to_scalar::<f32>().unwrap() / norm.to_scalar::<f32>().unwrap()).sqrt()
}

/// Builds a GGUF file. Tensors are quantized to the given type on insertion; quantized types
/// need the last dimension to be a multiple of their block size (32 for Q4_0 and Q8_0).
#[derive(Default)]
pub struct GgufWriter {
    metadata: Vec<(String, gguf_file::Value)>,
    tensors: Vec<(String, QTensor)>,
}

impl GgufWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn metadata(&mut self, key: &str, value: gguf_file::Value) -> &mut Self {
        self.metadata.push((key.to_string(), value));
        self
    }

    pub fn tensor(&mut self, name: &str, tensor: &Tensor, dtype: GgmlDType) -> Result<&mut Self> {
        let q = QTensor::quantize(tensor, dtype)?;
        self.tensors.push((name.to_string(), q));
        Ok(self)
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut file = std::fs::File::create(path)?;
        let metadata: Vec<_> = self.metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let tensors: Vec<_> = self.tensors.iter().map(|(k, t)| (k.as_str(), t)).collect();
        gguf_file::write(&mut file, &metadata, &tensors)?;
        Ok(())
    }
}

/// Builds a safetensors file; tensors keep their dtype.
#[derive(Default)]
pub struct SafetensorsWriter {
    tensors: Vec<(String, Tensor)>,
    metadata: HashMap<String, String>,
}

impl SafetensorsWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn tensor(&mut self, name: &str, tensor: Tensor) -> &mut Self {
        self.tensors.push((name.to_string(), tensor));
        self
    }

    /// An entry of the `__metadata__` header map.
    pub fn metadata(&mut self, key: &str, value: &str) -> &mut Self {
        self.metadata.insert(key.to_string(), value.to_string());
        self
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let metadata = (!self.metadata.is_empty()).then(|| self.metadata.clone());
        let tensors = self.tensors.iter().map(|(k, t)| (k.as_str(), t));
        safetensors::serialize_to_file(tensors, metadata, path).map_err(|e| Error::Weights {
            path: path.display().to_string(),
            reason: e.to_string(),
        })
    }
}
