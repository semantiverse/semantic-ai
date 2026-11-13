//! Safetensors weights, memory-mapped and converted to f32 burn tensors on access.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use burn::tensor::{Device, Tensor, TensorData};
use safetensors::{Dtype, SafeTensors};

use crate::{Error, Result};

/// Where a tensor's bytes are.
#[derive(Debug, Clone)]
struct Entry {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    range: std::ops::Range<usize>,
}

#[derive(Debug)]
struct Inner {
    files: Vec<memmap2::Mmap>,
    index: HashMap<String, Entry>,
    device: Device,
}

/// The tensors of one or more safetensors files, with a name prefix like candle's `VarBuilder`.
#[derive(Debug, Clone)]
pub struct Weights {
    inner: Arc<Inner>,
    prefix: String,
}

impl Weights {
    /// Memory-maps `path`; `rename` maps each stored name to the name used by the model, or
    /// drops the tensor.
    pub fn open(
        path: &Path,
        rename: impl Fn(&str) -> Option<String>,
        device: &Device,
    ) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: model files are not expected to be modified while loaded, the same assumption
        // every safetensors consumer makes.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let mut index = HashMap::new();
        {
            let tensors = SafeTensors::deserialize(&mmap)?;
            let base = mmap.as_ptr() as usize;
            for (name, view) in tensors.tensors() {
                let Some(name) = rename(&name) else { continue };
                let start = view.data().as_ptr() as usize - base;
                index.insert(
                    name,
                    Entry {
                        file: 0,
                        dtype: view.dtype(),
                        shape: view.shape().to_vec(),
                        range: start..start + view.data().len(),
                    },
                );
            }
        }
        Ok(Self {
            inner: Arc::new(Inner {
                files: vec![mmap],
                index,
                device: device.clone(),
            }),
            prefix: String::new(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// The weights under `name.`.
    pub fn pp(&self, name: impl std::fmt::Display) -> Self {
        let prefix = if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        };
        Self {
            inner: self.inner.clone(),
            prefix,
        }
    }

    fn full_name(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.inner.index.contains_key(&self.full_name(name))
    }

    /// Names of all tensors (with their full prefix).
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.inner.index.keys().map(String::as_str)
    }

    fn entry(&self, name: &str) -> Result<(String, &Entry)> {
        let full = self.full_name(name);
        let entry = self
            .inner
            .index
            .get(&full)
            .ok_or_else(|| Error::weights(format!("missing tensor {full}")))?;
        Ok((full, entry))
    }

    /// The tensor's values as f32, with its shape.
    pub fn values(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (full, entry) = self.entry(name)?;
        let bytes = &self.inner.files[entry.file][entry.range.clone()];
        let values = match entry.dtype {
            Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_le_bytes(*b).to_f32())
                .collect(),
            Dtype::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b).to_f32())
                .collect(),
            Dtype::I64 => bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b) as f32)
                .collect(),
            dtype => {
                return Err(Error::weights(format!(
                    "{full}: unsupported dtype {dtype:?}"
                )));
            }
        };
        Ok((values, entry.shape.clone()))
    }

    /// The tensor, checked to have `shape` elements in that order (a reshape of the stored
    /// shape is accepted when the element counts match, as for `[1, 1, d]` stored as `[d]`).
    pub fn get<const D: usize>(&self, name: &str, shape: [usize; D]) -> Result<Tensor<D>> {
        let (values, stored) = self.values(name)?;
        if stored.iter().product::<usize>() != shape.iter().product::<usize>() {
            return Err(Error::weights(format!(
                "{}: shape {stored:?}, expected {shape:?}",
                self.full_name(name)
            )));
        }
        Ok(Tensor::from_data(
            TensorData::new(values, shape),
            self.device(),
        ))
    }

    /// The stored shape of a tensor.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.entry(name)?.1.shape.clone())
    }
}

/// Builds an f32 tensor from values.
pub fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

/// The values of a tensor, as f32.
pub fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .expect("f32 data")
}
