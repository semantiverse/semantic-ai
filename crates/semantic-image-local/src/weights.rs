//! Weight files: name to tensor lookup over GGUF and safetensors, and the [`Linear`] layer that
//! runs on quantized or dense weights.
//!
//! Both sources read only the header when opened and load tensors one at a time, so a model
//! can be moved to the device without a full host copy of the file.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_core::quantized::{GgmlDType, QMatMul, QTensor, gguf_file};
use candle_core::{DType, Device, Module, Tensor};
use semantic_image_core::TensorMeta;

use crate::{Error, Result};

/// Named tensors of a weight file.
///
/// Names are relative to the source's prefix: a source opened with prefix
/// `model.diffusion_model.` finds `model.diffusion_model.first.weight` as `first.weight`, and
/// lists only the tensors under the prefix.
pub trait WeightSource: Send + Sync {
    /// All tensors under the prefix, from the header.
    fn list(&self) -> Vec<TensorMeta>;

    /// One tensor's header entry.
    fn meta(&self, name: &str) -> Option<TensorMeta>;

    fn contains(&self, name: &str) -> bool {
        self.meta(name).is_some()
    }

    /// Whether the tensor is stored in a block-quantized format, which [`Self::qtensor`]
    /// keeps.
    fn is_quantized(&self, name: &str) -> bool;

    /// The tensor as a `QTensor`, in its stored format if that is a GGUF type. Dense
    /// safetensors data becomes an F32 `QTensor`.
    fn qtensor(&self, name: &str, device: &Device) -> Result<QTensor>;

    /// The tensor in its stored dtype, quantized tensors dequantized to f32.
    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor>;

    /// The tensor converted to `dtype`.
    fn tensor_as(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        Ok(self.tensor(name, device)?.to_dtype(dtype)?)
    }

    /// Appends the stored bytes of a block-quantized tensor to `buf` and returns its format
    /// and shape. GGUF reads straight from the file into `buf`, so a caller reusing one
    /// buffer keeps no per-tensor host copies.
    fn read_raw(&self, name: &str, buf: &mut Vec<u8>) -> Result<(GgmlDType, Vec<usize>)> {
        let q = self.qtensor(name, &Device::Cpu)?;
        buf.extend_from_slice(&q.data()?);
        Ok((q.dtype(), q.shape().dims().to_vec()))
    }

    /// Rows `ids` of the 2D tensor `name` (an embedding table), as f32 `[ids.len(), cols]` on
    /// `device`. GGUF and safetensors read only those rows from the file, so a large table
    /// never has to be loaded.
    fn rows(&self, name: &str, ids: &[u32], device: &Device) -> Result<Tensor> {
        let table = self.tensor(name, &Device::Cpu)?;
        let ids = Tensor::new(ids, &Device::Cpu)?;
        Ok(table
            .index_select(&ids, 0)?
            .to_dtype(DType::F32)?
            .to_device(device)?)
    }

    /// The linear layer `{name}.weight` with the optional `{name}.bias`. Quantized weights
    /// stay quantized; dense ones keep their stored dtype (see [`Linear::to_dtype`]).
    fn linear(&self, name: &str, device: &Device) -> Result<Linear> {
        let weight = format!("{name}.weight");
        let bias = format!("{name}.bias");
        let bias = match self.contains(&bias) {
            true => Some(self.tensor(&bias, device)?),
            false => None,
        };
        if self.is_quantized(&weight) {
            Linear::from_qtensor(self.qtensor(&weight, device)?, bias)
        } else {
            Ok(Linear::dense(self.tensor(&weight, device)?, bias)?)
        }
    }
}

/// Opens a GGUF or safetensors file, by its magic bytes.
pub fn open(path: impl AsRef<Path>) -> Result<Box<dyn WeightSource>> {
    let path = path.as_ref();
    let mut magic = [0u8; 4];
    File::open(path)?.read_exact(&mut magic)?;
    Ok(match &magic {
        b"GGUF" => Box::new(GgufWeights::open(path)?),
        _ => Box::new(SafetensorsWeights::open(path)?),
    })
}

fn weights_error(path: &Path, reason: impl ToString) -> Error {
    Error::Weights {
        path: path.display().to_string(),
        reason: reason.to_string(),
    }
}

fn strip<'a>(prefix: &str, name: &'a str) -> Option<&'a str> {
    name.strip_prefix(prefix)
}

/// A GGUF file. Tensors are read from the file one at a time.
pub struct GgufWeights {
    path: PathBuf,
    content: gguf_file::Content,
    file: Mutex<File>,
    prefix: String,
}

impl GgufWeights {
    /// Reads the header. This also works on a file truncated after the header, for listing.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut reader = BufReader::new(File::open(path)?);
        let content = gguf_file::Content::read(&mut reader).map_err(|e| weights_error(path, e))?;
        Ok(Self {
            path: path.to_path_buf(),
            content,
            file: Mutex::new(reader.into_inner()),
            prefix: String::new(),
        })
    }

    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// The key-value metadata (architecture hyperparameters, tokenizer vocabulary and merges).
    pub fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        &self.content.metadata
    }

    fn info(&self, name: &str) -> Option<&gguf_file::TensorInfo> {
        self.content
            .tensor_infos
            .get(&format!("{}{name}", self.prefix))
    }
}

fn gguf_meta(name: &str, info: &gguf_file::TensorInfo) -> TensorMeta {
    TensorMeta {
        name: name.to_string(),
        shape: info.shape.dims().to_vec(),
        dtype: format!("{:?}", info.ggml_dtype),
    }
}

impl WeightSource for GgufWeights {
    fn list(&self) -> Vec<TensorMeta> {
        let mut list: Vec<_> = self
            .content
            .tensor_infos
            .iter()
            .filter_map(|(name, info)| Some(gguf_meta(strip(&self.prefix, name)?, info)))
            .collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }

    fn meta(&self, name: &str) -> Option<TensorMeta> {
        self.info(name).map(|info| gguf_meta(name, info))
    }

    fn is_quantized(&self, name: &str) -> bool {
        self.info(name).is_some_and(|info| {
            !matches!(
                info.ggml_dtype,
                GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16
            )
        })
    }

    fn qtensor(&self, name: &str, device: &Device) -> Result<QTensor> {
        let info = self
            .info(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        info.read(&mut *file, self.content.tensor_data_offset, device)
            .map_err(|e| weights_error(&self.path, format!("{name}: {e}")))
    }

    fn read_raw(&self, name: &str, buf: &mut Vec<u8>) -> Result<(GgmlDType, Vec<usize>)> {
        use std::io::{Seek, SeekFrom};
        let info = self
            .info(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let dtype = info.ggml_dtype;
        let n = info.shape.elem_count() / dtype.block_size() * dtype.type_size();
        let start = buf.len();
        buf.resize(start + n, 0);
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(
            self.content.tensor_data_offset + info.offset,
        ))?;
        file.read_exact(&mut buf[start..])
            .map_err(|e| weights_error(&self.path, format!("{name}: {e}")))?;
        Ok((dtype, info.shape.dims().to_vec()))
    }

    fn rows(&self, name: &str, ids: &[u32], device: &Device) -> Result<Tensor> {
        use std::io::{Seek, SeekFrom};
        let info = self
            .info(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let (n_rows, cols) = info.shape.dims2()?;
        let dtype = info.ggml_dtype;
        if cols % dtype.block_size() != 0 {
            return Err(weights_error(
                &self.path,
                format!("{name}: rows are not whole blocks"),
            ));
        }
        let row_bytes = cols / dtype.block_size() * dtype.type_size();
        let mut data = vec![0u8; ids.len() * row_bytes];
        {
            let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
            let base = self.content.tensor_data_offset + info.offset;
            for (chunk, &id) in data.chunks_exact_mut(row_bytes).zip(ids) {
                if id as usize >= n_rows {
                    return Err(Error::invalid_input(format!(
                        "row {id} out of range for {name} with {n_rows} rows"
                    )));
                }
                file.seek(SeekFrom::Start(base + id as u64 * row_bytes as u64))?;
                file.read_exact(chunk)?;
            }
        }
        let storage = candle_core::quantized::QStorage::Cpu(dtype.from_data(data.into()));
        let q = QTensor::new(storage, (ids.len(), cols))?;
        Ok(q.dequantize(&Device::Cpu)?.to_device(device)?)
    }

    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let q = self.qtensor(name, device)?;
        Ok(match q.dtype() {
            GgmlDType::F16 => q.dequantize_f16(device)?,
            GgmlDType::BF16 => q.dequantize(device)?.to_dtype(DType::BF16)?,
            _ => q.dequantize(device)?,
        })
    }
}

struct SafetensorsEntry {
    dtype: DType,
    meta: TensorMeta,
    range: (usize, usize),
}

/// A memory-mapped safetensors file.
pub struct SafetensorsWeights {
    path: PathBuf,
    mmap: memmap2::Mmap,
    data_start: usize,
    tensors: HashMap<String, SafetensorsEntry>,
    metadata: HashMap<String, String>,
    prefix: String,
}

impl SafetensorsWeights {
    /// Maps the file and parses the header. This also works on a file truncated after the
    /// header, for listing.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        // SAFETY: the file is opened read-only; it must not be modified while mapped, as for
        // any memory-mapped model file.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let err = |reason: String| weights_error(path, reason);
        let header_len = mmap
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or_else(|| err("file too short".into()))?;
        let header = mmap
            .get(8..8usize.saturating_add(header_len))
            .ok_or_else(|| err("header extends past the end of the file".into()))?;
        let header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(header).map_err(|e| err(e.to_string()))?;

        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        for (name, value) in header {
            if name == "__metadata__" {
                metadata = serde_json::from_value(value).map_err(|e| err(e.to_string()))?;
                continue;
            }
            let info: safetensors::tensor::TensorInfo =
                serde_json::from_value(value).map_err(|e| err(format!("{name}: {e}")))?;
            // candle has no I8: int8 weights (ComfyUI `int8_tensorwise`) are exposed as raw
            // U8 bytes with the meta dtype "I8", for `convert` to reinterpret.
            let dtype = match info.dtype {
                safetensors::Dtype::I8 => DType::U8,
                dtype => DType::try_from(dtype).map_err(|e| err(format!("{name}: {e}")))?,
            };
            let meta = TensorMeta {
                name: name.clone(),
                shape: info.shape,
                dtype: format!("{:?}", info.dtype),
            };
            let range = info.data_offsets;
            tensors.insert(name, SafetensorsEntry { dtype, meta, range });
        }
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            data_start: 8 + header_len,
            tensors,
            metadata,
            prefix: String::new(),
        })
    }

    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// The `__metadata__` string map of the header.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    fn entry(&self, name: &str) -> Option<&SafetensorsEntry> {
        self.tensors.get(&format!("{}{name}", self.prefix))
    }

    /// The stored bytes of a tensor, straight from the memory map.
    pub fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        let entry = self
            .entry(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let (start, end) = entry.range;
        self.mmap
            .get(self.data_start + start..self.data_start + end)
            .ok_or_else(|| weights_error(&self.path, format!("{name}: data out of bounds")))
    }

    /// Tells the OS the mapped data is read once, front to back.
    pub fn advise_sequential(&self) {
        #[cfg(unix)]
        let _ = self.mmap.advise(memmap2::Advice::Sequential);
    }
}

impl WeightSource for SafetensorsWeights {
    fn list(&self) -> Vec<TensorMeta> {
        let mut list: Vec<_> = self
            .tensors
            .iter()
            .filter_map(|(name, entry)| {
                Some(TensorMeta {
                    name: strip(&self.prefix, name)?.to_string(),
                    ..entry.meta.clone()
                })
            })
            .collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }

    fn meta(&self, name: &str) -> Option<TensorMeta> {
        self.entry(name).map(|entry| TensorMeta {
            name: name.to_string(),
            ..entry.meta.clone()
        })
    }

    fn is_quantized(&self, _name: &str) -> bool {
        false
    }

    fn qtensor(&self, name: &str, device: &Device) -> Result<QTensor> {
        let tensor = self.tensor_as(name, DType::F32, device)?;
        Ok(QTensor::quantize(&tensor, GgmlDType::F32)?)
    }

    fn rows(&self, name: &str, ids: &[u32], device: &Device) -> Result<Tensor> {
        let entry = self
            .entry(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let &[n_rows, cols] = entry.meta.shape.as_slice() else {
            return Err(weights_error(
                &self.path,
                format!("{name}: not a 2D tensor"),
            ));
        };
        let row_bytes = cols * entry.dtype.size_in_bytes();
        let start = self.data_start + entry.range.0;
        let mut data = Vec::with_capacity(ids.len() * row_bytes);
        for &id in ids {
            if id as usize >= n_rows {
                return Err(Error::invalid_input(format!(
                    "row {id} out of range for {name} with {n_rows} rows"
                )));
            }
            let row = start + id as usize * row_bytes;
            let bytes = self
                .mmap
                .get(row..row + row_bytes)
                .ok_or_else(|| weights_error(&self.path, format!("{name}: data out of bounds")))?;
            data.extend_from_slice(bytes);
        }
        let rows = Tensor::from_raw_buffer(&data, entry.dtype, &[ids.len(), cols], &Device::Cpu)?;
        Ok(rows.to_dtype(DType::F32)?.to_device(device)?)
    }

    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let entry = self
            .entry(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let (start, end) = entry.range;
        let data = self
            .mmap
            .get(self.data_start + start..self.data_start + end)
            .ok_or_else(|| weights_error(&self.path, format!("{name}: data out of bounds")))?;
        Ok(Tensor::from_raw_buffer(
            data,
            entry.dtype,
            &entry.meta.shape,
            device,
        )?)
    }
}

/// A linear layer `y = x W^T + b`, on block-quantized or dense weights.
///
/// The output has the dtype of the input. Quantized matmuls compute in f32 (candle's QMatMul
/// kernels are f32 in and out); dense ones in the weight's dtype.
#[derive(Debug, Clone)]
pub enum Linear {
    /// Weight `[out, in]` quantized, bias in f32.
    Quant(QMatMul, Option<Tensor>),
    /// Weight `[out, in]` and bias in the same dtype.
    Dense(Tensor, Option<Tensor>),
}

impl Linear {
    /// Quantized weights become [`Linear::Quant`], F32/F16/BF16 ones [`Linear::Dense`].
    pub fn from_qtensor(weight: QTensor, bias: Option<Tensor>) -> Result<Self> {
        match weight.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => {
                let device = weight.device();
                Self::dense(weight.dequantize(&device)?, bias)
            }
            _ => {
                let bias = bias.map(|b| b.to_dtype(DType::F32)).transpose()?;
                Ok(Self::Quant(QMatMul::from_arc(Arc::new(weight))?, bias))
            }
        }
    }

    /// A dense layer, with the bias converted to the weight's dtype.
    pub fn dense(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        let bias = bias.map(|b| b.to_dtype(weight.dtype())).transpose()?;
        Ok(Self::Dense(weight, bias))
    }

    /// Converts dense weights to `dtype` (for example BF16 safetensors to F16 on Metal).
    /// Quantized weights are unchanged.
    pub fn to_dtype(self, dtype: DType) -> Result<Self> {
        Ok(match self {
            Self::Quant(..) => self,
            Self::Dense(w, b) => Self::dense(w.to_dtype(dtype)?, b)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let in_dtype = x.dtype();
        let (y, bias) = match self {
            Self::Quant(w, b) => {
                let x = x.to_dtype(DType::F32)?;
                // candle 0.11.1's Metal quantized matmul ignores the input's start offset
                // (and needs contiguous input), so views into a larger buffer are copied.
                let x = match x.is_contiguous() && x.layout().start_offset() == 0 {
                    true => x,
                    false => x.force_contiguous()?,
                };
                (w.forward(&x)?, b)
            }
            Self::Dense(w, b) => {
                let x = x.to_dtype(w.dtype())?;
                let (rows, cols) = w.dims2()?;
                let mut out_dims = x.dims().to_vec();
                let in_dim = out_dims.pop().unwrap_or(0);
                if in_dim != cols {
                    return Err(Error::invalid_input(format!(
                        "linear input has {in_dim} features, the weight expects {cols}"
                    )));
                }
                out_dims.push(rows);
                let x2 = x.reshape(((), cols))?;
                (x2.matmul(&w.t()?)?.reshape(out_dims)?, b)
            }
        };
        let y = match bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        };
        Ok(y.to_dtype(in_dtype)?)
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        Linear::forward(self, x).map_err(|e| match e {
            Error::Candle(e) => e,
            e => candle_core::Error::Msg(e.to_string()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{GgufWriter, SafetensorsWriter, randn, rel_l2};

    #[test]
    fn gguf_q4_0_and_f32_linear() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        let w = randn(&[48, 64], 1);
        let b = randn(&[48], 2);
        let dense = randn(&[16, 64], 3);
        let mut writer = GgufWriter::new();
        writer
            .metadata(
                "general.architecture",
                gguf_file::Value::String("test".into()),
            )
            .tensor("model.diffusion_model.proj.weight", &w, GgmlDType::Q4_0)
            .unwrap()
            .tensor("model.diffusion_model.proj.bias", &b, GgmlDType::F32)
            .unwrap()
            .tensor("model.diffusion_model.dense.weight", &dense, GgmlDType::F32)
            .unwrap()
            .tensor("other.weight", &dense, GgmlDType::Q8_0)
            .unwrap();
        writer.write(&path).unwrap();

        let src = GgufWeights::open(&path)
            .unwrap()
            .with_prefix("model.diffusion_model.");
        let names: Vec<_> = src.list().into_iter().map(|m| m.name).collect();
        assert_eq!(names, ["dense.weight", "proj.bias", "proj.weight"]);
        let meta = src.meta("proj.weight").unwrap();
        assert_eq!((meta.shape, meta.dtype.as_str()), (vec![48, 64], "Q4_0"));
        assert!(src.is_quantized("proj.weight"));
        assert!(!src.is_quantized("dense.weight"));
        assert!(src.metadata().contains_key("general.architecture"));

        let dev = Device::Cpu;
        let linear = src.linear("proj", &dev).unwrap();
        assert!(matches!(linear, Linear::Quant(_, Some(_))));
        let x = randn(&[2, 5, 64], 4);
        let y = linear.forward(&x).unwrap();
        assert_eq!(y.dims(), [2, 5, 48]);

        // Reference: the dequantized weight as a dense f32 layer.
        let wq = src.tensor("proj.weight", &dev).unwrap();
        assert_eq!(wq.dtype(), DType::F32);
        let reference = Linear::dense(wq.clone(), Some(b.clone())).unwrap();
        let expected = reference.forward(&x).unwrap();
        // QMatMul quantizes the activations to Q8_0 on CPU.
        assert!(rel_l2(&y, &expected) < 1e-2, "{}", rel_l2(&y, &expected));
        // Q4_0 itself is close to the original weight.
        assert!(rel_l2(&wq, &w) < 0.15);

        // F32 weights load dense and match exactly.
        let dense_linear = src.linear("dense", &dev).unwrap();
        assert!(matches!(dense_linear, Linear::Dense(_, None)));
        let y = dense_linear.forward(&x).unwrap();
        let expected = x.broadcast_matmul(&dense.t().unwrap()).unwrap();
        assert!(rel_l2(&y, &expected) < 1e-6);

        // The input dtype is kept.
        let y16 = linear.forward(&x.to_dtype(DType::F16).unwrap()).unwrap();
        assert_eq!(y16.dtype(), DType::F16);

        assert!(matches!(
            src.tensor("missing", &dev),
            Err(Error::MissingTensor(_))
        ));
        assert!(
            open(&path)
                .unwrap()
                .contains("model.diffusion_model.proj.weight")
        );
    }

    #[test]
    fn safetensors_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.safetensors");
        let w = randn(&[8, 16], 5);
        let b = randn(&[8], 6);
        let mut writer = SafetensorsWriter::new();
        writer
            .tensor("decoder.proj.weight", w.to_dtype(DType::BF16).unwrap())
            .tensor("decoder.proj.bias", b.clone())
            .metadata("format", "pt");
        writer.write(&path).unwrap();

        let src = SafetensorsWeights::open(&path)
            .unwrap()
            .with_prefix("decoder.");
        assert_eq!(src.metadata().get("format").map(String::as_str), Some("pt"));
        let meta = src.meta("proj.weight").unwrap();
        assert_eq!((meta.shape, meta.dtype.as_str()), (vec![8, 16], "BF16"));
        assert_eq!(src.list().len(), 2);

        let dev = Device::Cpu;
        let loaded = src.tensor("proj.weight", &dev).unwrap();
        assert_eq!(loaded.dtype(), DType::BF16);
        let w_bf16 = w
            .to_dtype(DType::BF16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert_eq!(rel_l2(&loaded.to_dtype(DType::F32).unwrap(), &w_bf16), 0.0);

        let linear = src
            .linear("proj", &dev)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let x = randn(&[3, 16], 7);
        let y = linear.forward(&x).unwrap();
        let expected = x
            .matmul(&w_bf16.t().unwrap())
            .unwrap()
            .broadcast_add(
                &b.to_dtype(DType::BF16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap(),
            )
            .unwrap();
        // The bias was rounded to the weight's dtype (BF16) on load.
        assert!(rel_l2(&y, &expected) < 1e-6, "{}", rel_l2(&y, &expected));
        assert!(open(&path).unwrap().contains("decoder.proj.bias"));
    }

    #[test]
    fn header_only_listing() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("big.gguf");
        let mut writer = GgufWriter::new();
        writer
            .tensor("blocks.0.w", &randn(&[64, 256], 8), GgmlDType::Q4_0)
            .unwrap();
        writer.write(&gguf).unwrap();
        let st = dir.path().join("big.safetensors");
        let mut writer = SafetensorsWriter::new();
        writer.tensor("w", randn(&[64, 256], 9));
        writer.write(&st).unwrap();

        for path in [&gguf, &st] {
            let len = std::fs::metadata(path).unwrap().len();
            let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
            file.set_len(len - 1024).unwrap();
            let src = open(path).unwrap();
            assert_eq!(src.list().len(), 1);
            let name = &src.list()[0].name;
            assert!(src.tensor(name, &Device::Cpu).is_err());
        }
    }
}
