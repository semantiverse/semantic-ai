/// A tensor as listed in a weight file header, without its data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    /// The name, with the weight source's prefix stripped.
    pub name: String,
    /// The logical shape, outermost dimension first (PyTorch order, also for GGUF).
    pub shape: Vec<usize>,
    /// The storage type as named by the file format: `Q4_0`, `Q8_0`, `F32` and so on for GGUF,
    /// `BF16`, `F8_E4M3` and so on for safetensors.
    pub dtype: String,
}
