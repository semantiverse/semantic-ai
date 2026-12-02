//! Shared plumbing for this crate's custom Metal kernels.
//!
//! A [`KernelLibrary`] holds one MSL source. It compiles the source once per Metal device and
//! caches each compute pipeline by function name:
//!
//! ```ignore
//! static KERNELS: KernelLibrary = KernelLibrary::new(SOURCE);
//! let pipeline = KERNELS.pipeline(metal_storage.device(), "my_kernel_f16")?;
//! ```

use std::sync::{Mutex, PoisonError};

use candle_core::MetalDevice;
use candle_metal_kernels::metal::{ComputePipeline, Library};

/// An MSL source with its compiled libraries and pipelines, per device (by registry id).
///
/// The caches only grow by whole entries, so a lock poisoned by a panic elsewhere still holds
/// consistent data and is used as is.
pub(crate) struct KernelLibrary {
    source: &'static str,
    libraries: Mutex<Vec<(u64, Library)>>,
    pipelines: Mutex<Vec<(u64, String, ComputePipeline)>>,
}

impl KernelLibrary {
    pub(crate) const fn new(source: &'static str) -> Self {
        Self {
            source,
            libraries: Mutex::new(Vec::new()),
            pipelines: Mutex::new(Vec::new()),
        }
    }

    /// The pipeline of the kernel function `name`, compiling the source on first use on
    /// `device`.
    pub(crate) fn pipeline(
        &self,
        device: &MetalDevice,
        name: &str,
    ) -> candle_core::Result<ComputePipeline> {
        let raw = device.metal_device();
        let id = raw.registry_id();
        {
            let pipelines = self
                .pipelines
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some((.., p)) = pipelines.iter().find(|(i, n, _)| *i == id && n == name) {
                return Ok(p.clone());
            }
        }
        let library = {
            let mut libraries = self
                .libraries
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match libraries.iter().find(|(i, _)| *i == id) {
                Some((_, l)) => l.clone(),
                None => {
                    let l = raw
                        .new_library_with_source(self.source, None)
                        .map_err(candle_core::Error::wrap)?;
                    libraries.push((id, l.clone()));
                    l
                }
            }
        };
        let function = library
            .get_function(name, None)
            .map_err(candle_core::Error::wrap)?;
        let pipeline = raw
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)?;
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !pipelines.iter().any(|(i, n, _)| *i == id && n == name) {
            pipelines.push((id, name.to_string(), pipeline.clone()));
        }
        Ok(pipeline)
    }
}
