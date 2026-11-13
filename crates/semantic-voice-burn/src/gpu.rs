//! GPU device selection.

use burn::tensor::{Device, DeviceKind};

use crate::{Error, Result};

/// What the selected GPU is, from wgpu's adapter info.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub driver: String,
    pub driver_info: String,
    pub device_type: String,
}

/// The first integrated GPU on Vulkan, refusing software rasterizers (llvmpipe, lavapipe).
pub fn vulkan_integrated() -> Result<(Device, GpuInfo)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters: Vec<wgpu::AdapterInfo> =
        pollster_block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .iter()
            .map(wgpu::Adapter::get_info)
            .collect();
    for a in &adapters {
        tracing::info!(
            "vulkan adapter: {} ({:?}, {} {})",
            a.name,
            a.device_type,
            a.driver,
            a.driver_info
        );
    }
    let Some(info) = adapters
        .iter()
        .find(|a| a.device_type == wgpu::DeviceType::IntegratedGpu)
    else {
        return Err(Error::Config(format!(
            "no integrated Vulkan GPU (adapters: {:?})",
            adapters
                .iter()
                .map(|a| format!("{} {:?}", a.name, a.device_type))
                .collect::<Vec<_>>()
        )));
    };
    let info = GpuInfo {
        name: info.name.clone(),
        driver: info.driver.clone(),
        driver_info: info.driver_info.clone(),
        device_type: format!("{:?}", info.device_type),
    };
    let device = Device::vulkan(DeviceKind::IntegratedGpu(0));
    let identity = device
        .identity()
        .ok_or_else(|| Error::Config("the Vulkan device reports no identity".into()))?;
    let software = |s: &str| {
        let s = s.to_lowercase();
        s.contains("llvmpipe") || s.contains("lavapipe") || s.contains("softpipe")
    };
    if identity.physical.is_none()
        || software(&identity.name)
        || software(&info.name)
        || software(&info.driver)
    {
        return Err(Error::Config(format!(
            "refusing software adapter {} ({})",
            identity.name, info.driver
        )));
    }
    if identity.name != info.name {
        return Err(Error::Config(format!(
            "burn opened {} but the integrated adapter is {}",
            identity.name, info.name
        )));
    }
    Ok((device, info))
}

fn pollster_block_on<F: std::future::Future>(f: F) -> F::Output {
    use std::task::{Context, Poll, Wake, Waker};
    struct Noop;
    impl Wake for Noop {
        fn wake(self: std::sync::Arc<Self>) {}
    }
    let waker = Waker::from(std::sync::Arc::new(Noop));
    let mut cx = Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}
