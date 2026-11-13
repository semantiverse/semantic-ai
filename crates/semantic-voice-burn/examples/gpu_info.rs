//! Prints the selected Vulkan GPU: `cargo run --release -p semantic-voice-burn --features vulkan --example gpu_info`.
fn main() {
    let (device, info) = semantic_voice_burn::gpu::vulkan_integrated().expect("integrated GPU");
    println!("{info:?}");
    let x = burn::tensor::Tensor::<2>::ones([2, 2], &device);
    println!("{}", (x.clone().matmul(x)).into_data());
}
