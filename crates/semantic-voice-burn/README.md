# semantic-voice-burn

Kyutai Pocket TTS and Kyutai STT on [burn](https://burn.dev) 0.22, an alternative to the candle
implementation in [`semantic-voice-local`](../semantic-voice-local), for evaluation. Same API
(`tts::Tts`, `stt::Stt`, streams, voices, events); the pure-Rust parts (tokenizer, audio, configs,
text rules, the text side of STT, and the CPU kernels) are shared through
[`semantic-voice-core`](../semantic-voice-core).

- **Backend**: burn's `flex` CPU backend (pure Rust, eager). burn 0.22's `Tensor` has no backend
  type parameter: the `Device` picks the backend at run time, so the model code runs on any burn
  backend unchanged (`Device::wgpu(..)` once the `wgpu` feature is enabled).
- **Kernels**: on flex, the single-row streaming operations (f32 and 8-bit matvec, attention over
  the KV cache, RoPE, norms, activations, im2col and overlap-add) take the same kernels as the
  candle crate, through primitive access (`Tensor::try_into_primitive::<Flex>`). Every other
  device takes generic burn operations.
- **8-bit weights**: quantized to burn's per-block Q8S (blocks of 32, scales in f16, as `Q8_0`)
  and kept as burn quantized tensors. flex's own quantized matmul dequantizes the whole weight
  to f32 first; on flex the int8 kernel reads the quantized tensor in place instead.

Not ported: saving voices (`Voice::save`). Voice cloning from audio is ported but untested (it
needs the gated weights). GPU devices are not tested.

```sh
cargo test --release -p semantic-voice-burn --test candle_parity -- --ignored   # vs candle
cargo run --release -p semantic-voice-bench -- --tasks tts,tts-q8,stt-1b --threads 1,2,4
```
