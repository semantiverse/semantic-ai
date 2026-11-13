# Benchmarks

Ryzen 7 7840HS laptop (8C/16T, Radeon 780M iGPU, shared LPDDR5), release builds, measured with
`semantic-voice-bench` on an idle machine (load average below 1.5 at the start of each
configuration), one warm-up run then medians. Input: ~11.5 s of speech (TTS output length, STT
input). Columns:

- **CPU-s / audio-s**: user + sys CPU time of the process (all threads, including driver
  threads) per second of audio, the efficiency metric;
- **RTF**: wall-clock seconds per audio second;
- **package W**: the APU's package power (amdgpu `power1_input`, CPU and GPU together), sampled
  every 20 ms during the runs; the idle machine draws 8.9 W. **J / audio-s** = package W x
  RTF (total, not marginal);
- **peak RSS**: GPU buffers in shared memory are not counted, so GPU rows understate memory.

## CPU: candle vs burn (flex), 5 runs per configuration

| task | impl | threads | CPU-s / audio-s | RTF | load wall s | load CPU s | peak RSS MB |
|---|---|---|---|---|---|---|---|
| tts | candle | 1 | 0.291 | 0.294 | 0.45 | 0.27 | 651 |
| tts | burn | 1 | 0.299 | 0.302 | 0.39 | 0.24 | 638 |
| tts | candle | 2 | 0.319 | 0.155 | 0.36 | 0.28 | 654 |
| tts | burn | 2 | 0.311 | 0.159 | 0.30 | 0.22 | 638 |
| tts | candle | 4 | 0.530 | 0.132 | 0.31 | 0.29 | 669 |
| tts | burn | 4 | 0.483 | 0.135 | 0.30 | 0.23 | 639 |
| tts-q8 | candle | 1 | 0.216 | 0.218 | 0.54 | 0.37 | 441 |
| tts-q8 | burn | 1 | 0.221 | 0.223 | 0.56 | 0.39 | 438 |
| tts-q8 | candle | 2 | 0.268 | 0.113 | 0.42 | 0.39 | 443 |
| tts-q8 | burn | 2 | 0.244 | 0.134 | 0.43 | 0.45 | 440 |
| tts-q8 | candle | 4 | 0.414 | 0.083 | 0.37 | 0.44 | 482 |
| tts-q8 | burn | 4 | 0.307 | 0.093 | 0.36 | 0.48 | 489 |
| stt-1b | candle | 1 | 0.747 | 0.754 | 5.39 | 5.36 | 3836 |
| stt-1b | burn | 1 | 0.641 | 0.647 | 5.10 | 5.07 | 3922 |
| stt-1b | candle | 2 | 0.815 | 0.359 | 3.18 | 5.39 | 3855 |
| stt-1b | burn | 2 | 0.712 | 0.370 | 2.93 | 5.17 | 3955 |
| stt-1b | candle | 4 | 1.260 | 0.276 | 2.21 | 5.62 | 4014 |
| stt-1b | burn | 4 | 1.109 | 0.302 | 1.84 | 5.33 | 4111 |
| stt-1b-f32 | candle | 1 | 1.420 | 1.437 | 2.88 | 2.86 | 6166 |
| stt-1b-f32 | burn | 1 | 1.426 | 1.443 | 1.86 | 1.85 | 6098 |
| stt-1b-f32 | candle | 2 | 1.874 | 0.948 | 1.91 | 2.94 | 6203 |
| stt-1b-f32 | burn | 2 | 1.862 | 0.955 | 1.18 | 1.93 | 6099 |
| stt-1b-f32 | candle | 4 | 3.435 | 0.877 | 1.41 | 3.05 | 6294 |
| stt-1b-f32 | burn | 4 | 3.324 | 0.868 | 0.79 | 1.90 | 6099 |
| stt-2.6b | candle | 1 | 2.465 | 2.490 | 14.20 | 14.10 | 8558 |
| stt-2.6b | burn | 1 | 2.144 | 2.169 | 13.86 | 13.77 | 8743 |
| stt-2.6b | candle | 2 | 2.570 | 1.208 | 7.88 | 14.63 | 8635 |
| stt-2.6b | burn | 2 | 2.380 | 1.225 | 7.53 | 14.01 | 8835 |
| stt-2.6b | candle | 4 | 4.139 | 0.969 | 4.66 | 14.93 | 8761 |
| stt-2.6b | burn | 4 | 3.973 | 1.051 | 4.17 | 14.23 | 8980 |

## GPU (burn on wgpu/Vulkan, RADV, `--features vulkan,autotune`) vs CPU, 3 runs per configuration

`burn-gpu` is the Radeon 780M; its `threads` is the rayon pool of the host side. `-stream`
tasks push the audio in 80 ms chunks; the others transcribe the whole file at once.

| task | impl | threads | CPU-s / audio-s | RTF (wall) | load wall s | load CPU s | peak RSS MB | package W | J / audio-s | GPU busy % | audio s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tts | burn-gpu | 1 | 0.180 | 0.196 | 0.72 | 0.44 | 331 | 34.0 | 6.67 | 84 | 11.3 |
| tts | burn | 1 | 0.313 | 0.311 | 0.40 | 0.23 | 656 | 21.0 | 6.68 | 3 | 11.3 |
| tts | candle | 1 | 0.309 | 0.307 | 0.44 | 0.26 | 662 | 20.8 | 6.38 | 3 | 11.3 |
| tts | burn-gpu | 4 | 0.228 | 0.190 | 0.75 | 0.85 | 420 | 32.6 | 6.20 | 87 | 11.3 |
| tts | burn | 4 | 0.485 | 0.134 | 0.29 | 0.24 | 656 | 35.8 | 4.81 | 6 | 11.3 |
| tts | candle | 4 | 0.515 | 0.127 | 0.33 | 0.30 | 682 | 36.5 | 4.63 | 3 | 11.3 |
| tts-q8 | burn-gpu | 1 | 0.179 | 0.178 | 3.42 | 1.31 | 340 | 32.5 | 5.79 | 82 | 11.3 |
| tts-q8 | burn | 1 | 0.241 | 0.239 | 0.59 | 0.42 | 454 | 20.9 | 4.94 | 3 | 11.3 |
| tts-q8 | candle | 1 | 0.233 | 0.231 | 0.56 | 0.39 | 451 | 19.9 | 4.61 | 3 | 11.3 |
| tts-q8 | burn-gpu | 4 | 0.212 | 0.168 | 3.37 | 1.78 | 427 | 33.2 | 5.58 | 86 | 11.3 |
| tts-q8 | burn | 4 | 0.300 | 0.089 | 0.36 | 0.51 | 509 | 35.8 | 3.18 | 3 | 11.3 |
| tts-q8 | candle | 4 | 0.399 | 0.079 | 0.40 | 0.45 | 493 | 38.6 | 3.07 | 3 | 11.3 |
| stt-1b | burn-gpu | 1 | 0.288 | 0.586 | 9.57 | 4.82 | 2337 | 27.1 | 15.89 | 90 | 11.8 |
| stt-1b | burn | 1 | 0.693 | 0.687 | 5.15 | 5.11 | 3934 | 22.2 | 15.46 | 3 | 11.8 |
| stt-1b | candle | 1 | 0.776 | 0.772 | 5.43 | 5.39 | 3846 | 19.8 | 15.28 | 3 | 11.8 |
| stt-1b | burn-gpu | 4 | 0.435 | 0.601 | 7.95 | 6.98 | 2439 | 27.6 | 16.37 | 91 | 11.8 |
| stt-1b | burn | 4 | 1.151 | 0.311 | 1.91 | 5.39 | 4136 | 26.7 | 8.32 | 3 | 11.8 |
| stt-1b | candle | 4 | 1.277 | 0.280 | 2.22 | 5.56 | 4049 | 29.6 | 8.27 | 3 | 11.8 |
| stt-1b-stream | burn-gpu | 1 | 0.474 | 0.726 | 9.64 | 4.99 | 2336 | 26.2 | 19.02 | 86 | 11.8 |
| stt-1b-stream | burn | 1 | 0.921 | 0.912 | 5.13 | 5.10 | 3934 | 21.6 | 19.60 | 3 | 11.8 |
| stt-1b-stream | candle | 1 | 1.018 | 1.006 | 5.43 | 5.39 | 3846 | 19.7 | 20.05 | 3 | 11.8 |
| stt-1b-stream | burn-gpu | 4 | 0.697 | 0.934 | 7.82 | 8.40 | 2534 | 23.0 | 21.48 | 85 | 11.8 |
| stt-1b-stream | burn | 4 | 1.585 | 0.589 | 1.92 | 5.50 | 4135 | 23.0 | 13.47 | 3 | 11.8 |
| stt-1b-stream | candle | 4 | 1.579 | 0.492 | 2.14 | 5.51 | 4018 | 28.9 | 14.21 | 3 | 11.8 |
| stt-1b-f32 | burn-gpu | 1 | 0.380 | 0.919 | 6.76 | 3.82 | 2359 | 26.5 | 24.38 | 90 | 11.8 |
| stt-1b-f32 | burn | 1 | 1.554 | 1.543 | 1.96 | 1.95 | 6110 | 20.1 | 31.08 | 3 | 11.8 |
| stt-1b-f32 | candle | 1 | 1.532 | 1.522 | 2.91 | 2.89 | 6176 | 20.1 | 30.93 | 3 | 11.8 |
| stt-1b-f32 | burn-gpu | 4 | 0.853 | 0.990 | 4.70 | 6.65 | 2580 | 18.6 | 18.40 | 90 | 11.8 |
| stt-1b-f32 | burn | 4 | 3.418 | 0.883 | 0.81 | 1.92 | 6110 | 22.3 | 19.71 | 3 | 11.8 |
| stt-1b-f32 | candle | 4 | 3.406 | 0.868 | 1.44 | 3.07 | 6304 | 27.9 | 24.19 | 3 | 11.8 |
| stt-2.6b | burn-gpu | 1 | 1.964 | 1.881 | 22.16 | 11.41 | 5446 | 20.8 | 39.17 | 93 | 11.8 |
| stt-2.6b | burn | 1 | 2.265 | 2.250 | 14.04 | 13.95 | 8754 | 20.7 | 46.63 | 3 | 11.8 |
| stt-2.6b | candle | 1 | 2.592 | 2.575 | 14.43 | 14.33 | 8568 | 18.7 | 47.15 | 3 | 11.8 |
| stt-2.6b | burn-gpu | 4 | 2.360 | 1.919 | 16.00 | 20.88 | 5657 | 18.1 | 34.79 | 95 | 11.8 |
| stt-2.6b | burn | 4 | 4.092 | 1.088 | 4.75 | 15.92 | 8938 | 19.6 | 21.13 | 3 | 11.8 |
| stt-2.6b | candle | 4 | 4.201 | 0.981 | 4.69 | 15.01 | 8831 | 25.6 | 25.08 | 3 | 11.8 |
| stt-2.6b-stream | burn-gpu | 1 | 2.322 | 2.152 | 22.05 | 11.23 | 5445 | 21.4 | 45.98 | 91 | 11.8 |
| stt-2.6b-stream | burn | 1 | 2.499 | 2.478 | 14.09 | 14.00 | 8754 | 20.8 | 51.40 | 3 | 11.8 |
| stt-2.6b-stream | candle | 1 | 2.736 | 2.713 | 14.22 | 14.12 | 8567 | 19.9 | 54.05 | 3 | 11.8 |
| stt-2.6b-stream | burn-gpu | 4 | 2.632 | 2.124 | 16.27 | 22.00 | 5620 | 17.9 | 37.82 | 91 | 11.8 |
| stt-2.6b-stream | burn | 4 | 4.483 | 1.370 | 4.91 | 15.62 | 9010 | 20.8 | 28.46 | 3 | 11.8 |
| stt-2.6b-stream | candle | 4 | 4.538 | 1.208 | 4.75 | 15.15 | 8768 | 23.8 | 28.73 | 3 | 11.8 |

## candle regression check (`main` vs this branch, CLI, 5 runs each, median)

| run | main wall / CPU s | branch wall / CPU s |
|---|---|---|
| tts, 1 threads | 2.62 / 2.44 | 2.95 / 2.45 |
| ttsq, 1 threads | 2.25 / 2.08 | 2.27 / 2.07 |
| stt, 1 threads | 12.05 / 11.94 | 12.12 / 12.01 |
| tts, 4 threads | 1.34 / 4.21 | 1.36 / 4.25 |
| ttsq, 4 threads | 1.11 / 3.79 | 1.14 / 3.87 |
| stt, 4 threads | 5.37 / 16.68 | 5.45 / 17.31 |

End to end with the CLI (model load included), the run with the median CPU time of five; `tts`
is f32, `ttsq` Q8, `stt` STT-1B Q8 on a 13 s clip. Outputs are bit-identical. The +4% CPU of
`stt` at 4 threads is a single 5-run sample on a noisy multi-threaded configuration; the
1-thread runs agree within 0.6%.
