# MiniMax H3 Pika Flex — Dense INT8

Production-oriented Dense SpeedKit inference for RTX PRO 6000 / SM120 using
CUDA 13 and ComfyUI 0.39.

## Changes from baseline

The optimized runners keep the existing prompt enhancement, workflow inputs,
Pika Flex LoRA, sampler, six-step schedule, transformer checkpoint, audio VAE,
frame count, and output behavior unchanged. They add the following runtime
changes:

- Remove the SageAttention node and use SpeedKit’s dense INT8 attention path.
- Add `H3SpeedKitOptimize` with strict Dense INT8 dispatch and SM120 fused DiT
  kernels.
- Replace the FP16 video VAE with the native INT8 ConvRot video VAE.

The Pika Flex LoRA remains
`minimax/pika_h3_flex_fl2va_v1_bf16.safetensors` at strength `1.0`. No new
LoRA or prompt-processing code is required.

## Files to use

- [`integration/modal_pika_flex_dense_native_int8_inference.py`](integration/modal_pika_flex_dense_native_int8_inference.py)
  — optimized I2V inference.
- [`integration/modal_pika_flex_t2v_dense_native_int8_inference.py`](integration/modal_pika_flex_t2v_dense_native_int8_inference.py)
  — optimized T2V inference.

Both files are plain inference runners. They do not run benchmark loops.

## Additional requirements

- SpeedKit’s `speedkit/` package and kernels installed as the
  `ComfyUI-H3-SpeedKit` custom node.
- `minimax_h3_video_vae_int8_convrot.safetensors` in the model volume.

## Measured speedup

Complete prompt-to-MP4 timings for requested 5-second videos at 704×704 on
CUDA 13 / ComfyUI 0.39 / RTX PRO 6000:

| Workflow | Baseline | Dense INT8 | Improvement |
| --- | ---: | ---: | ---: |
| I2V, 704×704 | 18.405748 s | **15.709350 s** | **17.16% faster** |
| T2V, 704×704 | 17.258053 s | **15.234889 s** | **13.28% faster** |

## Commands

```bash
modal run integration/modal_pika_flex_dense_native_int8_inference.py \
  --first-frame-path /path/to/input.webp
```

```bash
modal run integration/modal_pika_flex_t2v_dense_native_int8_inference.py
```
