# MiniMax H3 Pika Flex — Dense INT8

Production-oriented Dense SpeedKit inference for RTX PRO 6000 / SM120 using
CUDA 13 and ComfyUI 0.39.

## Files to use

- [`integration/modal_pika_flex_dense_native_int8_inference.py`](integration/modal_pika_flex_dense_native_int8_inference.py)
  — one-shot I2V inference.
- [`integration/modal_pika_flex_t2v_dense_native_int8_inference.py`](integration/modal_pika_flex_t2v_dense_native_int8_inference.py)
  — one-shot T2V inference.
- [`integration/modal_pika_flex_t2v_dense_native_int8.py`](integration/modal_pika_flex_t2v_dense_native_int8.py)
  — T2V benchmark runner.

The runners use the source workflows and graph adapter in:

- [`integration/workflows/i2v_v1_pika_flex.json`](integration/workflows/i2v_v1_pika_flex.json)
- [`integration/workflows/t2v_v1_pika_flex.json`](integration/workflows/t2v_v1_pika_flex.json)
- [`integration/pika_flex_workflow.py`](integration/pika_flex_workflow.py)

## Changes from baseline

The optimized graph:

- Removes the SageAttention node.
- Adds `H3SpeedKitOptimize` with strict Dense INT8 dispatch.
- Uses SpeedKit’s SM120 fused DiT kernels.
- Loads `minimax_h3_video_vae_int8_convrot.safetensors` instead of the FP16
  video VAE.

The Pika Flex LoRA, LoRA strength `1.0`, six-step LCM schedule, transformer
checkpoint, audio VAE, frame count, and output behavior remain unchanged.

SpeedKit’s `speedkit/` directory is copied into the image as the
`ComfyUI-H3-SpeedKit` custom node. The native INT8 VAE is read from the
existing `h3-weights` Modal Volume.

## Measured speedup

Complete prompt-to-MP4 timings on CUDA 13 / ComfyUI 0.39 / RTX PRO 6000:

| Workflow | Baseline | Dense INT8 | Improvement |
| --- | ---: | ---: | ---: |
| I2V, 704×704 | 18.405748 s | **15.709350 s** | **17.16% faster** |
| T2V, 704×704 | 17.258053 s | **15.234889 s** | **13.28% faster** |
| T2V, 1024×1024 | 43.496960 s | **38.286908 s** | **13.61% faster** |

The expected end-to-end improvement is approximately **10–15%**, depending on
workflow and resolution.

## Commands

```bash
modal run integration/modal_pika_flex_dense_native_int8_inference.py \
  --first-frame-path /path/to/input.webp
```

```bash
modal run integration/modal_pika_flex_t2v_dense_native_int8_inference.py
```

```bash
modal run integration/modal_pika_flex_t2v_dense_native_int8.py \
  --width 704 --height 704 \
  --warmup-runs 5 --measured-runs 10
```
