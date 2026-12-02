# MiniMax H3 Pika Flex — Dense INT8

Production-oriented Dense SpeedKit inference for RTX PRO 6000 / SM120 using
CUDA 13 and ComfyUI 0.39.

## Changes from baseline

The optimized runners keep the existing prompt enhancement, workflow inputs,
Pika Flex LoRA, sampler, six-step schedule, transformer checkpoint, audio VAE,
frame count, and output behavior unchanged. They add the following runtime
changes:

- Do not use SageAttention in these runners. The SageAttention node is removed
  from the graph, and the optimized graph uses `H3SpeedKitOptimize` as its
  single attention/SpeedKit optimization node.
- Configure `H3SpeedKitOptimize` with strict `dense_int8` dispatch. Unsupported
  kernels or an unavailable dense INT8 path fail the run instead of silently
  falling back to another attention implementation.
- Use SpeedKit’s SM120 fused DiT kernels for the transformer linears and fused
  operations.
- Replace the FP16 video VAE with the native INT8 ConvRot video VAE.

The Pika Flex LoRA remains
`minimax/pika_h3_flex_fl2va_v1_bf16.safetensors` at strength `1.0`. No new
LoRA or prompt-processing code is required.

SpeedKit is supplied by this repository’s [`speedkit/`](speedkit/) directory.
The runner copies it into ComfyUI as the `ComfyUI-H3-SpeedKit` custom node at
`/opt/ComfyUI/custom_nodes/ComfyUI-H3-SpeedKit`; it does not clone the
upstream SpeedKit repository at runtime. The image then builds the kernels
from that custom node using [NVIDIA CUTLASS v4.5.0](https://github.com/NVIDIA/cutlass/tree/v4.5.0).

## Files to use

- [`integration/modal_pika_flex_dense_native_int8_inference.py`](integration/modal_pika_flex_dense_native_int8_inference.py)
  — optimized I2V inference.
- [`integration/modal_pika_flex_t2v_dense_native_int8_inference.py`](integration/modal_pika_flex_t2v_dense_native_int8_inference.py)
  — optimized T2V inference.

Both files are plain inference runners. They do not run benchmark loops.

## Additional requirements

- CUDA 13.0, ComfyUI 0.39.0, and Comfy-Kitchen 0.2.36.
- The required ComfyUI nodes used by the workflow, including KJNodes and
  VideoHelperSuite.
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
