# Pika Flex Colab artifacts

These files are notebook-cell artifacts for the existing `minimax_new_v4.ipynb`
workflow. They are not benchmark harnesses and do not change prompt authoring,
image staging, polling, or MP4 download behavior.

## Files

| File | Purpose |
| --- | --- |
| `pika_flex_i2v_inference.py` | Unmodified production-like I2V cell copied from the notebook. |
| `pika_flex_t2v_inference.py` | Unmodified production-like T2V cell copied from the notebook. |
| `pika_flex_i2v_inference_optimized.py` | I2V cell with explicit SpeedKit/native-INT8-VAE graph wiring. |
| `pika_flex_t2v_inference_optimized.py` | T2V cell with explicit SpeedKit/native-INT8-VAE graph wiring. |
| `pika_flex_colab_optimized_setup.py` | Paste-ready top-level setup cell for the extra dependencies, kernels, custom nodes and native INT8 VAE. |

The original and optimized inference cells are kept separately so the original
workflow remains an exact control. The optimized cells select one explicit
backend through `PIKA_FLEX_ATTENTION_BACKEND`:

```python
import os
os.environ["PIKA_FLEX_ATTENTION_BACKEND"] = "sage"       # production backend
# os.environ["PIKA_FLEX_ATTENTION_BACKEND"] = "dense_int8"  # measured A/B arm
```

Dense and Sage are mutually exclusive graph arms. The dense arm removes the
competing Sage node; the Sage arm keeps SageAttention and applies SpeedKit's
surrounding fused kernels. They must not be stacked or selected by changing a
global attention patch after graph construction.

## Required notebook order

1. Run the notebook's base setup with `/content/ComfyUI`, CUDA 13.0 / PyTorch
   `2.12.0+cu130`, and the pinned ComfyUI 0.39 commit.
2. Run the existing cells that install KJNodes, the base H3 model/text/audio
   assets, the FP16 video VAE, the Pika Flex LoRA and SageAttention 2.2.0.
3. Paste and run `pika_flex_colab_optimized_setup.py` before starting ComfyUI.
   It verifies the base assets, installs Comfy-Kitchen 0.2.36/Triton 3.7/PyAV,
   downloads only `minimax_h3_video_vae_int8_convrot.safetensors` with
   `snapshot_download`, clones the pinned private integration repository,
   builds CUTLASS v4.5 SM120 kernels, and links `H3SpeedKitOptimize` plus
   `H3VAEInt8Guard` into `custom_nodes`.
4. Restart ComfyUI so the new nodes and compiled libraries are registered.
5. Paste one optimized inference cell and submit the graph. The setup cell
   does not start ComfyUI or submit inference.

The setup cell deliberately hard-fails on CUDA 12.1, a non-SM120 GPU, the
wrong ComfyUI commit, missing Sage/KJNodes, missing secrets or a wrong native
VAE file. It does not silently upgrade an already-loaded Torch/Sage runtime.
Keep `HF_TOKEN` and `GITHUB_TOKEN` in Colab Secrets; neither is written to the
repository or command output.

## Fixed contract

Both optimized cells preserve the fixed Pika Flex LoRA at strength `1.0`, the
LCM sampler, six forwards, the seven-value sigma schedule, audio VAE and the
workflow's I2V/T2V semantics. No Sol attention, sparse attention, alternate
LoRA or alternate step count is included.

The optimized I2V cell currently has a fixed first-frame I2V graph contract;
the original copied runner supports both I2V and L2V. Do not use the
optimized I2V cell for L2V until its graph transform is explicitly ported and
tested for the `last_frame` branch.

Colab timings must be reported separately from the Modal qualification numbers.
The setup and inference cells have not been runtime-validated in a fresh
Colab session; after installation, verify `/object_info` contains
`H3SpeedKitOptimize` and `H3VAEInt8Guard` before queueing a request.
