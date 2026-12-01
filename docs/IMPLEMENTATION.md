# Implementation notes

The repository-level triage and remaining work queue are in [`REPOSITORY_ASSESSMENT.md`](REPOSITORY_ASSESSMENT.md). This file is limited to the implemented SpeedKit/ComfyUI integration boundary.

## Baseline graph

The source graph is `integration/workflows/i2v_v1_pika_flex.json`. The graph preserves the original first-frame input, prompt, Pika Flex LoRA, LCM sampler, manual sigma list, 6-step schedule, 124-frame output and audio path.

`integration/pika_flex_workflow.py` creates two explicit SpeedKit variants:

1. `apply_speedkit_sm120` removes node 121 (`PathchSageAttentionKJ`) and inserts `H3SpeedKitOptimize(attention_backend="dense_int8")` after the LoRA node.
2. `apply_speedkit_sm120_with_sage` retains node 121 and inserts `H3SpeedKitOptimize(attention_backend="sage")` after the LoRA node.

Both variants set `strict=true`. The 0.39 profile additionally sets `release_embeddings=false` so the upstream 0.39 model forward remains active.

## SpeedKit runtime changes

The copied SpeedKit tree is based on upstream commit `c96d050c4c553a9403f16bed72d0e3dbb2912d7b`. Local changes are limited to the explicit backend selection, strict evidence checks, the Sage adapter, and the ComfyUI 0.39 compatibility profile described below.

### Dense path

The existing native path remains the dense INT8 implementation: native QKV preparation, dense SM120 attention, ConvRot output projection, fused FC1 and FC2/gate epilogues. The model-local Comfy-Kitchen dense override is installed only for this explicit arm. A competing attention patch is rejected.

### Sage path

The native QKV kernel already produces BF16 Q/K/V before its dense-specific quantization. `h3_speedkit/ops/qkv.py` exposes that buffer with `return_bf16=True`. `h3_speedkit/runtime.py` then sends raw `[1, 56, tokens, 128]` tensors through ComfyUI's `optimized_attention_override`, which is the KJNodes SageAttention implementation. The fused SpeedKit work remains active around attention:

- RMS norm and modulation;
- QKV projection, Q/K normalization and RoPE preparation;
- SageAttention dispatch;
- ConvRot output projection;
- FC1 and FC2/gate epilogues.

The adapter validates the exact Sage output shape `[1, tokens, 7168]`. Missing Sage override, dense override layering, invalid shapes, or a changed output contract are hard failures.

### ComfyUI 0.39 boundary

The original SpeedKit release is qualified against ComfyUI commit `2504e68d4d9dedb514e172692f13436623f25aed`, whose H3 model source SHA is `26ae72f5834cc9038a38600cd12c72d28da785cdaacd578d5b042b58ad48b09b`.

ComfyUI 0.39.0 commit `b0b743566f65daafc423b4fea8a2fbda94b3384a` changes the H3 model source. It adds `ComfyAttention`, optional gate-compression fields, upstream allocation/mask handling, layout metadata and a different block wrapper signature. The old SpeedKit `vendor/model_forward.py` is intentionally not used for this source.

The compatibility manifest records the 0.39 model SHA `15f0395cf0dbe6e5c13fd859ff359eacc7761b4e15f60aa0038853985d0e599b` as experimental. The runtime accepts only this exact hash and requires `release_embeddings=false`; it does not silently accept arbitrary newer ComfyUI revisions.

The 0.39 benchmark passed strict per-block comparisons and complete 50-block hit reports. This is an experimental compatibility profile, not a blanket production claim for all ComfyUI 0.39 derivatives.

## Runtime evidence

Every successful SpeedKit request must show:

```text
qkv=50 attention=50 norm_quant=100 fc1=50 gate=100 last_block_window=1
```

The Modal harness aborts if the report is incomplete, if SpeedKit emits failure/fallback evidence, or if Sage mode emits Sage/PyTorch fallback evidence. It records the full graph timing from ComfyUI prompt submission until verified MP4 output, plus ComfyUI's internal execution interval.

No CUDA graph capture, torch.compile, TensorRT, Sol Attention, alternate LoRA, or offloading was included in these runs.
