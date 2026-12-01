# Implementation notes

The repository-level triage and remaining work queue are in [`REPOSITORY_ASSESSMENT.md`](REPOSITORY_ASSESSMENT.md). This file is limited to the implemented SpeedKit/ComfyUI integration boundary.

## Baseline graph

The source graph is `integration/workflows/i2v_v1_pika_flex.json`. The graph preserves the original first-frame input, prompt, Pika Flex LoRA, LCM sampler, manual sigma list, 6-step schedule, 124-frame output and audio path.

`integration/pika_flex_workflow.py` creates two explicit SpeedKit variants:

1. `apply_speedkit_sm120` removes node 121 (`PathchSageAttentionKJ`) and inserts `H3SpeedKitOptimize(attention_backend="dense_int8")` after the LoRA node.
2. `apply_speedkit_sm120_with_sage` retains node 121 and inserts `H3SpeedKitOptimize(attention_backend="sage")` after the LoRA node.

Both variants set `strict=true`. The 0.39 profile additionally sets `release_embeddings=false` so the upstream 0.39 model forward remains active.

## SpeedKit runtime changes

The copied SpeedKit tree is based on upstream commit `c96d05099ef67fd4594655c51180cc929f82bccc`. Local changes are limited to the explicit backend selection, strict evidence checks, the Sage adapter, and the ComfyUI 0.39 compatibility profile described below. The benchmark runner verifies the packaged source SHA256 before launching an app.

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

## Native INT8 ConvRot VAE arm

`apply_speedkit_native_int8_vae` first applies the existing SpeedKit dense graph
transform, then changes only the production video VAE loader to
`minimax_h3_video_vae_int8_convrot.safetensors`. It routes both the first-frame
I2V encoder and final video decoder through the same VAE and leaves the audio
VAE, LoRA, sampler and six-step schedule unchanged.

The checkpoint is downloaded to the existing Modal `h3-weights` volume with a
pinned Hugging Face revision and `snapshot_download`; it is not committed to
Git. CPU preflight checks the 36-block checkpoint layout. The in-graph
`H3VAEInt8Guard` then verifies the loaded ComfyUI model contains 36 decoder
blocks and all 144 QKV, attention-output, FFN-up and FFN-down linears as native
INT8 ConvRot tensors with group size 256 and FP32 per-output-row scales. A
failed guard aborts the request rather than allowing a dequantized or wrong
VAE to be labeled optimized.

The native INT8 arm with native output measured 15.709 s median at 704×704,
versus 17.311 s for the same-image native FP16 control. The complete stack
with ComfyStreamerH3 output measured 15.493 s and is the current fastest
measured configuration. Neither result establishes that the native VAE has
passed the final production quality gate. The measured output comparison and
Hivemind evidence are in
[`VAE_INT8_SPEEDKIT_AB_2026-12-01.md`](VAE_INT8_SPEEDKIT_AB_2026-12-01.md).

PyOpt INT8 was implemented as a separate comparison arm. It uses a direct
INT8 decoder loader configuration and a namespaced cache so it cannot reuse a
different VAE runtime. Its result was slower and visually farther from the
FP16 control on the compared seed, so it is not the selected path.

## ComfyStreamerH3 output integration

`apply_comfystreamer_output_stream` changes only the output boundary after the
selected dense/native-INT8 graph is built. It preserves the sampler, LoRA,
attention owner, I2V conditioning, audio VAE and video VAE references. The
adapter requires the upstream temporal decoder mode, Triton RGB24 packing,
pinned staging, H.264 NVENC and ComfyUI's file-backed `VideoFromFile` wrapper;
missing capabilities are hard failures before denoising.

The decoder returns only the final frame to ComfyUI after all temporal parts
have been handed to the bounded encoder queue. The complete 124-frame MP4 is
therefore streamed without retaining a full float32 NHWC result in the graph.
The report records frame count, pack calls, pinned peak bytes, codec, output
path and retention mode, and the Modal harness rejects incomplete or fallback
evidence.

The upstream side-thread audio overlap is intentionally disabled for ComfyUI
0.39. Its concurrent VAE load races ComfyUI's global model-cache bookkeeping
and produced an `IndexError` in `current_loaded_models`. Audio is decoded by
the ordinary `ComfyStreamerH3BenchmarkVAEDecodeAudio` node after the video
decode. This is explicit in `run_knobs.audio_overlap=false` and
`run_knobs.audio_execution=serial_comfyui_node`; it does not change the
requested video decode/Triton/NVENC optimization.

The first clean 5-warmup/5-measured run on RTX PRO 6000 SM120 measured
`15.492775 s` median versus `15.709350 s` for the same selected stack with the
native output boundary, a `0.216575 s` / `1.3786%` reduction. See the raw
result in [`results/`](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_comfystreamer_704x704.json)
and the detailed table in [`RESULTS.md`](RESULTS.md).

The selected output contract and direct `SaveVideo` comparison are recorded in
[`BEST_CONFIG.md`](BEST_CONFIG.md). The selected benchmark is a warm,
repeated-input result: ComfyUI caches conditioning across requests that reuse
the same first-frame image and prompt.

## Opt-in end-to-end profiler boundary

The isolated Modal benchmark worker installs
[`integration/nodes/pika_flex_streaming/profiler.py`](../integration/nodes/pika_flex_streaming/profiler.py)
only under `PIKA_PROFILE_WORKER=1`. The hooks wrap the pinned ComfyUI 0.39
prompt executor, node executor, text encoder, video VAE encoder and H3 model
forward. Each ordinary request checks one `extra_data` flag and runs without
a trace; exactly one `--profile-e2e` request collects CPU and CUDA activities
after five ordinary warmups. That option requires the selected dense/native
INT8/streaming graph and fails unless all required ranges and six transformer
forwards appear.

The runner copies the identical input bytes to a unique ComfyUI input filename
before the diagnostic request. This invalidates the conditioning node cache
while retaining warmed model weights and the original pixels. The full
Chrome trace and small summary are copied to the existing `h3-weights` Modal
Volume; the ordinary JSON result includes the labeled ranges and the stream
report. Background NVENC timing comes from ComfyStreamerH3 because it is
outside the PyTorch worker thread. See [`E2E_PROFILE_2026-12-02.md`](E2E_PROFILE_2026-12-02.md)
for the exact stage numbers, profiler overhead and trace retrieval command.

Tradeoff: these opt-in wrappers follow exact, pinned ComfyUI method
signatures. They are benchmark instrumentation, not part of the production
worker, and must be reviewed if the ComfyUI version changes.

## RowChunk and Rapid-H3 candidate integration

`integration/pika_flex_workflow.py` already contains the two requested
Sage-preserving graph transforms:

- `rowchunk_1024`, `rowchunk_2048`, and `rowchunk_4096` insert
  `H3Int8RowChunk` after the fixed Pika LoRA and before `BasicGuider`.
- `rapid_h3_sm120` inserts `RapidH3LinearQuant` with
  `mode=int8_rot`, `targets=qkv_proj,out_proj,fc1,fc2`, `fuse_block=true`,
  and `measure_every=0` after the same LoRA node.

Both preserve node 121 (`PathchSageAttentionKJ`), the fixed LoRA strength,
the LCM sampler, six transitions, and the manual sigma list. Rapid-H3's
custom attention node is not part of this candidate. The Rapid linears do not
technically need Sage, but this project's contract requires Sage to remain the
attention backend.

The explicit `rapid_h3_int8_attention_190_strict_ab` variant is the alternate
attention A/B. It uses the pinned Rapid-H3 `RapidH3Int8Attention` implementation
through the local `PikaFlexRapidH3Int8Attention` adapter. The adapter is a
registered ComfyUI node, not a module-global monkey patch: it rejects masks,
layouts, dtypes, and sequence shapes outside Rapid-H3's documented H3 kernel
contract, logs each successful custom INT8 attention dispatch, and never
delegates an unsupported call to Sage or SDPA. This arm is explicitly
non-production; the Sage-preserving variant remains the default.

The new `integration/modal_pika_flex_sage_candidates_benchmark.py` is the
runtime harness for these isolated variants. It clones RowChunk at
`269e9ef20a2c6d36c6fb93361c38df4140547ad9` and Rapid-H3 at
`b9c78763122a172d7efad51799c1ce10ca1af598` inside the Modal image, builds
against CUTLASS 4.5.0, sets `RAPIDH3_VAE_FAST=0`, and records source commits,
GPU/version preflight, graph hash, wall/ComfyUI timings, GPU snapshots, and
candidate-specific log evidence. It requires five warmups and five measured
runs. A RowChunk run must log a positive INT8 split count; a Rapid-H3 run must
log a positive `int8_rot: N linears patched` count. The custom-attention A/B
must additionally log positive `custom_int8_attention call` dispatch evidence.
Missing evidence or any candidate/Sage fallback line aborts the result.

The completed 576×1024 Rapid-H3 A/B recorded 250 patched `int8_rot` linears
with Sage and 3,000 strict custom-attention dispatches in the alternate arm.
The custom arm was 21.762 s median versus 22.666 s for the Sage-preserving
Rapid arm at that shape. This does not promote custom attention: it remains a
quality-gated A/B only, while Sage is the production contract. The first
custom run also exposed and fixed an import-order issue before inference; the
adapter now resolves ComfyUI v0.39's absolute-path-loaded Rapid-H3 package
explicitly, with source and adapter hashes checked at preflight.

These variants are not stackable with SpeedKit or with each other. They patch
the same DiT linear/fusion ownership boundary. VAE-only candidates such as
PyOpt can be considered later, after isolated DiT qualification.

RowChunk is the same kind of isolated alternative. Its optimization is
narrower than SpeedKit's: it splits selected INT8 TensorWise/ConvRot GEMM row
ranges so the kernel receives a more favorable row shape. That can overlap
SpeedKit's QKV/projection call sites, but it is not a second stage after
SpeedKit and must not be composed with it during qualification. The three
configured thresholds (`1024`, `2048`, `4096`) are separate candidate arms;
the runner requires nonzero split evidence instead of silently treating an
inactive patch as a successful test.

## Hard environment and compatibility-port procedure

The manifest's `qualification_requirements` is a hard gate for every future
benchmark: RTX PRO 6000/SM120, CUDA 13.0, PyTorch `2.12.0+cu130`, Triton 3.7,
ComfyUI 0.39.0 at the pinned commit, Comfy-Kitchen 0.2.36, SageAttention
2.2.0, and at least five warmups plus five measured runs. The SpeedKit runner
now rejects its retained v0.34 historical profile before starting a job.

If an upstream candidate works only on another ComfyUI version, first match
that upstream working environment and capture the exact node, forward,
patcher, attention, tensor-layout, and build contracts. Then diff those
surfaces against v0.39, implement an explicit minimal adapter/port, add
registration and runtime-hit checks, and qualify only the v0.39 path. A
downgrade, silent fallback, or mislabeled baseline execution is not an
acceptable compatibility fix.
