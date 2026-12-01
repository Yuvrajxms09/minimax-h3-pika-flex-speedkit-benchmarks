# Next speedup opportunities after SpeedKit

**Status update, 2026-12-01:** The VAE A/B proposed below is complete. SpeedKit dense INT8 plus the matching Comfy-Org native INT8 ConvRot video VAE measured 15.709 s median against a 17.311 s FP16 control in the same Modal image. Native INT8 is the selected candidate for further optimization; see [the measured VAE A/B](VAE_INT8_SPEEDKIT_AB_2026-12-01.md). The 17.030 s result below is the earlier SpeedKit-only run from a separate image and is not the direct control for the VAE comparison.

Assessment date: 2026-12-01. This is an analysis of existing sources and results; no new GPU run was made.

## Fixed benchmark and target

The best measured full ComfyUI request is now **SpeedKit dense INT8 plus native INT8 ConvRot video VAE, 15.709 s median** at 704×704. Its same-image native FP16 VAE control is 17.311 s, a 9.25% direct reduction. The earlier CUDA 13 / ComfyUI 0.39 Sage baseline is 18.406 s; the earlier SpeedKit dense-only arm is 17.030 s. All used five warmups and five measured runs. [Native INT8 result](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_704x704.json), [VAE A/B](VAE_INT8_SPEEDKIT_AB_2026-12-01.md) and [full timing table](RESULTS.md). The Pika Flex LoRA at strength 1, six LCM forwards, 124 frames, no offload, no Sol and no sparse attention stay fixed. Sage remains the production default; dense INT8 attention and native INT8 VAE remain quality-gated candidates.

A further 5% reduction from 17.030 s is **16.179 s**; 10% is **15.327 s**. That means saving 0.852–1.703 s of the complete request. Component improvements cannot simply be added: a component occupying 10% of the request can save at most 10% E2E. Our result JSON records complete request and ComfyUI execution time, but does not separately attribute DiT, first-frame encode, video decode, audio decode and MP4 time. The estimates below are hypotheses, not Pika measurements.

## Existing RTX PRO 6000 breakdown

The [h3-megakernel README](../../optimization_repos/h3-megakernel/README.md) reports an RTX PRO 6000 with all models resident. For its 1344×768, 124-frame, eight-forward FastH3 V2 NVFP4 request: whole request 31.0 s, DiT 25.9 s (84%), video decoder 4.5 s (14%), text encoder 0.09 s, audio decoder 0.05 s. At 832×480: whole request 11.0 s, DiT 8.7 s, decoder 1.9 s. Its first request takes about four minutes due to VAE compilation. This identifies likely large stages on the same GPU, but its model, attention, weights, resolution, steps and runtime differ from our Pika graph.

Its [Milestone 2 profiler](../../optimization_repos/h3-megakernel/docs/milestones/m2.md) times one 1344×768 DiT block at 64.6 ms: attention 21.7 ms, seven NVFP4 GEMMs 22.7 ms, FP4 quantization 4.7 ms, QK norm/RoPE 3.1 ms. Sparse tile selection is part of that attention; none of these per-block values can be transplanted into our dense Pika path. Its 4.45 s video decoder used 7,250 kernels: INT8 GEMMs 1.74 s, norm/residual/dequant 0.70 s, SwiGLU 0.50 s, rotation 0.45 s, attention 0.41 s and row quantization 0.34 s. Launch gaps were only 15 ms. Its fused **INT8** decoder cut 4.45 → 2.61 s, and the whole request 30.89 → 29.03 s (about 6.0%); that is a different VAE and model. [Milestone 1](../../optimization_repos/h3-megakernel/docs/milestones/m1.md) reports an MLP substitution cutting 30.84 → 29.10 s, of which 1.71 s came from FlashInfer fused kernels and only 0.03 s from wrapping them in one launch. The transferable idea is reduced intermediate memory traffic and fused epilogues, not a generic one-launch speedup.

[Rapid-H3's profiler](../../optimization_repos/Rapid-H3/docs/kernels.md) and [SpeedKit's optimization catalog](../../optimization_repos/ComfyUI-H3-SpeedKit/docs/R85-OPTIMIZATION-CATALOG.md) give more operator-level ideas. Rapid-H3's different GB10 eight-step profile attributes roughly 56% of a denoising step to attention, 12% to pre-attention and 31% to post-attention work; it supports considering attention and linears, but is not our RTX PRO 6000 percentage breakdown. SpeedKit already covers major DiT fusions in our measured path: norm/modulation/quantization, QKV/RoPE, ConvRot projections, FC1, FC2/gate and dense attention. Another node implementing the same work is an alternative, not an additive speedup. The [GB300 eBPF repo](../../optimization_repos/minimax-h3-gb300-ebpf/README.md) provides stage timing and launch methodology; Grace/C2C and SGLang multi-GPU numbers do not transfer to a single SM120 ComfyUI request.

## Completed work and ownership

| Candidate | Status | Evidence |
| --- | --- | --- |
| SpeedKit dense INT8 | Measured at 704×704 | 17.030 s median before the native VAE A/B; dense attention remains an experimental backend. |
| SpeedKit dense INT8 + native INT8 ConvRot VAE | Measured at 704×704 | **15.709 s median; current best measured complete stack.** Direct FP16 VAE control: 17.311 s. Quality gate open. |
| SpeedKit dense INT8 + PyOpt INT8 decoder | Measured at 704×704 | 16.085 s median; slower than native INT8 and not selected. |
| SpeedKit + Sage | Measured at 704×704 | 18.151 s median; Sage preserved, 1.38% lower latency than Sage baseline. |
| Rapid-H3 linears + Sage | Measured at 576×1024 | 22.666 s median; 250 `int8_rot` linears patched. Different shape; cannot compare with 704×704 SpeedKit. |
| Rapid-H3 custom INT8 attention | Measured at 576×1024 | 21.762 s median; 3,000 calls, 3.99% faster than Rapid+Sage at the same shape; quality gate open. |
| RowChunk thresholds 1024/2048/4096 | Prepared, GPU sweep pending | No measured Pika gain. |

The RowChunk stacking decision is **done** for the current SpeedKit implementation. RowChunk and SpeedKit both patch overlapping QKV/projection/MLP INT8 linear dispatch; the graph validator rejects their combination. RowChunk changes row splitting and GEMM dispatch, whereas SpeedKit owns the whole fused DiT path. To use the idea with our 17.030 s arm, implement and test row splitting *inside SpeedKit's dispatcher* with one owner, no duplicate quantization, explicit split hits and output comparison. That is a new kernel integration, not enabling the existing RowChunk node alongside SpeedKit. The standalone RowChunk sweep remains useful to decide whether such a port merits effort. Its published GB10 two-stage improvement cannot be added to 17.030 s. [Integration notes](IMPLEMENTATION.md).

## Ranked remaining candidates for this path

1. **Native INT8 ConvRot VAE quality and stability.** This is the current best measured VAE path on top of SpeedKit dense INT8: 15.709 s versus 17.311 s for the same-image FP16 control. Run representative fixed-seed faces, motion, dark scenes, fine textures and audio; check black frames, temporal stability, audio synchronization and output files. The native 36-block guard passed, but one input is not production approval.

2. **Precision-preserving output path from SpeedKit.** [Catalog items 20–23](../../optimization_repos/ComfyUI-H3-SpeedKit/docs/R85-OPTIMIZATION-CATALOG.md) cover tile batching, final blend→RGB8, pinned GPU→CPU transfer and bounded CPU MP4 export. Our current graph still uses native `VAEDecode`, `CreateVideo` and `SaveVideo`; it has not exercised SpeedKit's optional INT8 VAE/RGB8/export nodes. An output-only adapter should accept the same FP16 decoded frames and preserve color, frame order, audio synchronization, file completion and errors. The reported 1.757→0.303 s frame-handoff improvement at 10 s was a historical cumulative result on another recipe; it is not our expected 5 s saving. Export overlap across requests improves throughput but does not automatically shorten one request. This is a plausible subsecond-to-~1 s avenue only if output time is material in our graph.

3. **Narrow changes inside SpeedKit's dense SM120 path.** Its [Kitchen V-quant follow-up](../../optimization_repos/ComfyUI-H3-SpeedKit/docs/KITCHEN-FOLLOWUP-20261001.zh-CN.md) measured 0.96% less time for a different eight-step sampler and explicitly says the effect is not additive to its complete fused path. Its [SGLang row-split study](../../optimization_repos/ComfyUI-H3-SpeedKit/docs/OMNI-ADDITIONAL-PRS-20261002.zh-CN.md) found a 15.44% gain for one GEMM but only an uncertain 0.50% full-sampler gain, with other shapes regressing. First check that the exact SpeedKit 704×704 call site is still unfused/eligible, Kitchen 0.2.36 actually contains the relevant kernel, and the dense attention and hit reports remain complete. These are potential small increments, not a supported standalone 5–10% forecast.

4. **Rapid-H3 custom dense attention inside SpeedKit, as a new A/B.** The isolated Rapid attention arm saved 0.905 s relative to Rapid+Sage at 576×1024. It does not establish any additive saving over SpeedKit dense at 704×704. A clean integration would select exactly one attention owner within SpeedKit, preserve Q/K/V layout, masks and quantization semantics, and verify 50 block hits with no fallback. INT8 attention output can differ; fixed-seed visual and temporal comparison is required. Rapid fused linears overlap even more of SpeedKit and should not be stacked as a node.

5. **FP16 decoder fusion inspired by `h3-megakernel`.** The 41% decoder-stage result is the strongest same-GPU architectural clue, but its kernels consume a different INT8 lightweight VAE. A quality-preserving Pika port would need FP16 kernels or an exact-weight adaptation. Try PyOpt FP16 first; then use the megakernel memory-traffic analysis to identify a specific missing FP16 fusion. A full DiT megakernel would replace the runtime and currently relies on NVFP4 weights, sparse attention and eight-step scheduling, so it is not an incremental change to the 17.030 s arm.

## Lower priority and exclusions

| Source | Disposition |
| --- | --- |
| `ComfyUI-H3VAE_TRT` | FP16 VAE A/B after actual encoder+decoder ONNX/engine builds on SM120. Existing same-tile study favored PyOpt; no automatic TRT win. |
| PyOpt fixed-shape CUDA graph | Decoder-tile-only capture after PyOpt works. It does not capture the six DiT forwards; shape changes require new compilation/capture. |
| FlashAttention | Dense A/B only; existing Rapid-H3 H3 evidence did not establish a win over optimized INT8 attention. |
| `native-video-inference`, `vidinfer`, `Miroxen`, `H3-omni`, `mmh3`, `minimax-deploy`, `h3-spark.c` | Scheduling and stage references. A full port must reproduce Pika I2V conditioning, fixed LoRA, six sigmas, video/audio VAE and MP4 behavior. |
| GB300 eBPF | Measurement discipline only; no SM120 performance estimate or drop-in GPU kernel. |
| RowChunk and Rapid linears as standalone nodes | Alternatives, not additive to the current SpeedKit node. |
| Sol, sparse/approximate attention, alternate LoRA, FastH3/Larry/Turbo recipes | Excluded by the fixed contract. |

## Acceptance sequence

Use 15.709 s as the current 704×704 best-stack reference, and use 17.311 s as the direct same-image FP16 VAE control. The next work is native INT8 quality/stability qualification, then a precision-preserving output path or a single-owner native VAE fusion. Existing profiler reports are sufficient to rank the work; no new profiling is required for that decision. Every qualification uses the pinned RTX PRO 6000, CUDA 13, ComfyUI 0.39 stack, five warmups and five measured complete requests, verified MP4/audio, fixed input/seed protocol, kernel hits and explicit failure logs. The 576×1024 Rapid results remain a separate shape stratum. Any attention arithmetic or VAE precision change requires fixed-seed visual, temporal and audio quality comparison before production use.
