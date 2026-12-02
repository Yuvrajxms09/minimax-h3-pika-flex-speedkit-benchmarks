# Pika Flex optimization status

Status: 2026-12-02. This is the handoff document for the fixed MiniMax H3 Pika Flex I2V workflow.

For a fresh chat, start with the [single-file handoff](HANDOFF.md). This file
keeps the detailed tried/rejected candidate ledger.

## Selected best measured configuration

The best measured configuration is:

```text
SpeedKit dense INT8 DiT path
+ ComfyUI native 36-block INT8 ConvRot video VAE
+ FP32 audio VAE
+ fixed Pika Flex LoRA
+ ComfyStreamerH3 temporal decode, Triton RGB24 packing, pinned staging and NVENC output
```

The native INT8 ConvRot VAE is applied after the SpeedKit graph transform. It is used for both the first-frame I2V encode and final video decode. The audio VAE, LoRA, sampler, sigmas and frame count remain unchanged.

The selected stack's ComfyStreamerH3 output-boundary qualification measured
**15.493 s median** at 704×704 after five warmups and five measured requests,
versus **15.709 s** with the native `SaveVideo` boundary. It uses temporal
decoder-part streaming, Triton RGB24 packing, pinned staging and H.264 NVENC.
The output report proved 124 frames, file-backed publication and no fallback.
The optional upstream audio side-thread is disabled explicitly on ComfyUI 0.39
because it races the global model cache; audio remains on the serial ComfyUI
node.

The [best-configuration record](BEST_CONFIG.md) contains the exact source and
weight revisions, graph hash, six sigmas, five paired-seed timing arrays,
runtime evidence, reproduction command and measurement limitations.

This is the best measured candidate, not yet the unconditional production default. The measured arm uses SpeedKit dense INT8 attention, while the production attention contract remains SageAttention. Native INT8 video VAE still needs broader visual, temporal and audio qualification before replacing the FP16 VAE in production.

The [PyTorch end-to-end profile](E2E_PROFILE_2026-12-02.md) of this exact
candidate recorded six transformer forwards (11.386 s CUDA range total),
temporal VAE decode and stream handoff (2.678 s), text encoding (0.718 s),
first-frame VAE encode (0.126 s), audio VAE decode (0.112 s), and an
overlapping streaming encoder session (2.932 s, including producer wait).
The session value is not isolated NVENC compute time. The profile forced the
same image bytes through fresh conditioning;
its instrumented wall time is not comparable to the unprofiled median.

The fastest Sage-preserving measured stack is **SpeedKit fused kernels +
SageAttention + native INT8 ConvRot video VAE**, at **16.590 s median**.
It is the fastest measured configuration that preserves the production Sage
attention contract. It is **1.816 s / 9.87% lower latency** than the
18.406 s Sage baseline, equivalent to a **10.95% speedup by ratio**. This
runtime result is separate from the first-ranked dense-attention result; it
does not silently replace Sage with dense INT8 attention.

## Retained top three

The retained ranking is based on complete-request medians and intentionally
excludes the rejected PyOpt INT8 VAE arm:

1. **SpeedKit dense INT8 + native INT8 ConvRot VAE + ComfyStreamerH3 —
   15.492775 s.**
2. **SpeedKit dense INT8 + native INT8 ConvRot VAE + native `SaveVideo` —
   15.709350 s.**
3. **SpeedKit fused kernels + SageAttention + native INT8 ConvRot VAE —
   16.589912 s.** This is the fastest retained Sage-preserving candidate.

PyOpt INT8 measured **16.084645 s**, but it is not rank 3: it was rejected by
the operator because its compared output had materially worse agreement with
the FP16 control. Keep its raw evidence only in the rejected-experiment
history; do not propose it for production or further optimization.

## Fixed contract

Every valid comparison uses the following settings:

| Surface | Value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB, SM120 |
| CUDA | 13.0 |
| PyTorch | 2.12.0+cu130 |
| Triton | 3.7.0 |
| ComfyUI | 0.39.0, commit `b0b743566f65daafc423b4fea8a2fbda94b3384a` |
| Comfy-Kitchen | 0.2.36 |
| Attention default | SageAttention |
| Selected benchmark attention | SpeedKit dense INT8, experimental A/B |
| Diffusion model | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| Video VAE in selected arm | `minimax_h3_video_vae_int8_convrot.safetensors` |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` |
| LoRA | `minimax_h3_flex_fl2va_v1_bf16.safetensors`, strength 1.0 |
| Sampler | LCM |
| Denoising | Six forwards, fixed seven-value sigma schedule |
| Benchmark canvas | 704×704 |
| Output | 124 frames at 24 FPS, five-second fixture |
| Offload | No intentional model/CPU offloading |
| Forbidden paths | Sol Attention, sparse/approximate attention, alternate LoRAs and alternate step recipes |

The fixed Pika Flex LoRA is part of the workload definition. A result using a Turbo, Larry, FastH3, four-step or eight-step LoRA is not comparable to this workflow.

## Measured timing evidence

All rows below are complete request wall times after five warmups, with five measured requests. The later VAE A/B rows were run in the same isolated Modal image and use the same input, seed sequence and SpeedKit source. The older rows are retained because they establish the original attention comparison.

| Configuration | Median measured wall time | Comparison |
| --- | ---: | --- |
| ComfyUI 0.39 Sage baseline, native FP16 VAE | 18.406 s | Original production-like reference |
| SpeedKit dense INT8, native FP16 VAE | 17.030 s | 7.47% faster than Sage baseline; earlier image build |
| SpeedKit fused path + SageAttention, native FP16 VAE | 18.151 s | 1.38% faster than Sage baseline |
| Same-image control: SpeedKit dense INT8 + native FP16 VAE | 17.311 s | Direct control for the VAE A/B |
| **Selected: SpeedKit dense INT8 + native INT8 ConvRot VAE** | **15.709 s** | **9.25% faster than the same-image FP16 control** |
| **Selected stack + ComfyStreamerH3 output** | **15.493 s** | **1.38% faster than the 15.709 s native-output reference** |
| SpeedKit dense INT8 + PyOpt INT8 decoder | 16.085 s | 7.09% faster than the same-image FP16 control; not selected |
| **SpeedKit fused path + SageAttention + native INT8 ConvRot VAE** | **16.590 s** | **9.87% lower than Sage baseline; 10.95% faster by ratio** |

The selected native INT8 arm saves 1.602 s against its direct FP16 VAE control. Relative to the earlier Sage baseline, it is 14.65% lower wall time, or 2.696 s faster, but that comparison changes both the attention backend and the video VAE. The direct 9.25% figure isolates the native VAE change within the later dense SpeedKit image.

The retained ranking is therefore:

1. **SpeedKit dense INT8 + native INT8 ConvRot VAE + ComfyStreamerH3 output — 15.493 s median.**
   This is **0.217 s / 1.38% lower latency** than the 15.709 s native-output
   version of the same model stack. Against the earlier 18.406 s Sage baseline,
   it is 2.913 s / 15.83% lower latency; that broader comparison changes
   attention, VAE and output. Dense INT8 attention remains quality-gated.
2. **SpeedKit dense INT8 + native INT8 ConvRot VAE + native `SaveVideo` —
   15.709 s median.** This is the direct output-path control.
3. **SpeedKit fused kernels + SageAttention + native INT8 ConvRot VAE —
   16.590 s median.** This is **1.816 s / 9.87% lower latency** than the same
   Sage baseline, or **10.95% faster by ratio**. It is the fastest measured
   Sage-preserving stack and the correct performance reference for the fixed
   production attention contract.

“Lower latency” and “faster” use two common reporting conventions here:
latency reduction is `(baseline - candidate) / baseline`, while speedup ratio
is `baseline / candidate - 1`. The raw timings and formulas are retained so
the two percentages are not mistaken for contradictory measurements.

Relative to the earlier 17.030 s SpeedKit-only result, native INT8 is 7.76% faster. That row came from a separate image build, so the same-image 17.311 s control is the primary VAE comparison.

Warmups are recorded separately because the first request includes model initialization and compilation. The selected native INT8 arm warmups were `61.988, 19.719, 15.534, 15.450, 15.626` seconds; measured runs were `15.555, 15.491, 15.916, 15.728, 15.709` seconds.

Raw evidence:

- [Native INT8 result](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_704x704.json)
- [Same-image FP16 control](../results/pika_flex_modal_speedkit_v039_dense_int8_native_fp16_control_704x704.json)
- [PyOpt comparison](../results/pika_flex_modal_speedkit_v039_dense_int8_pyopt_int8_decoder_704x704.json)
- [Original attention comparison](RESULTS.md)

## What the selected configuration actually uses

SpeedKit is responsible for the DiT-side optimization surfaces:

- SM120 ConvRot GEMMs;
- fused norm, modulation and quantization;
- QKV and RoPE preparation;
- dense INT8 attention in this measured arm;
- FC1 and FC2/gated epilogues.

The native VAE is ComfyUI's matching 36-block MiniMax H3 INT8 ConvRot checkpoint. A strict guard checks all 144 decoder linears across 36 blocks for native INT8 ConvRot weights, group size 256 and FP32 per-output-row scales. A wrong checkpoint, dequantized tensor or wrong block layout aborts the graph.

The runner also requires complete SpeedKit hit evidence for all 50 DiT blocks and rejects failure or fallback messages. The selected run recorded the full SpeedKit report on every request. The VAE guard proves the loaded model structure; it does not claim that every internal CUDA GEMM was independently profiled.

## Candidates that were tried

### Native INT8 ConvRot VAE — selected best measured candidate

This is the matching Comfy-Org 36-block VAE for the ComfyUI H3 graph. It passed CPU checkpoint preflight, loaded through the native ComfyUI VAE path, passed the in-graph 144/144 guard, generated valid 704×704 video and was the fastest of the same-image VAE arms.

The final measured seed comparison against FP16 gave native INT8 46.41 dB PSNR and 0.9908 SSIM versus the encoded FP16 control. This includes I2V encode, denoising, video decode and H.264, so it is an end-to-end output comparison rather than an isolated VAE reconstruction score. It is encouraging, but one input is insufficient for final quality approval. Audio was not scored in that comparison.

Hivemind feedback is positive overall but mixed in detail: community reports describe low error and no visible difference on some workflows, while older ComfyUI and multistage workflows had black-output reports. The pinned ComfyUI 0.39 run here produced valid output. These reports support qualification; they do not remove the need for representative quality tests.

### PyOpt INT8 decoder — measured, not selected

PyOpt uses the original FP16 VAE checkpoint and applies runtime INT8 decoder transformations. It does not replace the DiT transformer. Its measured median was 16.085 s, slower than native INT8 at 15.709 s. On the final compared seed, it differed much more from the FP16 control: 24.51 dB PSNR and 0.8647 SSIM.

PyOpt's current `norm1_quant` specialization was gated to Torch 2.11 and Triton 3.6, so it was not enabled in this CUDA 13/Torch 2.12/Triton 3.7 run. The arm was still valid for its configured INT8 decoder path, but the result must not be advertised as using that unavailable specialization.

### SpeedKit dense INT8 attention — measured, A/B only

This is the fastest measured DiT attention choice in the fixed benchmark, but it replaces SageAttention and changes arithmetic. It remains an experimental quality-gated arm. The native INT8 VAE selected above was benchmarked on top of this dense SpeedKit path because that was the fastest complete stack available for the VAE A/B.

### SpeedKit with SageAttention — measured production-compatible direction

SpeedKit's surrounding fusions work with SageAttention. With the native FP16
VAE, the fused Sage path measured **18.151 s**. With the native INT8 ConvRot
VAE added, it measured **16.590 s**, making it the fastest measured
Sage-preserving configuration. Sage remains the
production default because it is the fixed attention contract and avoids
adopting the dense INT8 attention change without a quality decision.

### Rapid-H3 linears with Sage — measured separately

The Sage-preserving Rapid-H3 linear candidate measured 22.666 s at 576×1024. It patched 250 `int8_rot` linears. This is a separate shape and a competing owner for QKV/projection/MLP dispatch; it must not be stacked as a node on top of SpeedKit.

### Rapid-H3 custom INT8 attention — measured separately, rejected for production

The strict custom attention A/B measured 21.762 s at 576×1024, with 3,000 logged custom dispatches and no fallback. It was 3.99% faster than the Rapid-H3 Sage-preserving arm at that shape. It has no fixed Pika quality comparison and does not establish an additive gain over SpeedKit dense attention at 704×704. It remains a research A/B only.

## Candidates not to enable or stack

| Candidate | Disposition | Reason |
| --- | --- | --- |
| RowChunk 1024/2048/4096 on top of SpeedKit | Do not stack | Competing INT8 linear dispatcher; it overlaps SpeedKit's QKV/projection ownership and can double-wrap or bypass kernels. A future row-split optimization must be implemented inside SpeedKit with one owner. |
| Rapid-H3 fused linears on top of SpeedKit | Do not stack | Same overlapping DiT linear/fusion surfaces. Use a separate candidate arm if revisiting it. |
| Rapid-H3 custom attention as production default | Reject for now | Different attention arithmetic and no Pika quality qualification. |
| Sol Attention | Permanently excluded | Lossy for this workflow and outside the production contract. |
| Sparse or approximate attention | Permanently excluded | Changes the quality/attention contract. |
| Turbo, Larry, FastH3 or other LoRA/step recipes | Permanently excluded | Changes the fixed Pika Flex workload. |
| TensorRT VAE | Low priority, no current win | Existing same-tile evidence was slower than PyOpt; it only targets VAE encode/decode and requires real Linux/SM120 encoder and decoder engines. It does not optimize the transformer. |
| FlashAttention | A/B only if revisited | Existing H3 evidence does not establish a win over Sage or SpeedKit attention. Unsupported masks/shapes must hard-fail. |
| PyOpt CUDA graph | Not part of selected result | Captures a decoder tile only; it does not capture the six DiT forwards. It needs a separate fixed-shape qualification. |
| h3-megakernel decoder swap | Do not use directly | Current adapter targets a different 26-block FastVideo VAE, eight-step FastH3/NVFP4 workflow and sparse attention. It is not a drop-in for this 36-block Pika VAE. |
| Full megakernel/native runtime replacement | Defer | Would require reimplementing Pika I2V conditioning, LoRA, six sigmas, VAE/audio and output semantics. |

## Remaining work

The next useful work is quality qualification of the two ranked stacks and
then optimization inside a single owner:

1. Compare native INT8 + SpeedKit against FP16 + the fixed production Sage path across representative faces, motion, dark scenes, fine textures and audio. Keep the same seeds and verify temporal stability and output audio.
2. The Sage-preserving native INT8 runtime qualification is complete at 16.590 s. Complete its broader visual, temporal and audio quality gate; do not rerun it as an unqualified performance experiment unless the code or environment changes.
3. If more latency is needed, port only one missing VAE fusion or output-transfer optimization into the native 36-block ComfyUI path. Use the megakernel profiler for memory-traffic ideas, not its 26-block kernels.
4. Any new test remains hard-pinned to CUDA 13, ComfyUI 0.39, the RTX PRO 6000/SM120, five warmups and five measured complete requests, with explicit kernel-hit and fallback evidence.

No future result should be called an improvement unless it preserves the fixed LoRA and six-step Pika graph, identifies its exact attention and VAE backends, and proves that the requested kernels actually ran.
