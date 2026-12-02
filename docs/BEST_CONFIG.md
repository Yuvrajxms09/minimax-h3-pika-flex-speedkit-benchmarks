# Fastest measured Pika Flex configuration

**Status: selected benchmark configuration, 2026-12-02.** The fastest measured
complete request at 704×704 is **SpeedKit dense INT8 DiT + ComfyUI native INT8
ConvRot video VAE + ComfyStreamerH3 temporal decode and NVENC output**:
**15.492775 s median** over five warm, unprofiled requests. The same model
stack with native `SaveVideo` measured **15.709350 s median**. The observed
output-path difference is **0.216575 s / 1.3786% lower latency**. These are
prompt-submission-to-verified-MP4 wall times, not denoising-only times.

This selects a *performance candidate*. Production still defaults to
SageAttention and the FP16 video VAE. Dense INT8 attention and native INT8 VAE
need representative visual, motion and audio qualification before deployment.

## Current retained top three

The current ranking excludes the rejected PyOpt INT8 VAE arm:

1. **SpeedKit dense INT8 + native INT8 ConvRot VAE + ComfyStreamerH3 —
   15.492775 s median.**
2. **SpeedKit dense INT8 + native INT8 ConvRot VAE + native `SaveVideo` —
   15.709350 s median.**
3. **SpeedKit fused kernels + SageAttention + native INT8 ConvRot VAE —
   16.589912 s median.** This is the fastest retained Sage-preserving
   candidate.

The rejected PyOpt INT8 decoder measured 16.084645 s, but it is excluded from
the ranking and from future candidate selection because its compared output
quality was materially worse than native INT8 ConvRot.

## Exact workload and software

| Item | Selected value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, compute capability 12.0, 96 GB class |
| CUDA / PyTorch / Triton | 13.0 / 2.12.0+cu130 / 3.7.0 |
| ComfyUI / Comfy-Kitchen | v0.39.0, commit `b0b743566f65daafc423b4fea8a2fbda94b3384a` / 0.2.36 |
| SpeedKit | Upstream `c96d05099ef67fd4594655c51180cc929f82bccc`; embedded source SHA256 `353ea548d201ac4ad797e230e328bb1cb0143894179438f2aba5c4418f4fcb54`; compiled SM120 kernels |
| ComfyStreamerH3 | Upstream `7e201e56252c9b3ed3ac1cbbc6181e5dd3386351` with this repository's output adapter |
| Video VAE | Native ComfyUI 36-block `minimax_h3_video_vae_int8_convrot.safetensors`, pinned revision `4b53a35191437de05370da548e59aeabe2a5a09a` |
| Audio VAE | Original `minimax_h3_audio_vae_fp32.safetensors`, unchanged |
| LoRA | `minimax/pika_h3_flex_fl2va_v1_bf16.safetensors`, strength 1.0; fixed |
| Attention | SpeedKit dense INT8 for this measured candidate; no Sage override layered on it |
| Sampler | LCM, six model forwards, manual sigmas `1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0` |
| Clip | I2V, 704×704, 124 frames, 24 FPS, audio enabled; no intentional offload |
| Output | ComfyStreamerH3 temporal `write_part` decoder; Triton RGB24; pinned GPU-to-host staging; bounded queue; H.264 NVENC with actual `p4`, `cq=23`, `rc=vbr` codec options; AAC audio at 44.1 kHz; serial audio VAE decode |

The source graph is [`integration/workflows/i2v_v1_pika_flex.json`](../integration/workflows/i2v_v1_pika_flex.json).
[`apply_speedkit_native_int8_vae`](../integration/pika_flex_workflow.py) places
SpeedKit after the fixed LoRA and routes both first-frame I2V encode and final
video decode through the native INT8 VAE loader. The standalone Modal runners
use this direct loader path; the shared helper's optional guard is only a
structure-validation aid. It preserves the audio VAE, prompt, input, six
sigmas, frame count and sampler.
[`apply_comfystreamer_output_stream`](../integration/pika_flex_workflow.py)
replaces the original video decode, audio decode and `CreateVideo`/`SaveVideo`
boundary with registered streaming nodes. The DiT and conditioning graph
remain the same. Sol Attention, sparse attention, alternate LoRAs, different
step counts, and offloading are outside this configuration.

The graph hash for this selected output path is
`d667906e22f49a84f77338b03872008fe8a246d213345f83c4be73b867673b3a`.
The native-output control has a different graph hash because its output nodes
differ. The later [PyTorch profile](E2E_PROFILE_2026-12-02.md) reproduced the
selected graph hash exactly.

## Evidence for the ranking

Both output arms used the same GPU class, CUDA/ComfyUI/Kitchen versions,
SpeedKit source, native INT8 VAE revision, first-frame input and five measured
seeds (`257954614085187` through `257954614085191`). They ran as separate
isolated Modal apps and used five warmups each. The changed graph boundary is
the output path.

| Output path | Warmup request wall times (s) | Measured request wall times (s) | Median | Mean | ComfyUI execution median |
| --- | --- | --- | ---: | ---: | ---: |
| Native `SaveVideo` | 61.988, 19.719, 15.534, 15.450, 15.626 | 15.555, 15.491, 15.916, 15.728, 15.709 | 15.709350 | 15.679845 | 15.24 |
| **ComfyStreamerH3 + NVENC** | 63.375, 19.745, 15.298, 15.369, 15.393 | 15.381, 15.493, 15.535, 15.528, 15.426 | **15.492775** | **15.472646** | **14.99** |

Matching measured seeds give native-minus-streaming deltas of `+0.173,
-0.002, +0.381, +0.200, +0.283 s`. Streaming was quicker on four of five
seeds; one was effectively tied. The 1.38% difference is an observed result
for this five-run workload, not a guarantee across inputs or GPU contention.

All five selected measured runs reported complete 50-block SpeedKit kernel
hits, no SpeedKit fallback, 124 queued and encoded frames, 24 FPS, audio
enabled, H.264 NVENC, temporal `write_part`, eight Triton packing calls,
pinned staging, final-frame-only retention and no streaming fallback. The
historical qualification runner's native VAE guard verified **144/144 INT8
ConvRot decoder linears across 36 blocks** when the model loaded. These are
runtime dispatch and model-structure checks; they do not by themselves
establish visual equivalence or prove every underlying GPU instruction. The
current standalone Modal runners use the direct native VAE loader and do not
install that guard node.

The selected output differs from native `SaveVideo` in encoding implementation
and encoded file size. Codec and color/frame-order/audio-sync quality still
need representative fixed-seed comparisons. The upstream optional audio
side-thread overlap is explicitly disabled because ComfyUI 0.39's global
model-cache loader raced during concurrent VAE load; audio decode remains a
serial ComfyUI node.

The stream report calls its requested preset `veryfast` and quality field
`crf=23`. Upstream's NVENC option mapping actually sends `preset=p4`,
`cq=23` and `rc=vbr` to the video codec. The report labels must not be read
as a libx264 `veryfast`/CRF encoder configuration.

The raw controls and selected result are:

- [Native `SaveVideo` result](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_704x704.json)
- [Selected streaming output result](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_comfystreamer_704x704.json)
- [Selected stack's PyTorch profile](../results/pika_flex_modal_speedkit_v039_best_e2e_profile_704x704.json)

The earlier Sage/FP16 baseline was **18.405748 s**. The selected full path is
**2.912973 s / 15.83% lower latency** on that historical comparison, but it
changes attention, video VAE and output together. The **15.709350 → 15.492775
s** A/B above isolates the *output boundary*. The Sage-preserving SpeedKit +
native INT8 VAE candidate measured **16.589912 s** and remains the relevant
performance reference if Sage stays fixed. See [all results](RESULTS.md) for
the separate VAE and attention comparisons.

## Reproduce the selected measurements

All three native-`SaveVideo` arms have standalone Modal entrypoints. Each
contains the full image, asset, graph, preflight, kernel-hit, fallback and
result logic; the baseline intentionally omits SpeedKit graph patching and
rejects unexpected SpeedKit evidence. They are not subprocess wrappers around
the canonical runner:

```bash
# Sage + FP16 VAE production baseline
modal run integration/modal_pika_flex_baseline.py

# 15.709350 s measured dense SpeedKit + native INT8 VAE arm
modal run integration/modal_pika_flex_dense_native_int8.py

# 16.589912 s measured SpeedKit fused kernels + Sage + native INT8 VAE arm
modal run integration/modal_pika_flex_sage_native_int8.py
```

The two optimized standalone files are pinned to 704×704, five warmups, five
measured requests, native `SaveVideo`, the fixed Pika Flex LoRA and the native
INT8 ConvRot video VAE. They reject attempts to switch attention, VAE,
resolution or output path; use the canonical runner below for other explicit
arms. The baseline is pinned to the same shape and timing protocol but keeps
the original Sage + FP16 VAE graph.

The baseline file is pinned to the original Sage + FP16 VAE graph. For the
latest directly comparable rerun, use two warmups followed by five measured
requests and write to new result files:

```bash
modal run integration/modal_pika_flex_baseline.py \
  --warmup-runs 2 --measured-runs 5 --width 704 --height 704 \
  --result-path results/rerun_2warm_5measured_baseline_sage_fp16_704x704.json

modal run integration/modal_pika_flex_dense_native_int8.py \
  --warmup-runs 2 --measured-runs 5 --width 704 --height 704 \
  --result-path results/rerun_2warm_5measured_dense_native_int8_704x704.json

modal run integration/modal_pika_flex_sage_native_int8.py \
  --warmup-runs 2 --measured-runs 5 --width 704 --height 704 \
  --result-path results/rerun_2warm_5measured_sage_native_int8_704x704.json
```

The measured rerun statistics are recorded in [`RESULTS.md`](RESULTS.md#three-arm-rerun-two-warmups-plus-five-measured-requests).

```bash
modal run integration/modal_pika_flex_speedkit_benchmark.py \
  --attention-backend dense_int8 \
  --video-vae-backend native_int8_convrot \
  --streaming-output \
  --warmup-runs 5 --measured-runs 5 \
  --width 704 --height 704 \
  --result-path results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_comfystreamer_704x704_rerun.json
```

This runner uses the existing `h3-weights` Modal Volume, pins the source
revisions, checks the GPU/runtime and node registration before inference, and
fails on missing kernel hits or fallback evidence. A new run may produce
different timings because the 0.217 s observed gain is small. The command
uses a new result filename to preserve the old raw result. The original
five-run benchmark reused the same image and prompt, so ComfyUI cached
conditioning after warmup. Its median
is for warm repeated input, not a measured new-image-per-request median.
