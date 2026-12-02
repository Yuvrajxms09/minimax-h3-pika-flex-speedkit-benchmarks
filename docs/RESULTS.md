# Benchmark results

Benchmark dates: 2026-12-01; best-configuration PyTorch profile: 2026-12-02
(Asia/Kolkata).

The exact selected contract and direct output-path evidence are in
[`BEST_CONFIG.md`](BEST_CONFIG.md). Dense SpeedKit + native INT8 VAE is the
finalized Priority 1 optimized stack; its five-case visual/audio review is in
[`QUALITY_REVIEW_2026-12-02.md`](QUALITY_REVIEW_2026-12-02.md). The profiler
breakdown and its different timing boundary are in
[`E2E_PROFILE_2026-12-02.md`](E2E_PROFILE_2026-12-02.md).

For the repository-level evidence assessment and remaining optimization plan, see [`REPOSITORY_ASSESSMENT.md`](REPOSITORY_ASSESSMENT.md). This results file records measured runs; it does not promote alternate repository recipes into production.

## Shared Modal contract

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, SM120.
- CUDA: 13.0; Torch `2.12.0+cu130`; Triton 3.7.0.
- ComfyUI: 0.39.0, commit `b0b743566f65daafc423b4fea8a2fbda94b3384a`.
- Comfy-Kitchen: 0.2.36.
- Canvas: 704×704, 124 frames, 24 FPS.
- Sampling: LCM, 6 forwards/steps, Pika sigma schedule.
- LoRA: Pika Flex, strength 1.0.
- No Sol Attention, no intentional offload.
- Five warmups followed by five measured runs.

## Three-arm rerun: two warmups plus five measured requests

On 2026-12-02, all three standalone Modal files were run again with an
explicit **2 warmup + 5 measured** protocol. This is a separately labeled
rerun; it does not overwrite the earlier five-warmup qualification records.
The timing boundary is complete request wall time: ComfyUI `/prompt`
submission through a verified MP4 artifact. Warmups are reported for startup
behavior and excluded from the measured statistics.

| Arm | Standalone runner | Warmup wall times (s) | Measured wall times (s) | Mean | Median | Min | Max | Comfy mean / median (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Sage + FP16 VAE baseline | [`modal_pika_flex_baseline.py`](../integration/modal_pika_flex_baseline.py) | 67.744599, 18.177831 | 18.304419, 18.225409, 18.505467, 18.351861, 18.441701 | 18.365771 | 18.351861 | 18.225409 | 18.505467 | 18.004 / 18.020 |
| Dense SpeedKit + native INT8 ConvRot VAE | [`modal_pika_flex_dense_native_int8.py`](../integration/modal_pika_flex_dense_native_int8.py) | 77.583886, 19.836673 | 15.618317, 15.681819, 15.668646, 15.708031, 15.654572 | 15.666277 | 15.668646 | 15.618317 | 15.708031 | 15.390 / 15.380 |
| SpeedKit fused kernels + Sage + native INT8 ConvRot VAE | [`modal_pika_flex_sage_native_int8.py`](../integration/modal_pika_flex_sage_native_int8.py) | 78.374365, 20.811027 | 16.646484, 16.586342, 16.776636, 16.699899, 16.688393 | 16.679551 | 16.688393 | 16.586342 | 16.776636 | 16.394 / 16.400 |

Relative to the rerun baseline median of **18.351861 s**:

- Dense SpeedKit + native INT8 VAE: **2.683215 s lower**, **14.6209% lower latency**, **17.1247% faster by ratio** (1.171×).
- SpeedKit fused kernels + Sage + native INT8 VAE: **1.663468 s lower**, **9.0643% lower latency**, **9.9678% faster by ratio** (1.100×).

The dense arm proved complete 50-block SpeedKit hit reports and no fallback
lines on all measured requests. The Sage arm proved complete 50-block reports
with `attention_backend=sage`, no Sage fallback evidence, and the native VAE
guard verified `144/144` INT8 ConvRot decoder linears across 36 blocks. The
baseline preserved the original `PathchSageAttentionKJ` node, loaded the FP16
video VAE, emitted no SpeedKit hit report, and had no Sage fallback markers.
All three runs used CUDA 13.0, PyTorch 2.12.0+cu130, ComfyUI 0.39 at the
pinned commit, Comfy-Kitchen 0.2.36, the RTX PRO 6000/SM120, 704×704, 124
frames, six LCM forwards, the fixed Pika Flex LoRA, native `SaveVideo`, no
offload and no Sol attention.

Raw rerun files:

- [`rerun_2warm_5measured_baseline_sage_fp16_704x704.json`](../results/rerun_2warm_5measured_baseline_sage_fp16_704x704.json)
- [`rerun_2warm_5measured_dense_native_int8_704x704.json`](../results/rerun_2warm_5measured_dense_native_int8_704x704.json)
- [`rerun_2warm_5measured_sage_native_int8_704x704.json`](../results/rerun_2warm_5measured_sage_native_int8_704x704.json)

## T2V resolution sweep: 704×704 and 1024×1024

On 2026-12-02, the supplied Pika Flex T2V graph was measured on the same
CUDA 13 / ComfyUI 0.39 / Comfy-Kitchen 0.2.36 / RTX PRO 6000 environment at
both requested square resolutions. Each arm used five warmups followed by ten
measured complete prompt-to-MP4 requests, with the same base seed and seed
sequence between the baseline and optimized arms. The first warmup includes
model initialization and kernel compilation; it is excluded from the measured
statistics.

| Resolution | Arm | Warmups (s) | Measured mean | Median | Min–max | Stdev | Comfy mean / median |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 704×704 | Sage + FP16 VAE baseline | 48.685, 17.133, 17.102, 17.199, 17.253 | 17.273899 s | **17.258053 s** | 17.184358–17.463835 s | 0.078235 s | 16.834 / 16.825 s |
| 704×704 | Dense SpeedKit + native INT8 ConvRot VAE | 60.572, 19.191, 15.130, 15.099, 15.309 | 15.224006 s | **15.234889 s** | 15.076796–15.359722 s | 0.082530 s | 14.768 / 14.795 s |
| 1024×1024 | Sage + FP16 VAE baseline | 70.947, 42.994, 43.336, 43.167, 43.887 | 43.500935 s | **43.496960 s** | 43.377994–43.624225 s | 0.089516 s | 43.103 / 43.100 s |
| 1024×1024 | Dense SpeedKit + native INT8 ConvRot VAE | 106.065, 50.216, 38.009, 38.931, 38.705 | 38.466786 s | **38.286908 s** | 38.100762–38.988558 s | 0.348188 s | 37.990 / 37.785 s |

Relative to the matched Sage + FP16 baseline:

- **704×704:** Dense SpeedKit + native INT8 VAE reduced median latency by
  **2.023164 s / 11.7230%** and was **13.2798% faster by ratio**. By mean,
  the reduction was **2.049893 s / 11.8670%**, or **13.4649% faster by ratio**.
- **1024×1024:** Dense SpeedKit + native INT8 VAE reduced median latency by
  **5.210052 s / 11.9780%** and was **13.6079% faster by ratio**. By mean,
  the reduction was **5.034148 s / 11.5725%**, or **13.0870% faster by ratio**.

All 40 measured requests produced one MP4 output. The optimized arm remained
strict: SpeedKit was configured with `strict=True`, so an unsupported layout
or kernel preflight failure would abort the request rather than silently use
the original model. These T2V measurements do not change the fixed I2V
Priority 1 ranking.

Raw records:

- [`t2v_baseline_sage_fp16_704x704_5warm_10measured_20261202.json`](../results/t2v_baseline_sage_fp16_704x704_5warm_10measured_20261202.json)
- [`t2v_dense_native_int8_704x704_5warm_10measured_20261202.json`](../results/t2v_dense_native_int8_704x704_5warm_10measured_20261202.json)
- [`t2v_baseline_sage_fp16_1024x1024_5warm_10measured_20261202.json`](../results/t2v_baseline_sage_fp16_1024x1024_5warm_10measured_20261202.json)
- [`t2v_dense_native_int8_1024x1024_5warm_10measured_20261202.json`](../results/t2v_dense_native_int8_1024x1024_5warm_10measured_20261202.json)

## Modal timings

| Arm | Warmup wall times (s) | Measured wall times (s) | Median | Mean | Comfy internal median |
| --- | --- | --- | ---: | ---: | ---: |
| Sage baseline | 54.908, 18.370, 18.318, 18.366, 18.340 | 18.406, 18.619, 18.681, 18.363, 18.323 | 18.406 | 18.478 | 17.870 |
| SpeedKit dense INT8 | 64.935, 21.116, 17.020, 17.028, 17.217 | 17.022, 17.188, 17.030, 17.027, 17.055 | **17.030** | **17.065** | **16.610** |
| SpeedKit + Sage | 81.947, 22.201, 18.106, 18.056, 18.298 | 18.175, 18.179, 18.106, 18.151, 18.114 | **18.151** | **18.145** | **17.840** |

Relative to the same ComfyUI 0.39 Sage baseline:

- Dense SpeedKit: `18.405748 → 17.030000 s`, **7.47% lower wall latency**, 1.081×.
- SpeedKit + Sage: `18.405748 → 18.151241 s`, **1.38% lower wall latency**, 1.014×.
- Dense versus SpeedKit + Sage: **6.58% lower wall latency**.

Raw files:

- [`pika_flex_modal_sage_cuda13_v039_704_square_5warm.json`](../results/pika_flex_modal_sage_cuda13_v039_704_square_5warm.json)
- [`pika_flex_modal_speedkit_dense_int8_v039_704_square_5warm.json`](../results/pika_flex_modal_speedkit_dense_int8_v039_704_square_5warm.json)
- [`pika_flex_modal_speedkit_sage_v039_704_square_5warm.json`](../results/pika_flex_modal_speedkit_sage_v039_704_square_5warm.json)

All dense runs reported `attention_backend=dense_int8`; all Sage runs reported `attention_backend=sage`. All runs had complete 50-block hit reports, no SpeedKit failure/fallback lines, and no Sage fallback evidence.

## Native INT8 ConvRot VAE A/B on SpeedKit

The later VAE comparison uses the same isolated CUDA 13 / ComfyUI 0.39 image,
same input and seed sequence, and the SpeedKit dense INT8 DiT path for every
arm. It is the authoritative measurement for the selected best measured
configuration. The native INT8 VAE is ComfyUI's matching 36-block ConvRot
checkpoint and feeds both the first-frame encoder and final video decoder.

| Video VAE arm | Warmup wall times (s) | Measured wall times (s) | Median | vs same-image FP16 |
| --- | --- | --- | ---: | ---: |
| Native FP16 control | 66.117, 21.324, 17.145, 17.172, 17.172 | 17.324, 17.240, 17.410, 17.311, 17.258 | 17.311 | — |
| PyOpt INT8 decoder | 158.834, 20.176, 16.192, 16.542, 16.045 | 16.502, 16.056, 16.085, 16.469, 16.030 | 16.085 | 7.09% faster |
| **Native INT8 ConvRot** | **61.988, 19.719, 15.534, 15.450, 15.626** | **15.555, 15.491, 15.916, 15.728, 15.709** | **15.709** | **9.25% faster** |

Native INT8 is therefore the selected best measured VAE configuration on top
of SpeedKit dense INT8. It is 7.76% faster than the earlier 17.030 s SpeedKit
dense result, but that older result came from a separate image build; the
17.311 s same-image FP16 control is the direct comparison. Relative to the
18.406 s Sage baseline, the selected stack is 14.65% faster, but that figure
changes both the attention backend and the video VAE.

The native VAE guard verified all 144 decoder linears across 36 blocks as
INT8 ConvRot with group size 256 and FP32 per-output-row scales. The selected
run had complete SpeedKit hit reports and no fallback evidence. Quality and
Hivemind context, including the mixed black-output reports from older or
multistage setups, are recorded in [`OPTIMIZATION_STATUS.md`](OPTIMIZATION_STATUS.md)
and [`VAE_INT8_SPEEDKIT_AB_2026-12-01.md`](VAE_INT8_SPEEDKIT_AB_2026-12-01.md).

Raw files:

- [`pika_flex_modal_speedkit_v039_dense_int8_native_fp16_control_704x704.json`](../results/pika_flex_modal_speedkit_v039_dense_int8_native_fp16_control_704x704.json)
- [`pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_704x704.json`](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_704x704.json)
- [`pika_flex_modal_speedkit_v039_dense_int8_pyopt_int8_decoder_704x704.json`](../results/pika_flex_modal_speedkit_v039_dense_int8_pyopt_int8_decoder_704x704.json)

The dense attention backend remains an experimental A/B. SageAttention remains
the production default until attention and native INT8 VAE quality are both
approved.

## Ranked complete-stack configurations

The measured configurations are ranked below against the same
recorded ComfyUI 0.39 Sage baseline at **18.405748 s median**. These are full
request wall times from prompt submission through verified MP4 output, not
just denoising time.

| Rank | Configuration | Median | Difference vs Sage baseline | Relative speed | Status |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | **P1: SpeedKit dense INT8 + native INT8 ConvRot VAE + ComfyStreamerH3 output** | **15.492775 s** | **2.912973 s lower / 15.83% lower latency** | **18.80% faster by ratio** | Finalized Priority 1 complete output path; broader production qualification remains |
| 2 | **SpeedKit dense INT8 + native INT8 ConvRot VAE + native `SaveVideo`** | **15.709350 s** | **2.696398 s lower / 14.65% lower latency** | **17.16% faster by ratio** | Direct output-path control |
| 3 | **SpeedKit fused kernels + SageAttention + native INT8 ConvRot VAE** | **16.589912 s** | **1.815836 s lower / 9.87% lower latency** | **10.95% faster by ratio** | Fastest retained Sage-preserving configuration |

The measured PyOpt INT8 decoder result (**16.084645 s**) is deliberately not
ranked here. It was rejected as a VAE choice because its compared output was
materially farther from the FP16 control than native INT8 ConvRot. Its raw
timing and quality evidence remain in the VAE A/B document for historical
traceability, but it is not a retained performance candidate.

The first-ranked arm changes attention, video VAE and output path relative to
the baseline. It is the fastest measured candidate, not an unconditional
production decision. The third-ranked arm keeps SageAttention and adds the
native INT8 ConvRot VAE on top of SpeedKit's Sage-preserving fused path; it is
the relevant Sage-preserving performance result.

The third-ranked Sage/native-INT8 run used warmups of `64.253, 20.723,
16.435, 16.379, 16.422 s` and measured requests of `16.450, 16.590, 16.593,
16.490, 16.737 s`. Its ComfyUI internal median was `16.12 s`. The native VAE
guard logged `144/144 INT8 ConvRot decoder linears across 36 blocks` during
model loading; this is startup evidence for the loaded VAE structure, while
the strict runner separately verified all SpeedKit kernel-hit and fallback
conditions.

The second-ranked dense/native-INT8 native-output run used warmups of `61.988, 19.719,
15.534, 15.450, 15.626 s` and measured requests of `15.555, 15.491, 15.916,
15.728, 15.709 s`. Its median is `15.709350 s`. The direct same-image FP16
control was `17.311186 s`, so the native VAE itself reduced that dense-path
control by `1.601836 s` or **9.25%**. The baseline comparison above combines
the attention and VAE changes and should not be described as a VAE-only gain.

All ranked arms used CUDA 13.0, ComfyUI 0.39.0, Comfy-Kitchen 0.2.36,
RTX PRO 6000/SM120, 704×704, 124 frames at 24 FPS, six LCM forwards, the
fixed Pika Flex LoRA at strength 1.0, no offload and no Sol or sparse
attention. The selected native INT8 video VAE and streaming output still
require broader representative-input quality qualification. The PyOpt arm
remains a rejected VAE candidate. SageAttention and FP16 VAE remain the
production defaults.

Raw ranked results:

- [`SpeedKit dense INT8 + native INT8 VAE + ComfyStreamerH3 output`](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_comfystreamer_704x704.json)
- [`SpeedKit dense INT8 + native INT8 VAE`](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_704x704.json)
- [`SpeedKit dense INT8 + PyOpt INT8 decoder`](../results/pika_flex_modal_speedkit_v039_dense_int8_pyopt_int8_decoder_704x704.json)
- [`SpeedKit fused + Sage + native INT8 VAE`](../results/pika_flex_modal_speedkit_v039_sage_native_int8_convrot_704x704.json)
- [`Sage baseline`](../results/pika_flex_modal_sage_cuda13_v039_704_square_5warm.json)

## ComfyStreamerH3 output path on the selected dense/native-INT8 stack

This is an output-boundary A/B on the selected **SpeedKit dense INT8 + native
INT8 ConvRot VAE** configuration. The sampler, six-step schedule, Pika Flex
LoRA, dense SpeedKit kernels, native INT8 VAE, input, seed sequence, GPU and
runtime are unchanged from the `15.709350 s` reference above. The only graph
change is the ComfyStreamerH3 temporal decode/output boundary at upstream
commit `7e201e56252c9b3ed3ac1cbbc6181e5dd3386351`: finalized temporal decoder
parts are packed with Triton RGB24, staged through pinned GPU→CPU buffers and
encoded through H.264 NVENC while later decode work continues.

| Arm | Warmup wall times (s) | Measured wall times (s) | Median | Difference vs 15.709350 s reference |
| --- | --- | --- | ---: | ---: |
| SpeedKit dense INT8 + native INT8 VAE + ComfyStreamerH3 | 63.375, 19.745, 15.298, 15.369, 15.393 | 15.381, 15.493, 15.535, 15.528, 15.426 | **15.493** | **0.217 s / 1.38% lower latency** |

The first warmup includes model initialization and kernel compilation; it is
not included in the measured median. The five measured runs had a 15.381–15.535
second range and a 15.473 second mean. The observed improvement over native
`SaveVideo` is modest: matching-seed deltas were `+0.173, -0.002, +0.381,
+0.200, +0.283 s` (native minus streaming), so four of five favored
streaming and one was effectively tied. This is an output-path result, not a
DiT speedup:
ComfyStreamerH3 targets temporal VAE output, color packing, host staging and
video encoding, while the six DiT forwards remain SpeedKit dense INT8.

Every measured run passed the strict output contract:

- `temporal_write_part` native decode mode;
- Triton RGB24 packing, 8 calls per run;
- H.264 NVENC codec with no save fallback;
- pinned staging with a 32,710,656-byte peak;
- 124 encoded frames at 24 FPS and a file-backed `VideoFromFile` result;
- only the final decoded frame retained at the ComfyUI output boundary;
- no SpeedKit fallback markers and no Sage dispatch.

Audio remains on the normal serial ComfyUI audio node. The upstream optional
side-thread audio overlap was deliberately not enabled because ComfyUI 0.39's
global model-cache loader is not thread-safe; enabling it caused an
`IndexError` in `current_loaded_models` during concurrent VAE loading. This is
an explicit compatibility choice, not a silent fallback. The measured output
optimization is the temporal decode/Triton/pinned/NVENC path.

Raw file: [`pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_comfystreamer_704x704.json`](../results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_comfystreamer_704x704.json)

The [full PyTorch Profiler stage breakdown](E2E_PROFILE_2026-12-02.md) was
collected separately on this best configuration. The profile forced text and
first-frame VAE encode to run after warmup by copying the identical input
image under a new filename. Its instrumented wall time is diagnostic only and
does not replace the five-run 15.493 s median.

## Isolated Rapid-H3 candidate A/B

These runs use the same `576×1024`, 124-frame Pika Flex graph and the same
CUDA 13 / ComfyUI 0.39 contract. They are separate from the 704×704 SpeedKit
table above and must not be compared to that table as an end-to-end resolution
claim.

| Arm | Warmup wall times (s) | Measured wall times (s) | Median | Mean | Evidence |
| --- | --- | --- | ---: | ---: | --- |
| Rapid-H3 `int8_rot` linears + Sage | 172.963, 21.438, 21.670, 21.837, 21.923 | 22.159, 22.666, 22.749, 22.739, 22.570 | **22.666** | **22.576** | 250 linears patched; Sage active; no fallback |
| Rapid-H3 custom INT8 attention (config 190 / kernel 90) | 270.378, 21.588, 21.722, 21.892, 21.994 | 21.848, 21.873, 21.722, 21.762, 21.754 | **21.762** | **21.792** | 3,000 custom-attention calls; no fallback |

The custom-attention A/B was **3.99% faster** than the Sage-preserving
Rapid-H3 linear candidate at this exact shape (`22.666 → 21.762 s`). This is
an attention-only performance result, not a quality result: the custom INT8
attention remains non-production until its output/video quality is compared
against Sage. Sage remains the required production default.

The first warmup in each arm includes model initialization and custom-kernel
compilation. It is intentionally reported but excluded from the measured
median/mean. Both runs passed the pinned GPU, CUDA, Torch, Triton, ComfyUI,
Kitchen, source-commit, graph, LoRA, six-step, no-Sol, and no-offload gates.

Raw files:

- [`pika_flex_rapid_h3_sage_cuda13_v039_576x1024_5warm.json`](../results/pika_flex_rapid_h3_sage_cuda13_v039_576x1024_5warm.json)
- [`pika_flex_rapid_h3_custom_attention_cuda13_v039_576x1024_5warm.json`](../results/pika_flex_rapid_h3_custom_attention_cuda13_v039_576x1024_5warm.json)

The RowChunk sweep (`1024`, `2048`, `4096`) remains pending runtime
qualification. Its runner uses the same protocol and fails closed unless a
positive INT8 split count is observed. Candidate combinations with SpeedKit
or another DiT linear patch owner are rejected.

### Rapid qualification run status

The completed Rapid-H3 result files above are the authoritative measurements.
After the custom-attention run, a source-hash-only validation rerun was
started to verify a final whitespace-only adapter change. It was intentionally
stopped during warmups, before any measured runs, and is not a benchmark
result. It did not replace or alter the completed result file.

### RowChunk scope

RowChunk is not an additional optimization layer on top of SpeedKit. It is an
alternative owner for the INT8 DiT linear dispatch path:

| Candidate | Main optimization surface | Attention | Relationship to SpeedKit |
| --- | --- | --- | --- |
| SpeedKit | Fused SM120 norm/modulation/quantization, QKV/RoPE preparation, ConvRot projections, FC1/FC2/gate epilogues, and optional dense INT8 attention | Dense INT8 or preserved Sage | Existing optimized path |
| RowChunk | Row-range splitting for selected INT8 TensorWise/ConvRot GEMMs when the row dimension crosses a configured threshold | Preserved Sage | Separate alternative linear dispatcher; not additive |
| Rapid-H3 linears | Rapid-H3 `int8_rot` fused linear and epilogue path | Preserved Sage | Separate alternative linear/fusion dispatcher; not additive |

RowChunk may target some of the same QKV and projection calls that SpeedKit
targets, but its mechanism is different: it changes the row decomposition and
kernel dispatch of an INT8 GEMM. It does not add attention acceleration, alter
the LoRA, change the sampler, or change the six-step schedule. Because both
RowChunk and SpeedKit can own the same linear call sites, stacking them would
risk double wrapping, double quantization, or bypassing one implementation;
the qualification manifest therefore rejects that combination.

The pending sweep will run `rowchunk_1024`, `rowchunk_2048`, and
`rowchunk_4096` independently against the same Sage baseline. Each arm needs
five warmups, five measured runs, a positive and recorded split count, no
fallback evidence, and complete output verification. A threshold that produces
zero useful splits is a non-result, not evidence of a SpeedKit improvement.

## MagicHour timings

Request contract:

- Model: `minimax-h3`.
- Resolution bucket: `720p`.
- Aspect ratio: `1:1`.
- Duration: 5 seconds.
- Audio enabled.
- Same normalized square input and prompt as the benchmark fixture.

The provider-visible inference interval is defined as the first observed `rendering` status through the first observed `complete` status. Queue/wait and download are reported separately and excluded.

| Run | Rendering/inference (s) | Queue/wait (s) | Download (s) | Output |
| --- | ---: | ---: | ---: | --- |
| 1 | 19.729 | 4.263 | 2.161 | 720×720, 124 frames |
| 2 | 17.831 | 0.851 | 2.002 | 720×720, 124 frames |
| 3 | 17.849 | 5.977 | 2.887 | 720×720, 124 frames |
| 4 | 18.009 | 3.521 | 1.899 | 720×720, 124 frames |
| 5 | 17.427 | 0.812 | 1.935 | 720×720, 124 frames |

Summary: **17.849 s median**, **18.169 s mean**, range **17.427–19.729 s**.

Raw file: [`magichour_pika_flex_720p_square_5s_5runs.json`](../results/magichour_pika_flex_720p_square_5s_5runs.json).

## Resolution interpretation

MagicHour's returned media is **720×720**. The Modal benchmark uses **704×704** because the local ComfyUI graph uses a 32-pixel-aligned canvas to represent the square 720p bucket. 704×704 is not the actual MagicHour output resolution.

MagicHour's API rendering interval and Modal's graph wall timer are useful service-level comparisons but are not identical boundaries: the provider interval excludes queue/download, while Modal wall time starts at `/prompt` submission and ends after verified MP4 output.
