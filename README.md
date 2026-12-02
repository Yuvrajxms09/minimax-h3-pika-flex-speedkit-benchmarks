# MiniMax H3 Pika Flex · SpeedKit and MagicHour benchmarks

Reproducible handoff repository for the fixed MiniMax H3 Pika Flex workflows on an RTX PRO 6000 Blackwell (SM120).

**New chat? Read [`docs/HANDOFF.md`](docs/HANDOFF.md) first.** It gives the
fixed contract, measured and untested states, code map, profiler bottlenecks,
comparison limits, Modal assets and next actions in one place.

Agents working in this checkout should also read [`AGENTS.md`](AGENTS.md)
for implementation, benchmarking and evidence rules.

This repository contains the actual SpeedKit integration used for the ComfyUI 0.39 benchmark, the repeatable Modal and MagicHour harnesses, pinned compatibility data, and the raw JSON timing evidence. It does not contain model weights, API keys, compiled CUDA binaries, or production deployment credentials.

The [exact best measured configuration](docs/BEST_CONFIG.md) is SpeedKit dense INT8, native INT8 ConvRot video VAE, and ComfyStreamerH3 output: **15.493 s median**. Its native `SaveVideo` control measured 15.709 s (**1.38% lower latency**); the fastest retained Sage-preserving stack measured 16.589912 s. **Dense SpeedKit + native INT8 VAE is now the finalized Priority 1 optimized stack.** The five-case visual/audio review found no human-visible quality regression; Sage + FP16 remains the rollback/reference path. The current retained top three deliberately exclude the rejected PyOpt INT8 VAE arm; the handoff decision and complete tried/rejected optimization list are in [`docs/OPTIMIZATION_STATUS.md`](docs/OPTIMIZATION_STATUS.md), with the quality evidence in [`docs/QUALITY_REVIEW_2026-12-02.md`](docs/QUALITY_REVIEW_2026-12-02.md).

The attached Colab notebook can use the same two native-`SaveVideo` arms through the added `/content` setup and execution cells. See [`docs/COLAB_NOTEBOOK_INTEGRATION.md`](docs/COLAB_NOTEBOOK_INTEGRATION.md); model weights stay in `/content/ComfyUI/models` and are never committed to this repository.

The [best-configuration PyTorch end-to-end profile](docs/E2E_PROFILE_2026-12-02.md) separates six DiT forwards, text and first-frame encode, video/audio decode, and overlapping NVENC output. The 15.493 s median is a warm, repeated-input result; the diagnostic profile explicitly reruns conditioning on the same image bytes under a new filename.

The full repository-by-repository optimization triage—including published evidence, realistic Pika E2E expectations, the fixed production constraints, excluded paths, and the remaining work queue—is in [`docs/REPOSITORY_ASSESSMENT.md`](docs/REPOSITORY_ASSESSMENT.md). Read it before treating any cloned repository's benchmark or workflow as applicable to production.

The plan following the original 17.030 s SpeedKit result, including the RTX PRO
6000 profiler interpretation and completed RowChunk stacking decision, is in
[`docs/NEXT_SPEEDUP_ANALYSIS.md`](docs/NEXT_SPEEDUP_ANALYSIS.md). The subsequent
same-image VAE A/B and selected native INT8 ConvRot candidate are in
[`docs/VAE_INT8_SPEEDKIT_AB_2026-12-01.md`](docs/VAE_INT8_SPEEDKIT_AB_2026-12-01.md).

All qualification tests are hard-gated to CUDA 13.0, PyTorch `2.12.0+cu130`,
Triton 3.7.0, ComfyUI 0.39.0 at the pinned commit, Comfy-Kitchen 0.2.36,
and the RTX PRO 6000/SM120. SageAttention 2.2.0 is installed only for the
baseline and Sage-preserving arms; the Dense SpeedKit arm removes the Sage
override and uses Comfy-Kitchen's dense INT8 attention. The compatibility-port rule
for candidates that fail on 0.39 is documented in the assessment and
implementation notes: reproduce upstream first, diff the API/forward/patcher
contracts, then add an explicit v0.39 port with runtime evidence.

## Fixed production contract

- GPU: RTX PRO 6000 Blackwell, compute capability 12.0.
- CUDA: 13.0; PyTorch `2.12.0+cu130`; Triton 3.7.0.
- Workflow: Pika Flex MiniMax H3 I2V, 6 LCM steps, 124 frames at 24 FPS.
- LoRA: `minimax/pika_h3_flex_fl2va_v1_bf16.safetensors`, strength `1.0`.
- No Sol Attention and no alternate turbo LoRA.
- No intentional offloading.
- SageAttention remains the baseline/rollback default. The finalized Priority 1 optimized arm uses SpeedKit dense INT8.

The Pika Flex LoRA is fixed at strength `1.0`; changing it invalidates the comparison. The six-step LCM sigma schedule is also fixed. Repository examples using Turbo, Larry, FastH3, sparse attention, or another sampler are research references only.

## What is implemented

The `speedkit/` tree is the checked-out SpeedKit source with the local integration changes:

- source baseline: `Tokha233/ComfyUI-H3-SpeedKit` commit `c96d05099ef67fd4594655c51180cc929f82bccc`;

- explicit `dense_int8` and `sage` attention backends;
- fused SM120 norm/modulation/quantization, QKV/RoPE preparation, ConvRot projections, FC1 and FC2/gate epilogues;
- Sage mode reuses the native QKV kernel's BF16 Q/K/V buffer and dispatches the existing ComfyUI Sage override;
- strict source, geometry, weight-layout, kernel-manifest, hit-count and fallback checks;
- explicit experimental ComfyUI 0.39 source-hash profile;
- upstream ComfyUI 0.39 forward is retained with `release_embeddings=false`, because the original SpeedKit vendor forward cleanup is pinned to the 0.34 H3 source.
- strict ComfyStreamerH3 temporal decode, Triton RGB24 packing, pinned staging and H.264 NVENC output integration.

Dense mode removes the competing Sage node and installs SpeedKit's dense INT8 attention. Sage mode retains the Sage node and places SpeedKit around it. Neither mode changes the Pika Flex LoRA or sampler contract.

## Results

All Modal results below use ComfyUI 0.39.0, CUDA 13, the same GPU, 704×704, 124 frames, 6 steps and the same input/seed protocol.

| Configuration | Median measured time |
| --- | ---: |
| ComfyUI 0.39 Sage baseline | 18.406 s |
| SpeedKit dense INT8 | **17.030 s** |
| SpeedKit fused kernels + SageAttention | **18.151 s** |
| SpeedKit dense INT8 + native FP16 VAE, later same-image control | 17.311 s |
| SpeedKit dense INT8 + native INT8 ConvRot VAE, same image | **15.709 s** |
| SpeedKit dense INT8 + native INT8 ConvRot VAE + ComfyStreamerH3 output | **15.493 s** |
| SpeedKit fused kernels + SageAttention + native INT8 ConvRot VAE | **16.590 s** |
| MagicHour API rendering interval | **17.849 s** |

### Current retained top three

These are the three retained performance candidates, ordered by measured
complete-request median. The PyOpt INT8 VAE result is intentionally omitted
from this ranking because it was rejected as a VAE choice.

| Rank | Configuration | Median |
| ---: | --- | ---: |
| 1 | SpeedKit dense INT8 + native INT8 ConvRot VAE + ComfyStreamerH3 output | **15.492775 s** |
| 2 | SpeedKit dense INT8 + native INT8 ConvRot VAE + native `SaveVideo` | **15.709350 s** |
| 3 | SpeedKit fused kernels + SageAttention + native INT8 ConvRot VAE | **16.589912 s** |

Relative to the ComfyUI 0.39 Sage baseline at **18.406 s**, the fastest complete configuration measures **15.493 s**: **2.913 s / 15.83% lower latency**. The native-output version measures **15.709 s**, and the Sage-preserving SpeedKit + native INT8 VAE configuration measures **16.590 s**. The streaming output change was directly tested against the 15.709 s native-output configuration.

The VAE comparison used a later isolated Modal image; its **17.311 s** FP16 arm is the valid direct control for the **15.709 s** dense INT8 + native INT8 arm, a **9.25%** end-to-end reduction. The separate **16.590 s** Sage + native INT8 run establishes the fastest Sage-preserving stack. Dense SpeedKit + native INT8 VAE is now the finalized Priority 1 stack after the five-case visual/audio review documented in [`docs/QUALITY_REVIEW_2026-12-02.md`](docs/QUALITY_REVIEW_2026-12-02.md). The native INT8 change affects only the video VAE; it preserves the fixed Pika Flex LoRA, six-step schedule, and audio VAE. Sage + FP16 remains the rollback/reference path pending broader production qualification.

The ComfyStreamerH3 output-boundary A/B measured **15.493 s** median on the same dense/native-INT8 stack, **0.217 s / 1.38% lower** than the `15.709 s` native `SaveVideo` reference. It changes output decode/packing/encoding only; dense INT8 DiT, native INT8 VAE, LoRA and six-step sampling remain fixed. Audio overlap is explicitly disabled for ComfyUI 0.39 because its side-thread VAE load races the global model cache; audio remains serial and the result report records that choice.

MagicHour's five-run inference intervals were `19.729, 17.831, 17.849, 18.009, 17.427 s`: median **17.849 s**, mean **18.169 s**. MagicHour queue and download time are excluded from that field.

Important resolution distinction: MagicHour returned **720×720** for the `720p` + `1:1` request. Modal was deliberately run at **704×704**, the local 32-aligned canvas used to represent the provider's square 720p bucket. They are not the same pixel dimensions.

Raw evidence is in [`results/`](results/), with interpretation and timing boundaries in [`docs/RESULTS.md`](docs/RESULTS.md).

### Latest three-arm rerun

The three standalone Modal files were rerun on the same CUDA 13 / ComfyUI
0.39 / RTX PRO 6000 environment with **2 warmups followed by 5 measured
requests**. These are complete prompt-to-MP4 wall times; the warmups are
excluded from the statistics.

| Configuration | Mean | Median | Min–max | Difference vs rerun baseline median |
| --- | ---: | ---: | ---: | ---: |
| Sage + FP16 VAE baseline | 18.365771 s | **18.351861 s** | 18.225409–18.505467 s | — |
| Dense SpeedKit + native INT8 VAE | 15.666277 s | **15.668646 s** | 15.618317–15.708031 s | **2.683215 s / 14.6209% lower** |
| SpeedKit fused + Sage + native INT8 VAE | 16.679551 s | **16.688393 s** | 16.586342–16.776636 s | **1.663468 s / 9.0643% lower** |

The exact warmup/measured arrays and evidence are in [`docs/RESULTS.md`](docs/RESULTS.md#three-arm-rerun-two-warmups-plus-five-measured-requests), with raw JSON files under [`results/`](results/).

## Reproduce

Run local graph checks:

```bash
python3 -m unittest integration.test_pika_flex_workflow
```

Run the five-run MagicHour benchmark. Put `MAGICHOUR_API_KEY` in the environment or the workspace `.env`; never commit `.env`.

```bash
python3 integration/magichour_pika_flex_i2v_benchmark.py \
  --runs 5 \
  --result-path results/magichour_pika_flex_720p_square_5s_5runs.json
```

Run the Modal dense arm on the experimental ComfyUI 0.39 profile:

```bash
H3_SPEEDKIT_COMFYUI_PROFILE=v039 \
modal run integration/modal_pika_flex_speedkit_benchmark.py \
  --attention-backend dense_int8 \
  --warmup-runs 5 --measured-runs 5 \
  --width 704 --height 704 \
  --result-path results/pika_flex_modal_speedkit_dense_int8_v039_704_square_5warm.json
```

Run the Sage-on-SpeedKit arm:

```bash
H3_SPEEDKIT_COMFYUI_PROFILE=v039 \
modal run integration/modal_pika_flex_speedkit_benchmark.py \
  --attention-backend sage \
  --warmup-runs 5 --measured-runs 5 \
  --width 704 --height 704 \
  --result-path results/pika_flex_modal_speedkit_sage_v039_704_square_5warm.json
```

Run the three self-contained native `SaveVideo` arms with the latest rerun
protocol:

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

The Modal image builds SageAttention 2.2.0 for SM120 and SpeedKit's CUTLASS 4.5 kernels. Model files are loaded from the existing `h3-weights` Modal Volume through `snapshot_download`; the benchmark app is ephemeral and does not alter the production `h3-render` deployment.

### T2V resolution sweep and runner files

The T2V sweep measured Sage + FP16 VAE against Dense SpeedKit + native INT8
ConvRot VAE with five warmups and ten measured requests at both 704×704 and
1024×1024. Dense SpeedKit was approximately 13.3% faster by ratio at 704×704
and 13.6% faster at 1024×1024. The exact means, medians and raw records are
in [`docs/RESULTS.md`](docs/RESULTS.md#t2v-resolution-sweep-704704-and-10241024).

Individual Modal files:

- [`integration/modal_pika_flex_t2v_baseline.py`](integration/modal_pika_flex_t2v_baseline.py)
  — SageAttention + FP16 VAE benchmark control.
- [`integration/modal_pika_flex_t2v_dense_native_int8.py`](integration/modal_pika_flex_t2v_dense_native_int8.py)
  — Dense SpeedKit + native INT8 VAE benchmark arm.
- [`integration/modal_pika_flex_t2v_dense_native_int8_inference.py`](integration/modal_pika_flex_t2v_dense_native_int8_inference.py)
  — one-shot Dense SpeedKit + native INT8 VAE inference without benchmark loops.
- [`integration/modal_pika_flex_dense_native_int8_inference.py`](integration/modal_pika_flex_dense_native_int8_inference.py)
  — one-shot optimized I2V inference without benchmark loops.

The optimized runner does not install this entire Git repository as a Python
package. Modal copies this repository's `speedkit/` directory directly into
the image at `/opt/ComfyUI/custom_nodes/ComfyUI-H3-SpeedKit`, where ComfyUI
loads it as the custom node. The image then clones NVIDIA CUTLASS v4.5.0 into
`/opt/cutlass` only to compile the native SM120 kernels. It does not clone the
upstream SpeedKit repository at runtime. The native INT8 VAE is loaded from
the existing `h3-weights` Modal Volume; it is not downloaded by these runner
files.

Profile the fastest measured complete configuration with PyTorch Profiler in an isolated app. This runs five ordinary warmups and one diagnostic trace; the traced wall time is not a replacement for the unprofiled 15.493 s median.

```bash
modal run integration/modal_pika_flex_speedkit_benchmark.py \
  --attention-backend dense_int8 --video-vae-backend native_int8_convrot \
  --streaming-output --profile-e2e \
  --warmup-runs 5 --measured-runs 1 --width 704 --height 704 \
  --result-path results/pika_flex_modal_speedkit_v039_best_e2e_profile_704x704_rerun.json
```

The trace marks ComfyUI node execution, six H3 forwards, text and first-frame VAE encode inside conditioning, video/audio decode and output. The JSON records node wall time and correlated PyTorch CPU/CUDA ranges. The Chrome trace and summary remain in the existing `h3-weights` volume under `benchmark_results/profiles/`. The streaming report records NVENC background-thread timing and overlap; it must not be added to VAE decode time. The [profile interpretation](docs/E2E_PROFILE_2026-12-02.md) also gives the unprofiled output-stage medians and explains ComfyUI conditioning cache behavior.

Run the isolated Sage-preserving candidates with the same five-warmup/five-measured protocol:

```bash
modal run integration/modal_pika_flex_sage_candidates_benchmark.py \
  --candidate-variant rapid_h3_sm120 \
  --warmup-runs 5 --measured-runs 5

modal run integration/modal_pika_flex_sage_candidates_benchmark.py \
  --candidate-variant rapid_h3_int8_attention_190_strict_ab \
  --warmup-runs 5 --measured-runs 5
```

The first command tests Rapid-H3 linears with Sage. The second is an explicit
Rapid-H3 custom-INT8-attention A/B; its strict adapter rejects unsupported
shapes/masks instead of silently falling back. It is not the production
attention default.

## Repository layout

- [`speedkit/`](speedkit/) — modified SpeedKit source, native-kernel build tooling and compatibility manifest.
- [`integration/pika_flex_workflow.py`](integration/pika_flex_workflow.py) — fail-closed graph transforms.
- [`integration/modal_pika_flex_speedkit_benchmark.py`](integration/modal_pika_flex_speedkit_benchmark.py) — CUDA 13 Modal runner and evidence checks.
- [`integration/modal_pika_flex_baseline.py`](integration/modal_pika_flex_baseline.py) — standalone Modal app for the Sage + FP16 VAE baseline at 704×704.
- [`integration/modal_pika_flex_dense_native_int8.py`](integration/modal_pika_flex_dense_native_int8.py) — standalone Modal app for the measured 15.709350 s dense/native-INT8 arm.
- [`integration/modal_pika_flex_sage_native_int8.py`](integration/modal_pika_flex_sage_native_int8.py) — standalone Modal app for the measured 16.589912 s Sage/native-INT8 arm.
- [`integration/modal_pika_flex_sage_candidates_benchmark.py`](integration/modal_pika_flex_sage_candidates_benchmark.py) — isolated RowChunk and Rapid-H3 Sage-preserving qualification runner.
- [`integration/pika_flex_colab.py`](integration/pika_flex_colab.py) — `/content` Colab installer and dense/Sage native-INT8 graph adapter.
- [`integration/colab/`](integration/colab/) — paste-ready base/optimized T2V and I2V cells plus the strict extra-dependency, kernel-build and native-INT8-VAE setup cell.
- [`integration/magichour_pika_flex_i2v_benchmark.py`](integration/magichour_pika_flex_i2v_benchmark.py) — five-run API timing harness.
- [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) — code-level architecture and 0.39 port boundary.
- [`docs/RESULTS.md`](docs/RESULTS.md) — exact run arrays, medians, comparison rules and fallback evidence.
- [`docs/BEST_CONFIG.md`](docs/BEST_CONFIG.md) — selected benchmark contract, output-path A/B, evidence and reproduction.
- [`docs/E2E_PROFILE_2026-12-02.md`](docs/E2E_PROFILE_2026-12-02.md) — PyTorch stage attribution, overlap, unprofiled output timing and trace location.
