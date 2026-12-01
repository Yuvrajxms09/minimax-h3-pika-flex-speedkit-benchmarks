# Benchmark results

Run date: 2026-12-01 (Asia/Kolkata).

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
