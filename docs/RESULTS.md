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
