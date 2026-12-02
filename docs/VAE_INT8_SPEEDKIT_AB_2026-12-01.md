# SpeedKit + H3 video VAE A/B, 2026-12-01

**Historical VAE comparison.** The later ComfyStreamerH3 output-path A/B
selected the same dense/native INT8 model stack with streaming output at
15.493 s median. See [the current best configuration](BEST_CONFIG.md).

## Decision

The fastest measured Pika Flex candidate at 704×704 is SpeedKit dense INT8 plus ComfyUI's native 36-block INT8 ConvRot video VAE: **15.709 s median end to end**, 2.696 s / 14.65% below the 18.406 s Sage baseline, or 17.16% faster by ratio. **Select native INT8 ConvRot for the next SpeedKit optimization and quality qualification.**

Within this VAE comparison, the second candidate is SpeedKit's fused Sage-preserving path
plus the same native INT8 ConvRot video VAE: **16.590 s median end to end**,
1.816 s / 9.87% below the Sage baseline, or 10.95% faster by ratio. This is
the fastest measured configuration that keeps SageAttention. Keep the FP16
VAE as the current production default until INT8 video and audio outputs pass
review on representative inputs. The PyOpt INT8 candidate is slower than
native INT8 and differs much more from the FP16 output on this input. Dense
INT8 attention remains an experimental A/B backend; Sage remains the
production attention default.

No megakernel decoder kernel ran in this A/B. That repository's current decoder adapter targets FastVideo's 26-block lightweight VAE and eight-step FastH3 checkpoint. This run uses the matching 36-block Comfy-Org INT8 VAE through ComfyUI 0.39. A megakernel-inspired fusion for that VAE is separate engineering work and must be qualified against the native INT8 arm.

## Fixed workload and environment

- RTX PRO 6000 Blackwell Server Edition, SM120, 96 GB; CUDA 13.0; PyTorch 2.12.0+cu130; Triton 3.7.0.
- ComfyUI 0.39.0 at `b0b743566f65daafc423b4fea8a2fbda94b3384a`; Comfy-Kitchen 0.2.36.
- Same isolated Modal image, copied SpeedKit source, first-frame image, Pika Flex LoRA at strength 1.0, LCM sampler, six sigmas/forwards, 704×704, 124 frames at 24 fps, and seeds `257954614085182` through `257954614085191` for every arm.
- Dense INT8 attention is SpeedKit's experimental attention backend. Sage remains the production default. No Sol or sparse attention, alternate LoRA, or eight-step model was used.
- Five full warmup generations and five measured generations per arm. `wall_seconds` measures request submission through completed ComfyUI output, including sampling, video and audio decode, and MP4 saving. Repeated requests use the same first-frame input, so ComfyUI can cache the image encoder after the first generation. Results describe warm repeated-input requests, not cold startup or a stream of new input images.
- All arms ran sequentially, with an isolated benchmark app and the existing `h3-weights` Modal volume. Other Modal applications were not stopped or modified.

The `speedkit/` directory is vendored with three local integration edits relative to upstream `c96d05099ef67fd4594655c51180cc929f82bccc`. The runner verifies the actual packaged source/build-input SHA-256 `353ea548d201ac4ad797e230e328bb1cb0143894179438f2aba5c4418f4fcb54` rather than treating the enclosing repository's Git commit as the SpeedKit source commit.

## Arms and measured results

| Video VAE arm | Decoder precision/path | Warmups, seconds | Measured wall times, seconds | Median | vs same-image FP16 |
| --- | --- | --- | --- | ---: | ---: |
| Native FP16 control | ComfyUI 36-block FP16 VAE | 66.117, 21.324, 17.145, 17.172, 17.172 | 17.324, 17.240, 17.410, 17.311, 17.258 | **17.311 s** | — |
| PyOpt INT8 decoder | FP16 checkpoint; runtime INT8 rowwise QKV, attention output, FFN up/down; FP16 encoder | 158.834, 20.176, 16.192, 16.542, 16.045 | 16.502, 16.056, 16.085, 16.469, 16.030 | **16.085 s** | **7.09% faster** |
| Native INT8 ConvRot | Comfy-Org 36-block INT8 ConvRot decoder; native ComfyUI encoder | 61.988, 19.719, 15.534, 15.450, 15.626 | 15.555, 15.491, 15.916, 15.728, 15.709 | **15.709 s** | **9.25% faster** |

The dense table above is the VAE A/B that established the overall fastest
stack. A separate Sage-preserving qualification used the same fixed Pika
workload, native INT8 ConvRot VAE, and SpeedKit fused kernels while retaining
SageAttention:

| Attention/DiT path | Video VAE | Warmups, seconds | Measured wall times, seconds | Median | Compared with 18.406 s Sage baseline |
| --- | --- | --- | --- | ---: | ---: |
| SpeedKit fused + SageAttention | Native INT8 ConvRot | 64.253, 20.723, 16.435, 16.379, 16.422 | 16.450, 16.590, 16.593, 16.490, 16.737 | **16.590 s** | **9.87% lower latency; 10.95% faster by ratio** |

The two complete-stack results in this historical VAE comparison are:

1. **SpeedKit dense INT8 + native INT8 ConvRot VAE — 15.709 s.** Fastest
   measured overall, but its dense INT8 attention is an experimental change
   from Sage.
2. **SpeedKit fused + SageAttention + native INT8 ConvRot VAE — 16.590 s.**
   Fastest measured Sage-preserving configuration and the relevant runtime
   reference for the production attention contract.

The current retained top-three ranking is maintained in [the handoff](HANDOFF.md)
and [the results table](RESULTS.md): ComfyStreamerH3 output is first at
15.492775 s, native `SaveVideo` is second at 15.709350 s, and this Sage +
native INT8 VAE configuration is third at 16.589912 s. The PyOpt INT8 arm is
intentionally excluded from that ranking because it was rejected by the
operator; its 16.084645 s timing remains here only as historical evidence.

The dense/native-INT8 result and Sage/native-INT8 result must not be merged
into a single additive claim. The first changes attention and VAE relative to
baseline; the second preserves Sage and changes the VAE. The baseline
comparison is a complete-stack comparison, while the same-image 17.311 s
control isolates the native VAE improvement only within the dense SpeedKit
image.

The earlier SpeedKit result was 17.030 s median in a separate image build. Against that recorded result, PyOpt is 5.55% faster and native INT8 ConvRot is 7.76% faster. The same-image control above is the primary comparator because package resolution and image contents can drift between builds.

The first PyOpt warmup includes model loading and PyTorch compilation. Its 158.834 s is not a steady-state timing. Each measured prompt had SpeedKit's strict 50-block report (`qkv=50`, `attention=50`, `norm_quant=100`, `fc1=50`, `gate=100`). PyOpt logged a decoder call on every run and `int8_decode=True`, `int8_encode=False`, `decode_fusions=True` on initialization. Its graph construction raises if the QKV/output or FFN replacement cannot be installed. The native VAE guard verified 144 INT8 ConvRot decoder linears across 36 blocks before the first generation; it checks loaded model state, not every internal GEMM backend choice.

## Output comparison on the final measured seed

All three preview MP4s contain 704×704 H.264 video, 124 frames at 24 fps, and AAC audio. On final seed `257954614085191`, comparing encoded RGB video frame by frame against the same-image FP16 control:

| Candidate | PSNR, all components | SSIM, all components |
| --- | ---: | ---: |
| PyOpt INT8 decoder | 24.51 dB | 0.8647 |
| Native INT8 ConvRot | 46.41 dB | 0.9908 |

These metrics include the changed I2V VAE encoding path, denoising response, video decoding, and H.264 compression. They are **not** isolated VAE reconstruction measurements or a perceptual quality score. The middle frame comparison is saved at `results/previews/vae_comparison_frame60.png` (left: FP16, middle: PyOpt, right: native INT8). PyOpt's output differs visibly more in tone and detail. The native INT8 result is close on this sample, but one input is insufficient for production approval. Audio quality was not scored.

The Hivemind community archive has supportive but mixed feedback. Kijai reported `0.35% output error, 61.1 dB PSNR` for an INT8 ConvRot VAE comparison; another user reported no noticeable difference and much faster output. These are separate workloads and cannot replace our Pika Flex quality check. Earlier users also reported black video in some ComfyUI versions and multistage workflows; one failure was traced to an unrelated cache custom node. Our pinned ComfyUI 0.39 run produced valid video, but that does not establish correctness for every input. [Kijai's comparison](https://discord.com/channels/1076117621407223829/1532625331960152124/1534690072115548170), [user quality report](https://discord.com/channels/1076117621407223829/1532625331960152124/1557963388087308461), [multistage failure report](https://discord.com/channels/1076117621407223829/1532625331960152124/1534983857848324187), [cache-node diagnosis](https://discord.com/channels/1076117621407223829/1532625331960152124/1535388951706206339).

The preview files are local at `results/previews/native_fp16_control_704x704.mp4`, `results/previews/pyopt_int8_decoder_704x704.mp4`, and `results/previews/native_int8_convrot_704x704.mp4`. Media files are Git-ignored; the JSON timing/evidence files are tracked separately:

- `results/pika_flex_modal_speedkit_v039_dense_int8_native_fp16_control_704x704.json`
- `results/pika_flex_modal_speedkit_v039_dense_int8_pyopt_int8_decoder_704x704.json`
- `results/pika_flex_modal_speedkit_v039_dense_int8_native_int8_convrot_704x704.json`
- `results/pika_flex_modal_speedkit_v039_sage_native_int8_convrot_704x704.json`

## Implementation and provenance

- `integration/pika_flex_workflow.py` applies a single explicit VAE change after the existing SpeedKit graph transformation. Both I2V first-frame encoding and output video decoding consume the selected video VAE. The audio VAE, LoRA, scheduler, and SpeedKit nodes remain fixed.
- `integration/modal_pika_flex_speedkit_benchmark.py` downloads only missing files with Hugging Face `snapshot_download`, preflights node registration/checkpoint structure, and saves variant-specific results and previews. The native INT8 checkpoint is `Comfy-Org/MiniMax-H3` revision `4b53a35191437de05370da548e59aeabe2a5a09a`, file `vae/minimax_h3_video_vae_int8_convrot.safetensors` (2,811,065,184 bytes). It is stored in the existing Modal volume, not Git.
- `integration/nodes/h3_vae_guard/__init__.py` rejects a wrong or dequantized native VAE: all four decoder linears per block must be INT8 ConvRot with FP32 per-output-row scales and 256-wide rotation groups.
- PyOpt source is pinned at `5face9697f0170c4e67a39f3728cc8da3f6607e7`. `integration/patches/pyopt_kitchen_0236.patch` changes its exact Kitchen guard from 0.2.34 to 0.2.36 and carries the loader cache namespace used by the graph. The 0.2.36 public INT8 functions and private `cutlass_int8_dequant` entry point are checked on CPU before GPU scheduling. The original MiniMax `FL2VA/video_vae` code/config is downloaded from revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`; PyOpt quantizes the existing FP16 VAE checkpoint on load, so there is no separate PyOpt INT8 checkpoint.
- PyOpt's newest `norm1_quant` specialization is gated upstream to Torch 2.11 and Triton 3.6 and therefore is **not enabled** in this Torch 2.12/Triton 3.7 run. Other decoder fusions were configured with `decode_fusions=True`; individual fusion kernel hit counts were not captured. Do not attribute this result to the gated specialization.

Run each arm from the repository root with:

```bash
modal run integration/modal_pika_flex_speedkit_benchmark.py --video-vae-backend native_fp16 --width 704 --height 704 --warmup-runs 5 --measured-runs 5 --result-path results/fp16_control.json
modal run integration/modal_pika_flex_speedkit_benchmark.py --video-vae-backend pyopt_int8_decoder --width 704 --height 704 --warmup-runs 5 --measured-runs 5
modal run integration/modal_pika_flex_speedkit_benchmark.py --video-vae-backend native_int8_convrot --width 704 --height 704 --warmup-runs 5 --measured-runs 5
```

## Next qualification

For a production decision, compare native INT8 ConvRot against FP16 across representative faces, motion, dark scenes, fine textures, and audio at the same seeds and inputs. Keep the SpeedKit and VAE arms isolated until the quality gate passes. If a megakernel-inspired decoder port is pursued, target the native 36-block ComfyUI VAE, account for ComfyUI's interleaved QKV layout, RoPE table, INT8 attention path and model patcher, and require block-level numerical checks plus the same 5+5 end-to-end benchmark. The existing 26-block FastVideo swap is not a drop-in kernel for this graph.
