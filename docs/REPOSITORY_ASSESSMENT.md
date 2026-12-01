# MiniMax H3 Pika Flex optimization assessment

Status: authoritative repository triage and optimization plan as of 2026-12-01.

The current incremental plan beyond SpeedKit and the existing RTX PRO 6000
stage breakdown are in [`NEXT_SPEEDUP_ANALYSIS.md`](NEXT_SPEEDUP_ANALYSIS.md).

The consolidated handoff, including exact timings, tried candidates, rejected
stacking combinations and the current selected configuration, is in
[`OPTIMIZATION_STATUS.md`](OPTIMIZATION_STATUS.md).

This document records what each checked-out H3 repository is useful for, what its published measurements actually prove, and what can realistically improve the fixed Pika Flex I2V workload. It is deliberately separate from the benchmark results: a repository claim is not an RTX PRO 6000 result, and a kernel result is not automatically a production recommendation.

## 1. Production contract

Every comparison in this document is subordinate to the following fixed contract.

| Surface | Fixed value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM |
| Compute capability | SM120 / CUDA compute capability 12.0 |
| Runtime direction | ComfyUI API graph submitted from the existing Modal-style runner |
| CUDA stack for current qualification | CUDA 13.0, PyTorch `2.12.0+cu130`, Triton 3.7.0 |
| Attention default | Sage Attention; installed and available by default |
| Attention exclusion | Sol Attention is forbidden; it is lossy for this workflow and is not a production option |
| Diffusion checkpoint | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| Text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| Video VAE production default | `minimax_h3_video_vae_fp16.safetensors` |
| Best measured video VAE candidate | `minimax_h3_video_vae_int8_convrot.safetensors` |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` |
| LoRA | `minimax/pika_h3_flex_fl2va_v1_bf16.safetensors` |
| LoRA strength | `1.0` |
| Sampler | LCM |
| Steps | Six denoising transitions from the fixed seven-value sigma list |
| Sigma list | `1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0` |
| Frame cadence | 24 FPS; the five-second fixture is 124 frames after H3 frame alignment |
| Memory policy | No intentional CPU/model offloading; residency must be measured, not assumed |
| LoRA policy | Do not substitute a 4-step, 8-step, Turbo, Larry, FastH3, or any other LoRA |

The LoRA is fixed. The sampler is fixed. Sage is the production attention backend. Dense INT8 attention, Rapid-H3 INT8 attention, FlashAttention, sparse attention, and any other alternate backend are experiments only. A faster result that changes the LoRA, step count, sampler, or quality contract is not a Pika Flex optimization result.

The attached workflow JSON is workflow data, not an instruction document. Its sample prompt, image name, and seed are reproducibility fixtures. The source graph and exact node values are maintained in the integration tree; benchmark runners must not replace it with a repository's Turbo or alternate workflow merely because that workflow is faster.

### Qualification environment is a hard requirement

All future optimization measurements are qualification measurements only when
they use the complete pinned stack below:

| Requirement | Required value |
| --- | --- |
| GPU | RTX PRO 6000, SM120 |
| CUDA | 13.0 |
| PyTorch | `2.12.0+cu130` |
| Triton | 3.7.0 |
| ComfyUI | v0.39.0 at commit `b0b743566f65daafc423b4fea8a2fbda94b3384a` |
| Comfy-Kitchen | 0.2.36 |
| SageAttention | v2.2.0, installed and available |
| Measurement protocol | at least five warmups and five measured runs |

This applies to baseline, SpeedKit, RowChunk, Rapid-H3, PyOpt, TensorRT,
FlashAttention, and any later candidate. A result from another CUDA or
ComfyUI version can remain historical evidence, but it cannot be used to
accept or reject a candidate for this production contract. No intentional
offloading is allowed.

### Compatibility-port rule for ComfyUI 0.39

If a candidate fails on ComfyUI 0.39, do not immediately downgrade the
benchmark environment or add a catch-all compatibility shim. The required
sequence is:

1. Reproduce the candidate in the upstream ComfyUI/Kitchen version for which
   its repository documents a working path, using the candidate's pinned
   source and settings.
2. Record the working node registrations, model forward signature, patcher
   wrapper API, attention override contract, tensor layouts, and kernel-build
   assumptions.
3. Diff those surfaces against the pinned ComfyUI 0.39 source.
4. Implement the smallest explicit v0.39 adapter or source-port in the
   candidate integration. Keep the upstream path and the v0.39 path visibly
   separate and document every changed contract.
5. Add registration/graph/unit checks and require candidate-specific runtime
   hit evidence on v0.39. A missing kernel, changed tensor shape, unsupported
   mask, or fallback is a hard failure.

The runner must report the exact ComfyUI commit, candidate commit, package
versions, and adapter/source hash. It must never silently downgrade to v0.34,
fall back to baseline/Sage/SDPA, or label an unpatched upstream path as a
v0.39 qualification result.

## 2. What the workload costs

Rapid-H3's profiler is useful for prioritization even though its headline render uses a different recipe. Its per-step attribution is approximately:

| Surface | Share reported by the profiler |
| --- | ---: |
| Attention | 56% |
| Pre-attention preparation | 12% |
| Post-attention / projections and feed-forward work | 31% |

This is why the best opportunities are not limited to VAE decoding. The high-value path is the six-step DiT loop: attention, QKV/RoPE preparation, ConvRot projections, norm/modulation/quantization, and FC1/FC2/gated-residual epilogues. VAE work is still useful, but it can only improve the VAE portion of end-to-end time.

The current same-stack RTX PRO 6000 measurement confirms the scale of the opportunity:

| ComfyUI 0.39 arm | Median wall time |
| --- | ---: |
| Sage baseline | 18.406 s |
| SpeedKit fused kernels + Sage | 18.151 s |
| SpeedKit fused kernels + dense INT8 attention | 17.030 s |

The later same-image VAE A/B selected **SpeedKit dense INT8 plus the native
36-block INT8 ConvRot video VAE** as the model stack: 15.709 s median with
native output versus 17.311 s for the same-image native FP16 control, a 9.25%
reduction. The ComfyStreamerH3 output path on that stack measured **15.493 s**
median, 1.38% below the native-output reference, and is the fastest measured
complete configuration.
Relative to the 18.406 s Sage baseline, it is 14.65% lower wall time, but that
comparison changes both attention and video VAE. Sage remains the production
attention default and FP16 remains the production VAE default until the
broader quality gate passes. See [`RESULTS.md`](RESULTS.md) and
[`OPTIMIZATION_STATUS.md`](OPTIMIZATION_STATUS.md).

The dense INT8 arm is 7.47% below Sage on this workload. The Sage-preserving SpeedKit arm is 1.38% below the baseline. Both runs used CUDA 13, the same RTX PRO 6000 target, the same Pika Flex LoRA and six-step graph, five warmups, and five measured runs. This is the strongest direct evidence in this project; it does not authorize changing the production default because the dense arm replaces Sage and visual/temporal parity remains a separate gate.

## 3. Repository-by-repository assessment

### Direct optimization candidates

| Candidate | Repository evidence | What it targets | Realistic Pika E2E expectation | Disposition |
| --- | --- | --- | ---: | --- |
| Rapid-H3 fused SM120 linears | GB10 reports a 1.73× full-render result, but that number combines custom INT8 attention, different recipes, and VAE changes. Its profiler attributes 56% of each step to attention, 12% to pre-attention, and 31% to post-attention work. | Fused norm/modulation/quantization, QKV preparation, ConvRot INT8 GEMMs, SwiGLU and gated-residual epilogues; optional custom attention and VAE paths. | **5–15%** for the Sage-preserving linear/fusion subset. | High-value port/reference; qualify on SM120. Keep custom attention as A/B only. |
| SpeedKit fused kernels | RTX 5090 measurements report 6.49% lower DiT time and 6.72% lower full-cycle time with the same INT8 VAE. Its public 13.19% result uses Larry/eight-step workflow assumptions. | SM120 ConvRot GEMMs, fused norm/modulation/quantization, QKV/RoPE preparation, dense INT8 attention, FC1/FC2/gate epilogues, optional VAE/output kernels. | **4–10%** for a compatible Pika port; direct measurements are 7.47% with dense INT8 attention and 1.38% with Sage preserved. | **Measured and selected as the DiT base.** Native INT8 ConvRot VAE and ComfyStreamerH3 output on its dense arm are the current fastest measured complete path. Dense attention remains A/B only. |
| Native ComfyUI INT8 ConvRot VAE | Matching Comfy-Org 36-block MiniMax H3 VAE; CPU and in-graph structure checks passed. Same-image A/B: 17.311 s FP16 control → 15.709 s native INT8. | Native INT8 ConvRot QKV, attention-output, FFN-up and FFN-down decoder linears; FP16 encoder path. | **9.25% E2E** within the later dense SpeedKit image; bounded by VAE share. | **Selected best measured VAE candidate.** Broader video/audio quality qualification remains. |
| INT8 RowChunk | GB10 result: 751.5 s → 674.6 s for a two-stage graph (10%); the first stage alone improved 315 s → 230 s (27%), while the second improved only about 4%. The repository reports bit-identical output. | Row-chunked INT8 TensorWise/ConvRot linear GEMMs, primarily QKV and large projection calls. | **0–10%, likely 2–8%** on this single-stage Pika graph. | Safest first isolated DiT experiment because it preserves Sage, LoRA, sampler, and arithmetic. Must verify nonzero splits on SM120. |
| PyOpt FP16/INT8 VAE | Repository reports VAE-only improvements on another RTX PRO 5000 workload. Our PyOpt INT8 arm measured 16.085 s versus 17.311 s same-image FP16, slower than native INT8 and farther from FP16 on the compared output. | PyTorch/Triton VAE fusions, tile batching, compile path, FP16 decoder and optional runtime INT8 decoder. | **Measured: 7.09% E2E** for the tested INT8 decoder; native INT8 is 9.25% faster than the same control. | Implemented as a comparison arm; not selected. Its Torch 2.12/Triton 3.7 run did not enable the upstream Torch 2.11/Triton 3.6 `norm1_quant` specialization. |
| PyOpt fixed-shape CUDA Graph | The graph boundary captures only a fixed video-VAE decoder tile. There is no repository evidence for a large standalone full-workflow gain. | CUDA Graph replay for the fixed decoder tile after compilation. | **Usually <1–3%** E2E. | Low-risk experiment after PyOpt FP16 works. It is not a DiT graph capture. |
| TensorRT VAE | The strict same-tile comparison records PyOpt encode+decode at `23.420 s` versus TensorRT at `26.237 s`; TensorRT was slower overall and particularly slower on encode. | TensorRT encoder and decoder engines for the video VAE only. It does not replace the H3 transformer or attention. | **0% or a regression until a new RTX PRO 6000-specific build proves otherwise.** | Qualification-only. Requires real encoder and decoder ONNX inputs, fixed-profile engine builds, deserialization, and reconstruction tests. |
| FlashAttention | Rapid-H3 H3 attention data shows FlashAttention slower than its optimized Sage-style INT8 variants at long H3 sequence lengths. Generic FlashAttention numbers do not establish an H3 win. | Alternate dense attention kernel. | **Uncertain; currently more likely neutral or regressive.** | Strict Sage A/B only. No masks or unsupported H3 shapes may silently fall back. |
| BSAI / Spark-H3 | The repository implements adaptive block-sparse attention and includes SM120 packages/diagnostics; it can reblock similar tokens and reweight tail tokens. | Algorithmic sparse attention and token/block selection, not merely a drop-in dense kernel. | **Potentially material, but not a pure-kernel expectation and quality risk is unresolved.** | Research only until fixed-seed quality, temporal consistency, and prompt/reference behavior match Sage. |
| LightVAE | Provides compact/efficient VAE research and H3-related implementations. | Alternate VAE architecture/path. | **Unknown; 0–5% until exact H3 parity is demonstrated.** | Only test if it consumes the exact H3 VAE contract and passes reconstruction/audio/video quality gates. |
| TARA-H3 | Focuses on temporally aligned reference attention and reference-video workflows. | Ref2VA/reference conditioning and temporal alignment. | **Not applicable to the first-frame Pika I2V baseline.** | Keep as a reference for other modes, not a first-line Pika speed optimization. |

### Rapid-H3: what is safe to reuse

The useful production-compatible portion is the Sage-preserving linear/fusion path:

- fused RMSNorm, modulation, and row quantization;
- QKV preparation, including Q/K normalization and RoPE preparation;
- INT8 ConvRot row-scaled GEMMs for QKV, output projection, FC1, and FC2;
- SwiGLU and gated-residual epilogues;
- per-step timing, shadow execution, and numerical-quality comparison tooling.

The headline `378 s → 219 s` result is not a Pika Flex result. It uses an eight-step Turbo workflow and custom INT8 attention. It must not be cited as the expected speedup for the fixed six-step Sage graph. The custom Rapid-H3 attention kernel is a separate A/B candidate because it changes the attention backend.

### SpeedKit: what is safe to reuse

SpeedKit is the most relevant complete ComfyUI kernel package in the folder. Its target surfaces map directly to the requested work:

- SM120 ConvRot GEMMs;
- fused norm/modulation/quantization;
- QKV and RoPE preparation;
- dense INT8 attention;
- FC1 and FC2/gate epilogues;
- optional video-VAE/output path.

The released recipe is built around RTX 5090 D v2, Kitchen 0.2.36, a pinned ComfyUI H3 revision, Larry v4 and eight steps. Its public 19.31 s → 16.76 s result is therefore evidence of implementation potential, not a Pika Flex production number. The current project port deliberately retains the Pika LoRA and six-step graph. Dense mode removes the competing Sage patch only inside the explicit dense A/B arm; Sage mode retains Sage and uses SpeedKit around it.

### Candidate ownership and combinability

The graph transforms are intentionally isolated. RowChunk and Rapid-H3 both
own the INT8 DiT linear dispatch path, and SpeedKit owns the same path plus
its fused block/runtime dispatch. Stacking them would risk double wrapping,
double quantization, or one patch bypassing the other; the qualification
runner rejects those combinations before starting a GPU job.

| Combination | Decision | Reason |
| --- | --- | --- |
| RowChunk + SpeedKit dense/Sage | Forbidden | Both patch INT8 DiT linear dispatch. |
| RowChunk + Rapid-H3 linears | Forbidden initially | Both patch QKV/MLP linear calls; isolate ownership first. |
| Rapid-H3 Sage-preserving linears + SpeedKit | Forbidden | Both patch fused QKV/projection/MLP surfaces. |
| Rapid-H3 `int8_rot` linears + Sage | Supported candidate | Rapid patches linears and leaves the existing attention backend in place; this project intentionally keeps Sage. |
| RowChunk/Rapid-H3 + PyOpt FP16 VAE | Potentially composable | Different surfaces, but only after each isolated candidate passes. |
| Any candidate + Sol or alternate LoRA | Forbidden | Violates the fixed production contract. |

Rapid-H3 does not inherently require Sage for its `int8_rot` linears. Sage is
required in this project because SageAttention is the fixed production
default; Rapid-H3 custom INT8 attention remains a separate explicit A/B path.

### RowChunk: why it remains a good early test

RowChunk is attractive because its claimed mechanism is narrow: split large INT8 TensorWise GEMM row ranges so the backend selects a better kernel. It does not change attention semantics, LoRA weights, sigma schedule, or arithmetic. The 27% first-stage result is not transferable because it came from a different two-stage, low-resolution workload with a different token shape. The relevant acceptance test is whether the Pika graph logs a nonzero split count and improves the complete fixed-shape request without output drift.

The RowChunk stacking decision is complete for the current SpeedKit build.
RowChunk is not an extra optimization inside SpeedKit. It is a competing
linear-dispatch implementation that may touch some of the same QKV and
projection calls. SpeedKit already optimizes those surfaces with its own fused
SM120 kernels; RowChunk instead changes the row decomposition presented to the
INT8 GEMM backend. The two mechanisms are therefore conceptually different
but operationally overlapping. They must be measured as isolated alternatives
until a deliberate, source-level composition is proven safe; the current
qualification policy forbids stacking them.

### PyOpt and TensorRT: VAE-only scope

PyOpt and TensorRT do not optimize the transformer. They optimize the video VAE encode/decode boundary:

- PyOpt's best published numbers are separate encoder and decoder modes; they cannot be added as a single measured encode+decode total.
- PyOpt FP16 is the first candidate because it avoids the extra VAE quantization error of INT8 modes.
- TensorRT is not automatically faster. The same-tile evidence currently favors PyOpt by 10.74% overall.
- Pika I2V needs both VAE directions: the first frame is encoded before denoising, and the final latent is decoded. A decoder-only TensorRT file is insufficient for the I2V graph.
- TensorRT is not a transformer engine in this project. It does not replace DiT, Sage, the Pika LoRA, the sampler, or the six-step loop.

The pasted Reddit report's “1.7×” claim is a VAE claim, not a fixed Pika end-to-end benchmark. The useful interpretation is that VAE work may reduce a bounded stage; it cannot remove the six DiT transitions.

## 4. Profiling, systems, and native-runtime repositories

These repositories are useful for measurement or long-term architecture. They are not drop-in replacements for the current ComfyUI graph.

| Repository | Optimization or evidence it contributes | Current use |
| --- | --- | --- |
| `h3-megakernel` | CUDA megakernel fusion boundaries, stage contracts, RTX PRO 6000 measurements, and explicit no-host-offload experiments. | Use to identify fusion opportunities and compare launch overhead; do not replace the graph yet. |
| `minimax-h3-gb300-ebpf` | GB300/SGLang profiling, eBPF launch tracing, PMU/C2C observations, and benchmark metadata discipline. | Use for profiler methodology and hotspot attribution. GB300 probes are not an RTX PRO 6000 binary or kernel package. |
| `Miroxen` | C++/CUDA H3 engine, native attention/GEMM ideas, and HTTP/service harnesses. | Native-runtime reference; not a ComfyUI node. |
| `phobos-stream` | Streaming execution and memory-stage organization. | Inspect stage boundaries; its memory-saving focus is less valuable on a 96 GB card with no-offload policy. |
| `native-video-inference` | Rust/CUDA serving, persistent prepared weights, explicit workspace, stage timing, and native extension structure. | Long-term alternate runtime and serving reference; check its license before use beyond inspection. |
| `minimax-deploy` | CUDA-only C/C++ deployment and scheduling ideas. | Native-runtime reference. |
| `h3-spark.c` | Small native C/CUDA H3 implementation and kernel organization. | Native-runtime reference; not a direct ComfyUI integration. |
| `H3-omni` | Native C/CUDA/Metal H3 execution, FastH3 and live/streaming concepts. | Architectural reference; its alternate recipes are outside the fixed contract. |
| `mmh3` | Standalone Rust H3 inference and scheduling. | Alternate-runtime reference. |
| `vidinfer` | Python/C++/CUDA inference scheduling, CUDA extensions, persistent sessions, and per-stage timing. | Useful for future runner design and timing discipline; not a drop-in graph patch. |
| `h3-engine` | Experimental H3 engine prototype. | Research only; README explicitly says not to use as the current path. |
| `minimax-h3-guide` | CUDA 13, Sage, Kitchen, and H3 deployment notes. | Cross-check installation and version coupling; ignore its alternate Sol/Turbo recipes. |

### GB300 versus RTX PRO 6000

GB300, GB200, and RTX PRO 6000 are all Blackwell-family systems, so GB300 work is relevant for concepts, profiler layout, and kernel design. It is not sufficient evidence for RTX PRO 6000 performance. The systems differ in SM target, memory system, clocks, host interconnect, topology, and launch behavior. GB300/eBPF probes that depend on Grace/GB300 interfaces must not be installed or reported as RTX PRO 6000 kernel support. Every performance claim must be rebuilt or remeasured for SM120.

## 5. Deployment and packaging references

### ComfyStreamerH3 assessment

The checked-out `comfystreamerh3` repository is a serious SM120/ComfyUI
runtime reference, but its benchmark path is a different workload: FastH3 V2,
an eight-step pruned INT8 ConvRot checkpoint, VSA, a Qwen3-VL 4B FP8 text
encoder plus ClipProj, and ComfyUI 0.36/Kitchen 0.2.34. Those recipe changes
are intentionally excluded from the fixed Pika Flex qualification.

The useful pieces are:

| Component | What the repository actually does | Relevance to fixed Pika Flex |
| --- | --- | --- |
| Fused FP4 MLP | Requantizes the loaded 50-block H3 `fc1`/`fc2` path to native Comfy NVFP4 and fuses SwiGLU preprocessing into the FC2 input. It requires native NVFP4 support and fails closed; it is not a generic BF16/INT8 kernel. | High-performance research reference, but not a drop-in for the current Pika BF16 LoRA/INT8-ConvRot DiT. Applying it would change transformer precision and likely the numeric/quality contract. |
| Tiled VAE streaming | Streams finalized temporal decoder tiles into a bounded encoder queue, using pinned GPU→CPU staging and optional NVENC overlap. It also caches decoder metadata and reuses selected buffers. | Potentially useful after the native 36-block INT8 VAE path is qualified. It targets decode/output overlap and memory traffic, not the six DiT forwards. |
| Kitchen VAE adapters | Adds explicit INT8 input norm/activation/residual and FP16 convolution/linear gates around native H3 VAE modules, with per-feature execution/skip reports. | Useful as a design reference for a clean, fail-closed native VAE adapter. It must be tested against the current ComfyUI 0.39/Kitchen 0.2.36 stack; the repository is pinned to 0.2.34 and ComfyUI 0.36. |
| ClipProj | Replaces the 32B text encoder with Qwen3-VL 4B plus a trained ClipProj MLP. | Not compatible with the fixed Pika graph without changing conditioning weights and semantics. It is a model replacement, not a transparent optimization. |
| Decoder CUDA graph/cache | Provides fixed-shape decoder-tile replay, metadata caching and bounded temporal tile plans. | Candidate only for the fixed native VAE tile after quality and correctness qualification. It cannot capture the full dynamic Pika DiT graph. |

The repository's own benchmark is not an E2E comparison for this project: it
reports 17.3–17.5 seconds for 15.08-second, 448×256 FastH3 output on an RTX
5090, with four-step VSA and a different checkpoint. The numbers must not be
compared with the 15–18-second five-second Pika runs.

The best porting order from this repository is therefore:

1. Reuse its bounded tiled decode/NVENC overlap ideas only after the native
   Pika INT8 VAE is qualified.
2. Compare its Kitchen VAE feature gates against the current 36-block VAE,
   one feature at a time, with explicit executed/skipped counters.
3. Do not port the FP4 MLP or ClipProj into production unless the model,
   conditioning and precision contract are deliberately changed and
   requalified.
4. Keep VSA, four/eight-step FastH3 schedules and the pruned FastH3 checkpoint
   outside the Pika benchmark.

| Repository | Useful part | What must be ignored for this project |
| --- | --- | --- |
| `comfyui-h3-colab` | CUDA 13/Blackwell dependency staging, persistent environment snapshots, model-volume layout, and warm-start deployment ideas. | Its one-click workflow and 8-step/Turbo defaults. |
| `minimax-h3-colab-96gb-fast` | 96 GB high-VRAM deployment, residency and model-volume organization. | Its FastH3/VSA/Sol/Turbo presets and alternate LoRAs. |
| `comfyui-h3` | SageAttention SM120 image construction, pinned ComfyUI deployment, and image/Volume separation. | Its optional Sol-Attention path. |
| `ComfyUI-H3VAE_TRT` | VAE loader/compiler integration shape. | Windows-oriented assumptions, missing ONNX exporter/artifacts, and any claim that it optimizes the transformer. |

The production-like runner is still a ComfyUI API submission. SpeedKit is the component that requires Comfy-Kitchen; the baseline workflow itself does not become a SpeedKit workflow merely because the package is present. For benchmark isolation, the current v0.39 Modal image used the same CUDA 13/Torch/Kitchen stack for both Sage and SpeedKit arms, while the Sage arm retained Sage and did not install the SpeedKit model patch.

## 6. Parked or excluded repositories

| Repository/path | Decision | Reason |
| --- | --- | --- |
| `Project-MiniMax-H3-Sol-RT` | Excluded | Sol Attention / RT-core path; violates the no-Sol production constraint. |
| `ZenAttention` | Parked | Does not currently implement the H3/Pika attention and cache contract. Revisit only if an H3 adapter is implemented and independently qualified. |
| `strix-halo-engine-lab` | Removed from active folder | Primarily AMD/heterogeneous-engine work; not a useful RTX PRO 6000 production path. |
| `minimax-h3-seed-hunter-cuda-x64` | Removed from active folder | Windows portable runtime and alternate GGUF/FP8 path; not the fixed ComfyUI/Pika runtime. |
| `minimax-h3-cuda` | Removed from active folder | Windows portable runtime and alternate GGUF/FP8 path; not the fixed ComfyUI/Pika runtime. |

Sparse attention, token pruning, Sol Attention, alternate sampling, alternate LoRAs, and native runtimes may be interesting research, but none may silently become part of the production baseline.

## 7. Remaining optimization work, in priority order

### P0: preserve the measurement contract

1. Keep the exact Pika Flex graph, model hashes, LoRA hash, six sigmas, LCM sampler, frame count, and Sage baseline fixed.
2. Run one GPU request at a time on the RTX PRO 6000.
3. Separate cold startup, first exact request, warmup requests, steady end-to-end wall time, ComfyUI execution time, and per-stage CUDA/event timings.
4. Log GPU name/capability, CUDA/Torch/Triton/Kitchen versions, ComfyUI commit, kernel source/build hashes, model residency, peak VRAM, and all fallback reasons.
5. Compare output video/audio, temporal stability, and prompt/reference behavior. A timing improvement without quality evidence is not production-ready.

### P1: finish the production-compatible DiT candidates

1. **SpeedKit and native INT8 VAE quality gate.** The fastest measured complete request is 15.493 s at 704×704 with ComfyStreamerH3 output on SpeedKit dense INT8 plus native INT8 ConvRot VAE. Its native-output control is 15.709 s; the direct same-image FP16 VAE control for that model stack is 17.311 s. Attention, VAE and output quality gates remain before treating the full path as production-ready.
2. **Rapid-H3 Sage-preserving linears.** The first isolated 576×1024 run measured 22.666 s median with 250 `int8_rot` linears patched and Sage preserved. The remaining work is per-surface attribution and quality comparison against the native Sage graph; do not stack with RowChunk or SpeedKit.
3. **RowChunk sweep.** Test 1024, 2048 and 4096 row thresholds. Require logged nonzero splits, stable output hashes where promised, and a complete E2E result. Disable it if the target token shape does not trigger useful splits. Do not stack it with SpeedKit or Rapid-H3 during qualification.
4. **Reduce non-DiT overhead.** The existing RTX PRO 6000 megakernel profiler already separates text encoding, DiT, video and audio decode for its own FastH3 recipe. Use those records to prioritize FP16 PyOpt and SpeedKit's output path, then measure the selected candidate on the fixed Pika graph. The external stage shares are not Pika timings.

### P2: qualify alternate attention, still without Sol

1. **Dense INT8 attention.** It is part of the current 15.493 s fastest measured complete path and remains a backend change. Run fixed-seed quality and temporal/audio checks before considering any deployment experiment. Sage remains the default.
2. **Rapid-H3 INT8 attention.** The strict 576×1024 A/B measured 21.762 s median versus 22.666 s for the Sage-preserving Rapid arm (3.99% lower wall time), with 3,000 logged custom dispatches and no fallback. This remains performance-only evidence; compare visual/temporal/audio quality before any deployment consideration. Keep Sage as the default and report its kernel hits separately.
3. **FlashAttention.** Use the strict H3 adapter only for the exact supported self-attention shape. A mask, unsupported sequence/layout, missing kernel, or execution error must be a hard failure—not a silent Sage, SDPA, or PyTorch fallback.
4. **BSAI/Spark-H3.** Excluded from the current work queue because it uses sparse attention, which this production contract rules out.

### P3: VAE and graph-boundary work

1. **Native INT8 ConvRot VAE quality and stability.** Repeat across representative faces, motion, dark scenes, fine textures and audio with the fixed Pika graph. Check for black frames, temporal drift and audio corruption. The first A/B passed valid-output and structure checks, but one input is not enough.
2. **Native VAE fusion work inspired by megakernel.** Target the matching 36-block ComfyUI VAE and preserve its tensor layout and arithmetic contract. The existing 26-block FastVideo decoder is not reusable as a drop-in.
3. **Precision-preserving output path.** Measure SpeedKit's optional RGB8, pinned-transfer and bounded-export path separately. Preserve color, frame order, audio synchronization and file completion.
4. **Fixed-shape CUDA Graph.** Capture only a proven fixed decoder tile after the native/PyOpt path is independently qualified. Report compile, capture and replay separately; any shape failure must abort the requested variant.
5. **TensorRT VAE.** Obtain or produce exact encoder and decoder ONNX files, build Linux/SM120 fixed-profile engines and compare against the native INT8 and FP16 paths. Do not assume TensorRT wins because it is TensorRT.

### P4: architectural work

Native megakernel or non-ComfyUI runtimes could reduce Python scheduling and kernel-launch overhead, but they require reimplementing the complete Pika contract: first-frame I2V conditioning, fixed LoRA application, six manual sigmas, LCM sampler, video/audio VAE behavior, and output semantics. This is a separate product/runtime project, not a safe incremental optimization.

## 8. Acceptance rules and fail-closed behavior

An optimization candidate is accepted for further work only if:

- the target GPU is actually RTX PRO 6000 / SM120;
- the Pika Flex LoRA and strength are unchanged;
- the six-step LCM schedule is unchanged;
- Sol Attention is absent;
- no intentional CPU/model offloading is introduced without being declared;
- the intended kernel/backend hit counts are present;
- fallback/error lines are absent or explicitly accounted for;
- output dimensions, frame count, audio, and file validity are correct;
- quality and temporal behavior are compared against the Sage baseline;
- cold, warmup, and steady timings are reported separately.

Missing Sage in the production baseline is a deployment failure. Missing SpeedKit/Rapid-H3/FlashAttention/TensorRT assets in an experimental variant is a variant failure. None of these conditions may silently execute the baseline while the run is labeled optimized.

## 9. Evidence index

- [`README.md`](../README.md) — concise benchmark and repository entry point.
- [`docs/RESULTS.md`](RESULTS.md) — raw current Modal arrays and timing boundaries.
- [`docs/IMPLEMENTATION.md`](IMPLEMENTATION.md) — SpeedKit 0.39 integration boundary and strict runtime evidence.
- [`integration/pika_flex_optimization_manifest.json`](../integration/pika_flex_optimization_manifest.json) — pinned candidate settings and repository commits.
- [`integration/pika_flex_workflow.py`](../integration/pika_flex_workflow.py) — graph contract and isolated transforms.
- [`results/`](../results) — machine-readable benchmark evidence.
- `ComfyUI-H3-SpeedKit` source: <https://github.com/Tokha233/ComfyUI-H3-SpeedKit>
- `Rapid-H3` source: <https://github.com/jeet0733/Rapid-H3>
- `ComfyUI-H3-Int8RowChunk` source: <https://github.com/barkeslim-ops/ComfyUI-H3-Int8RowChunk>
- `ComfyUI-H3VAE-PyOpt` source: <https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt>
- `ComfyUI-H3VAE_TRT` source: <https://github.com/Windowsislamicgroup6102/ComfyUI-H3VAE_TRT>
- `BSAI-ComfyUI-Spark-H3` source: <https://github.com/xm6018924/BSAI-ComfyUI-Spark-H3>
- pasted Reddit report supplied in the workspace: `/Users/yuvraj/.codex/attachments/39386114-0264-4b8a-b1a2-908403d9b6cf/Pasted text.txt`
