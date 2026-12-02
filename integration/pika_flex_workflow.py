"""Build and validate opt-in variants of the fixed Pika Flex API graph.

This module intentionally has no Modal, PyTorch, or ComfyUI runtime dependency.
It transforms API-format workflow JSON and validates the production contract
before writing a variant. The later Modal runner can import it to build a graph
and record the variant metadata and graph hash in its run manifest.

Every transform is explicit about its boundary:

* Sage + Pika Flex remains the production attention/LoRA contract.
* Rapid-H3's fused INT8 linear path is wired as a Sage-preserving candidate.
* Rapid-H3 INT8 attention and SpeedKit SM120 attention are separate A/B paths.
* RowChunk and PyOpt are wired as independent, composable candidates.
* TensorRT engine construction, strict H3 FlashAttention A/B, and the fixed
  PyOpt VAE CUDA-graph boundary are explicit opt-in paths. The full dynamic
  ComfyUI graph is never captured.
* The supplied Pika Flex T2V graph has its own node-ID contract and is adapted
  explicitly rather than being treated as an I2V graph.

No transform changes the Pika Flex LoRA, sampler, sigma schedule, or frame
shape. Sol attention and alternate LoRAs are intentionally absent.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence


LOGGER = logging.getLogger("pika_flex_workflow")
ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "pika_flex_optimization_manifest.json"
DEFAULT_WORKFLOW = ROOT / "workflows" / "i2v_v1_pika_flex.json"

ROWCHUNK_NODE = "H3Int8RowChunk"
PYOPT_NODE = "H3VAEPyOptLoader"
RAPID_LINEAR_NODE = "RapidH3LinearQuant"
RAPID_ATTN_NODE = "RapidH3Int8Attention"
RAPID_STRICT_ATTN_NODE = "PikaFlexRapidH3Int8Attention"
RAPID_TIMER_NODE = "RapidH3StepTimer"
RAPID_PROFILE_NODE = "RapidH3Profile"
SPEEDKIT_NODE = "H3SpeedKitOptimize"
TRT_VAE_NODE = "MiniMaxH3TRTVAELoader"
FLASH_NODE = "PikaFlexFlashAttention"
CUDA_GRAPH_VAE_NODE = "PikaFlexVAEStaticGraph"
PIKA_STREAM_REPORT_NODE = "PikaFlexStreamReport"
PIKA_STREAM_VIDEO_NODE = "PikaFlexStreamingVideoDecode"
PIKA_STREAM_AUDIO_NODE = "ComfyStreamerH3BenchmarkVAEDecodeAudio"
PIKA_STREAM_OUTPUT_NODE = "ComfyStreamerH3BenchmarkOutput"


class WorkflowContractError(ValueError):
    """Raised when a graph is not the exact production Pika Flex graph."""


def validate_variant_combination(
    variants: Sequence[str],
    *,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Reject candidate combinations that would own the same DiT dispatch path.

    RowChunk, Rapid-H3, and SpeedKit all modify INT8 DiT linear execution. They
    are therefore qualified as separate graph/image variants. VAE-only
    candidates remain composable after their individual qualification passes.
    This function is deliberately independent of runtime patching so callers
    can fail before starting a GPU container.
    """

    if not variants:
        raise WorkflowContractError("at least one optimization variant is required")
    manifest = manifest or load_manifest()
    variant_table = manifest.get("variants", {})
    if not isinstance(variant_table, Mapping):
        raise WorkflowContractError("optimization manifest has no variant table")

    names = list(variants)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise WorkflowContractError(f"duplicate optimization variants are not allowed: {duplicates}")

    transforms: dict[str, str] = {}
    for name in names:
        info = variant_table.get(name)
        if not isinstance(info, Mapping):
            raise WorkflowContractError(f"unknown optimization variant: {name}")
        transform = info.get("transform")
        if not isinstance(transform, str):
            raise WorkflowContractError(f"variant {name!r} has no transform")
        transforms[name] = transform

    rowchunk = [name for name, transform in transforms.items() if transform == "rowchunk"]
    speedkit = [
        name for name, transform in transforms.items()
        if transform in {"speedkit_sm120", "speedkit_sm120_then_pyopt_fp16"}
    ]
    rapid_dit = [
        name for name, transform in transforms.items()
        if transform.startswith("rapid_h3_") and transform != "rapid_h3_vae_fast4"
    ]

    if rowchunk and speedkit:
        raise WorkflowContractError(
            "RowChunk cannot be combined with SpeedKit: both patch INT8 DiT linear dispatch "
            f"({rowchunk} vs {speedkit}); qualify isolated variants instead"
        )
    if rowchunk and rapid_dit:
        raise WorkflowContractError(
            "RowChunk cannot be combined with Rapid-H3 DiT variants: both patch QKV/MLP "
            f"linear dispatch ({rowchunk} vs {rapid_dit}); qualify isolated variants instead"
        )
    if rapid_dit and speedkit:
        raise WorkflowContractError(
            "Rapid-H3 cannot be combined with SpeedKit: both patch the DiT linear/fusion "
            f"surfaces ({rapid_dit} vs {speedkit}); qualify isolated variants instead"
        )


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Load the checked-in optimization manifest."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkflowContractError(f"unable to load manifest: {path}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise WorkflowContractError(f"unsupported optimization manifest: {path}")
    return data


def load_workflow(path: Path = DEFAULT_WORKFLOW) -> dict[str, dict[str, Any]]:
    """Load an API-format ComfyUI graph and require an object at its root."""

    try:
        graph = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkflowContractError(f"unable to load workflow: {path}") from exc
    if not isinstance(graph, dict) or not graph:
        raise WorkflowContractError(f"workflow must be a non-empty object: {path}")
    return graph


def graph_sha256(graph: Mapping[str, Any]) -> str:
    """Return a stable hash for the exact API graph sent to ComfyUI."""

    payload = json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _node(graph: Mapping[str, Any], node_id: str, class_type: str) -> dict[str, Any]:
    value = graph.get(node_id)
    if not isinstance(value, dict) or value.get("class_type") != class_type:
        actual = value.get("class_type") if isinstance(value, dict) else None
        raise WorkflowContractError(f"node {node_id!r} must be {class_type!r}, got {actual!r}")
    inputs = value.get("inputs")
    if not isinstance(inputs, dict):
        raise WorkflowContractError(f"node {node_id!r} has no input object")
    return value


def _require_input(graph: Mapping[str, Any], node_id: str, class_type: str, key: str, expected: Any) -> None:
    value = _node(graph, node_id, class_type).get("inputs", {}).get(key)
    if value != expected:
        raise WorkflowContractError(
            f"{node_id}.{key} must be {expected!r}, got {value!r}"
        )


def validate_production_graph(graph: Mapping[str, Any]) -> None:
    """Fail closed unless *graph* is the fixed Pika Flex production graph."""

    expected_nodes = {
        "105:6": "UNETLoader",
        "105:9": "ManualSigmas",
        "105:11": "VAELoader",
        "105:10": "VAEDecode",
        "105:13": "CLIPLoader",
        "105:15": "RandomNoise",
        "105:16": "BasicGuider",
        "105:17": "KSamplerSelect",
        "105:24": "VAELoader",
        "105:23": "VAEDecodeAudio",
        "105:91": "CreateVideo",
        "105:104": "MiniMaxH3ImageToVideo",
        "105:111": "PrimitiveFloat",
        "121": "PathchSageAttentionKJ",
        "122": "LoraLoaderModelOnly",
        "151": "PrimitiveInt",
        "152": "PrimitiveInt",
    }
    for node_id, class_type in expected_nodes.items():
        _node(graph, node_id, class_type)

    expected_inputs = (
        ("105:6", "UNETLoader", "unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        ("105:9", "ManualSigmas", "sigmas", "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"),
        ("105:11", "VAELoader", "vae_name", "minimax_h3_video_vae_fp16.safetensors"),
        ("105:13", "CLIPLoader", "clip_name", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        ("105:13", "CLIPLoader", "type", "minimax"),
        ("105:17", "KSamplerSelect", "sampler_name", "lcm"),
        ("105:24", "VAELoader", "vae_name", "minimax_h3_audio_vae_fp32.safetensors"),
        ("105:91", "CreateVideo", "fps", 24),
        ("105:111", "PrimitiveFloat", "value", 5),
        ("151", "PrimitiveInt", "value", 576),
        ("152", "PrimitiveInt", "value", 1024),
        ("121", "PathchSageAttentionKJ", "sage_attention", "auto"),
        ("121", "PathchSageAttentionKJ", "allow_compile", False),
        ("122", "LoraLoaderModelOnly", "lora_name", "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors"),
        ("122", "LoraLoaderModelOnly", "strength_model", 1.0),
    )
    for node_id, class_type, key, expected in expected_inputs:
        _require_input(graph, node_id, class_type, key, expected)

    _require_input(graph, "121", "PathchSageAttentionKJ", "model", ["105:6", 0])
    _require_input(graph, "122", "LoraLoaderModelOnly", "model", ["121", 0])
    _require_input(graph, "105:16", "BasicGuider", "conditioning", ["105:104", 0])
    if graph["105:104"]["inputs"].get("vae") != ["105:11", 0]:
        raise WorkflowContractError("MiniMaxH3ImageToVideo must use the production video VAE")
    if graph["105:10"]["inputs"].get("vae") != ["105:11", 0]:
        raise WorkflowContractError("VAEDecode must use the production video VAE")
    if graph["105:23"]["inputs"].get("vae") != ["105:24", 0]:
        raise WorkflowContractError("VAEDecodeAudio must use the production audio VAE")


def _allocate_node_id(graph: Mapping[str, Any]) -> str:
    numeric_ids = [int(node_id) for node_id in graph if str(node_id).isdigit()]
    return str(max(numeric_ids, default=0) + 1)


def apply_rowchunk(graph: Mapping[str, Any], chunk_rows: int) -> dict[str, dict[str, Any]]:
    """Insert the RowChunk model patch after the fixed Sage/LoRA chain."""

    validate_production_graph(graph)
    if chunk_rows not in (1024, 2048, 4096):
        raise WorkflowContractError("chunk_rows must be one of 1024, 2048, or 4096")

    result = copy.deepcopy(graph)
    guider = _node(result, "105:16", "BasicGuider")
    if guider["inputs"].get("model") != ["122", 0]:
        raise WorkflowContractError("BasicGuider is not connected directly to the Pika LoRA model")

    node_id = _allocate_node_id(result)
    result[node_id] = {
        "class_type": ROWCHUNK_NODE,
        "inputs": {"model": ["122", 0], "chunk_rows": chunk_rows},
    }
    guider["inputs"]["model"] = [node_id, 0]
    LOGGER.info("inserted %s node=%s chunk_rows=%d", ROWCHUNK_NODE, node_id, chunk_rows)
    return result


def _insert_model_patch(
    graph: Mapping[str, Any],
    class_type: str,
    inputs: Mapping[str, Any],
    *,
    expected_model: list[Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Insert a model-to-model patch immediately before ``BasicGuider``."""

    result = copy.deepcopy(graph)
    guider = _node(result, "105:16", "BasicGuider")
    model_ref = guider["inputs"].get("model")
    if not isinstance(model_ref, list) or len(model_ref) != 2:
        raise WorkflowContractError("BasicGuider model input is malformed")
    if expected_model is not None and model_ref != expected_model:
        raise WorkflowContractError(
            f"BasicGuider must receive {expected_model!r} before {class_type}, got {model_ref!r}"
        )

    node_id = _allocate_node_id(result)
    node_inputs = dict(inputs)
    node_inputs["model"] = model_ref
    result[node_id] = {"class_type": class_type, "inputs": node_inputs}
    guider["inputs"]["model"] = [node_id, 0]
    LOGGER.info("inserted model patch class=%s node=%s upstream=%s", class_type, node_id, model_ref)
    return result, node_id


def apply_rapid_h3_linear_sage(graph: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Wire Rapid-H3 fused INT8 linears while retaining the Sage backend.

    Rapid-H3's ``int8_rot`` fused block calls the model's pre-existing
    ``comfy_attention`` when no Rapid attention override is installed. This
    keeps node 121 as the attention authority and leaves the Pika LoRA directly
    upstream of the quantization patch.
    """

    validate_production_graph(graph)
    result, _ = _insert_model_patch(
        graph,
        RAPID_LINEAR_NODE,
        {
            "mode": "int8_rot",
            "targets": "qkv_proj,out_proj,fc1,fc2",
            "keep_bf16_blocks": "",
            "measure_every": 0,
            "fuse_block": True,
        },
        expected_model=["122", 0],
    )
    LOGGER.info("configured Rapid-H3 int8_rot fused linears with Sage preserved")
    return result


def apply_rapid_h3_int8_attention(
    graph: Mapping[str, Any],
    config: int = 190,
    *,
    attention_node: str = RAPID_ATTN_NODE,
) -> dict[str, dict[str, Any]]:
    """Wire Rapid-H3 fused linears plus its custom INT8 attention A/B backend."""

    if config not in (90, 190, 194):
        raise WorkflowContractError("Rapid-H3 attention config must be 90, 190, or 194")
    if attention_node not in {RAPID_ATTN_NODE, RAPID_STRICT_ATTN_NODE}:
        raise WorkflowContractError(f"unsupported Rapid-H3 attention node: {attention_node}")
    linear = apply_rapid_h3_linear_sage(graph)
    result, _ = _insert_model_patch(
        linear,
        attention_node,
        {"config": config, "exact_rows": ""},
    )
    LOGGER.info("configured Rapid-H3 INT8 attention A/B config=%d", config)
    return result


def apply_rapid_h3_instrumented(
    graph: Mapping[str, Any],
    *,
    profiler: bool = False,
    profile_step: int = 3,
) -> dict[str, dict[str, Any]]:
    """Add Rapid-H3 step timing or one-step profiling after the fused linear path."""

    if profile_step < 0 or profile_step > 100:
        raise WorkflowContractError("profile_step must be between 0 and 100")
    result = apply_rapid_h3_linear_sage(graph)
    class_type = RAPID_PROFILE_NODE if profiler else RAPID_TIMER_NODE
    inputs = {"step": profile_step} if profiler else {}
    result, _ = _insert_model_patch(result, class_type, inputs)
    LOGGER.info("configured Rapid-H3 instrumentation class=%s", class_type)
    return result


def apply_flashattention_h3(graph: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Insert the strict H3 FlashAttention A/B adapter after the Pika LoRA."""

    validate_production_graph(graph)
    result, _ = _insert_model_patch(
        graph,
        FLASH_NODE,
        {},
        expected_model=["122", 0],
    )
    LOGGER.info(
        "configured strict H3 FlashAttention A/B adapter; non-H3 calls delegate to Sage, "
        "H3 gate violations fail"
    )
    return result


def apply_pyopt_cuda_graph(
    graph: Mapping[str, Any],
    *,
    settings: Mapping[str, Any],
    model_code_dir: str,
    warmup: int = 3,
) -> dict[str, dict[str, Any]]:
    """Add the fixed-shape PyOpt video-decoder CUDA Graph adapter."""

    pyopt_settings = dict(settings)
    pyopt_settings["tile_batch"] = 1
    # PyOpt caches VAE objects process-wide. The CUDA-graph node mutates the
    # decoder, so the graph variant must not share the normal PyOpt cache entry.
    pyopt_settings["cache_namespace"] = "pika_flex_cuda_graph"
    result = apply_pyopt_fp16(
        graph,
        settings=pyopt_settings,
        model_code_dir=model_code_dir,
    )
    node_id = _allocate_node_id(result)
    result[node_id] = {
        "class_type": CUDA_GRAPH_VAE_NODE,
        "inputs": {"vae": ["105:11", 0], "enabled": True, "warmup": int(warmup)},
    }
    result["105:10"]["inputs"]["vae"] = [node_id, 0]
    result["105:104"]["inputs"]["vae"] = [node_id, 0]
    LOGGER.info("configured fixed-shape PyOpt CUDA Graph VAE adapter node=%s tile_batch=1", node_id)
    return result


def apply_speedkit_sm120(
    graph: Mapping[str, Any],
    *,
    release_embeddings: bool = True,
) -> dict[str, dict[str, Any]]:
    """Wire SpeedKit's verified SM120 DiT patch as an alternate attention path.

    SpeedKit installs its own Comfy-Kitchen dense INT8 attention and rejects a
    pre-existing Sage override. The Sage patch node is therefore removed only
    in this explicitly non-production A/B graph, while the production LoRA and
    all sampling/conditioning inputs remain unchanged.
    """

    validate_production_graph(graph)
    result = copy.deepcopy(graph)
    del result["121"]
    lora = _node(result, "122", "LoraLoaderModelOnly")
    lora["inputs"]["model"] = ["105:6", 0]
    result, _ = _insert_model_patch(
        result,
        SPEEDKIT_NODE,
        {
            "enabled": True,
            "strict": True,
            "attention_backend": "dense_int8",
            "release_embeddings": release_embeddings,
        },
        expected_model=["122", 0],
    )
    LOGGER.info(
        "configured SpeedKit SM120 alternate-attention path; Sage intentionally removed; "
        "release_embeddings=%s",
        release_embeddings,
    )
    return result


def apply_speedkit_sm120_with_sage(
    graph: Mapping[str, Any],
    *,
    release_embeddings: bool = True,
) -> dict[str, dict[str, Any]]:
    """Wire SpeedKit's fused non-attention kernels around the Sage backend."""

    validate_production_graph(graph)
    result, _ = _insert_model_patch(
        graph,
        SPEEDKIT_NODE,
        {
            "enabled": True,
            "strict": True,
            "attention_backend": "sage",
            "release_embeddings": release_embeddings,
        },
        expected_model=["122", 0],
    )
    LOGGER.info(
        "configured SpeedKit SM120 fused-linear path with Sage attention retained; "
        "release_embeddings=%s",
        release_embeddings,
    )
    return result


def validate_speedkit_sage_graph(graph: Mapping[str, Any]) -> None:
    """Validate the Sage-preserving SpeedKit graph boundary."""

    guider = _node(graph, "105:16", "BasicGuider")
    model_ref = guider["inputs"].get("model")
    if not isinstance(model_ref, list) or len(model_ref) != 2:
        raise WorkflowContractError("Sage SpeedKit graph has no final model patch")
    speedkit = _node(graph, str(model_ref[0]), SPEEDKIT_NODE)
    if (
        speedkit["inputs"].get("model") != ["122", 0]
        or speedkit["inputs"].get("enabled") is not True
        or speedkit["inputs"].get("strict") is not True
        or speedkit["inputs"].get("attention_backend") != "sage"
    ):
        raise WorkflowContractError(
            "Sage SpeedKit graph must use a strict Sage attention backend"
        )
    if graph["122"]["inputs"].get("model") != ["121", 0]:
        raise WorkflowContractError(
            "Sage SpeedKit graph must preserve the Sage patch after the fixed LoRA"
        )


def apply_tensorrt_video_vae(
    graph: Mapping[str, Any],
    *,
    decoder_engine: str,
    encoder_engine: str,
) -> dict[str, dict[str, Any]]:
    """Replace the video VAE with the checked-out TRT loader for fixed I2V.

    The production graph encodes the first frame in
    ``MiniMaxH3ImageToVideo`` before denoising, so both the decoder and encoder
    engines are mandatory. Decoder-only TensorRT remains valid for a separate
    decode-only/T2V graph, but is not a valid Pika Flex I2V variant.
    """

    validate_production_graph(graph)
    if not decoder_engine or decoder_engine == "None":
        raise WorkflowContractError("TensorRT Pika Flex I2V requires a decoder engine filename")
    if not encoder_engine or encoder_engine == "None":
        raise WorkflowContractError(
            "TensorRT Pika Flex I2V requires an encoder engine because the first frame is encoded"
        )

    result = copy.deepcopy(graph)
    video_loader = _node(result, "105:11", "VAELoader")
    _node(result, "105:24", "VAELoader")
    video_loader["class_type"] = TRT_VAE_NODE
    video_loader["inputs"] = {"decoder": decoder_engine, "encoder": encoder_engine}
    LOGGER.info("configured TensorRT video VAE decoder=%s encoder=%s", decoder_engine, encoder_engine)
    return result


def _pyopt_inputs(
    settings: Mapping[str, Any], model_code_dir: str, *, int8_decoder: bool = False,
) -> dict[str, Any]:
    required = {
        "vae_name": "minimax_h3_video_vae_fp16.safetensors",
        "dtype": "fp16",
        "decoder_tile_size": 256,
        "tile_batch": 4 if int8_decoder else 8,
        "compile_decoder": True,
        "compile_encoder": True,
        "encoder_staged_batch": 4,
        "cudnn_benchmark": True,
        "warmup": "both",
        "warmup_frames": 124,
        "warmup_width": 576,
        "warmup_height": 1024,
        "log_calls": True,
        "encoder_tile_size": 0,
        "fast_linear": False,
        "decode_fusions": True,
        "int8_decode": int8_decoder,
        "int8_encode": False,
        "cache_namespace": "speedkit_pyopt_int8_decoder" if int8_decoder else "",
        "model_code_dir": model_code_dir,
        "weights_path": "",
    }
    merged = dict(required)
    merged.update(settings)
    if merged["dtype"] != "fp16" or merged["int8_decode"] != int8_decoder or merged["int8_encode"]:
        raise WorkflowContractError("PyOpt VAE precision settings do not match the selected variant")
    if not merged["compile_decoder"] or not merged["decode_fusions"]:
        raise WorkflowContractError("PyOpt requires compiled decoder fusions")
    return merged


def _replace_pyopt_video_vae(
    graph: Mapping[str, Any], inputs: Mapping[str, Any], *, validate_graph: bool,
) -> dict[str, dict[str, Any]]:
    if validate_graph:
        validate_production_graph(graph)
    result = copy.deepcopy(graph)
    video_loader = _node(result, "105:11", "VAELoader")
    audio_loader = _node(result, "105:24", "VAELoader")
    if audio_loader["inputs"].get("vae_name") != "minimax_h3_audio_vae_fp32.safetensors":
        raise WorkflowContractError("refusing to replace the audio VAE")
    video_loader["class_type"] = PYOPT_NODE
    video_loader["inputs"] = dict(inputs)
    LOGGER.info("replaced video VAE loader with %s", PYOPT_NODE)
    return result


def apply_pyopt_fp16(
    graph: Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
    model_code_dir: str = "/weights/h3vae/FL2VA/video_vae",
    *,
    validate_graph: bool = True,
) -> dict[str, dict[str, Any]]:
    """Replace only the production video VAE loader with the PyOpt loader."""

    return _replace_pyopt_video_vae(
        graph, _pyopt_inputs(settings or {}, model_code_dir), validate_graph=validate_graph,
    )


def apply_speedkit_pyopt_int8_decoder(
    graph: Mapping[str, Any],
    *,
    model_code_dir: str = "/weights/h3vae/FL2VA/video_vae",
    release_embeddings: bool = False,
) -> dict[str, dict[str, Any]]:
    """Keep SpeedKit's dense DiT path and quantize PyOpt's video decoder linears."""
    speedkit = apply_speedkit_sm120(graph, release_embeddings=release_embeddings)
    validate_variant(speedkit, "speedkit_sm120")
    result = _replace_pyopt_video_vae(
        speedkit,
        _pyopt_inputs({}, model_code_dir, int8_decoder=True),
        validate_graph=False,
    )
    if result["105:10"]["inputs"].get("vae") != ["105:11", 0]:
        raise WorkflowContractError("I2V first-frame encoder must use the PyOpt video VAE")
    if result["105:104"]["inputs"].get("vae") != ["105:11", 0]:
        raise WorkflowContractError("output decoder must use the PyOpt video VAE")
    LOGGER.info("configured SpeedKit dense INT8 DiT with PyOpt INT8 video decoder linears")
    return result


def apply_speedkit_native_int8_vae(
    graph: Mapping[str, Any],
    *,
    release_embeddings: bool = False,
    attention_backend: str = "dense_int8",
    include_vae_guard: bool = True,
) -> dict[str, dict[str, Any]]:
    """Use the native 36-block INT8 ConvRot VAE with one explicit attention owner.

    The VAE is independent of SpeedKit's DiT attention choice. Dense INT8 is
    the historical A/B path; Sage is the production-compatible qualification
    path. The optional guard is retained for graph-structure validation, while
    direct production runners can request the native loader without it.
    """
    if attention_backend == "dense_int8":
        result = apply_speedkit_sm120(graph, release_embeddings=release_embeddings)
        validate_variant(result, "speedkit_sm120")
    elif attention_backend == "sage":
        result = apply_speedkit_sm120_with_sage(
            graph, release_embeddings=release_embeddings,
        )
        validate_speedkit_sage_graph(result)
    else:
        raise WorkflowContractError(
            "native INT8 VAE qualification supports only dense_int8 or sage attention"
        )
    result["105:11"]["inputs"]["vae_name"] = (
        "minimax_h3_video_vae_int8_convrot.safetensors"
    )
    for node_id in ("105:10", "105:104"):
        if result[node_id]["inputs"].get("vae") != ["105:11", 0]:
            raise WorkflowContractError(f"{node_id} does not use the video VAE loader")
        if include_vae_guard:
            result[node_id]["inputs"]["vae"] = ["160", 0]
    if include_vae_guard:
        result["160"] = {
            "class_type": "H3VAEInt8Guard",
            "inputs": {"vae": ["105:11", 0]},
        }
    LOGGER.info(
        "configured SpeedKit %s DiT with ComfyUI native INT8 ConvRot video VAE",
        attention_backend,
    )
    return result


def validate_t2v_production_graph(graph: Mapping[str, Any]) -> None:
    """Validate the API graph contract used by the supplied Pika Flex T2V workflow."""

    expected_nodes = {
        "105:6": "UNETLoader",
        "105:9": "ManualSigmas",
        "105:10": "VAEDecode",
        "105:11": "VAELoader",
        "105:13": "CLIPLoader",
        "105:14": "SamplerCustomAdvanced",
        "105:15": "RandomNoise",
        "105:16": "BasicGuider",
        "105:17": "KSamplerSelect",
        "105:23": "VAEDecodeAudio",
        "105:24": "VAELoader",
        "105:91": "CreateVideo",
        "105:104": "MiniMaxH3ImageToVideo",
        "105:107": "ComfyMathExpression",
        "105:111": "PrimitiveFloat",
        "116": "PathchSageAttentionKJ",
        "117": "LoraLoaderModelOnly",
        "118": "PrimitiveInt",
        "119": "PrimitiveInt",
        "92": "SaveVideo",
    }
    for node_id, class_type in expected_nodes.items():
        _node(graph, node_id, class_type)

    expected_inputs = (
        ("105:6", "UNETLoader", "unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        ("105:9", "ManualSigmas", "sigmas", "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"),
        ("105:11", "VAELoader", "vae_name", "minimax_h3_video_vae_fp16.safetensors"),
        ("105:13", "CLIPLoader", "clip_name", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        ("105:13", "CLIPLoader", "type", "minimax"),
        ("105:17", "KSamplerSelect", "sampler_name", "lcm"),
        ("105:24", "VAELoader", "vae_name", "minimax_h3_audio_vae_fp32.safetensors"),
        ("105:91", "CreateVideo", "fps", 24),
        ("105:111", "PrimitiveFloat", "value", 5),
        ("116", "PathchSageAttentionKJ", "sage_attention", "auto"),
        ("116", "PathchSageAttentionKJ", "allow_compile", False),
        ("117", "LoraLoaderModelOnly", "strength_model", 1.0),
    )
    for node_id, class_type, key, expected in expected_inputs:
        _require_input(graph, node_id, class_type, key, expected)

    lora_name = graph["117"]["inputs"].get("lora_name")
    if lora_name not in {
        "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
        "minimax_h3_flex_fl2va_v1_bf16.safetensors",
    }:
        raise WorkflowContractError(
            "T2V graph must use the fixed Pika Flex LoRA; accepted loader names are "
            "the canonical nested path and its exported basename alias"
        )

    _require_input(graph, "116", "PathchSageAttentionKJ", "model", ["105:6", 0])
    _require_input(graph, "117", "LoraLoaderModelOnly", "model", ["116", 0])
    _require_input(graph, "105:16", "BasicGuider", "model", ["117", 0])
    _require_input(graph, "105:16", "BasicGuider", "conditioning", ["105:104", 0])
    _require_input(graph, "105:14", "SamplerCustomAdvanced", "latent_image", ["105:104", 1])
    if graph["105:104"]["inputs"].get("vae") != ["105:11", 0]:
        raise WorkflowContractError("T2V conditioning must use the production video VAE")
    if graph["105:10"]["inputs"].get("vae") != ["105:11", 0]:
        raise WorkflowContractError("T2V decode must use the production video VAE")
    if graph["105:23"]["inputs"].get("vae") != ["105:24", 0]:
        raise WorkflowContractError("T2V audio decode must use the production audio VAE")


def apply_t2v_speedkit_native_int8_vae(
    graph: Mapping[str, Any],
    *,
    release_embeddings: bool = False,
    attention_backend: str = "dense_int8",
) -> dict[str, dict[str, Any]]:
    """Apply the qualified Dense SpeedKit + native INT8 VAE arm to the T2V graph."""

    validate_t2v_production_graph(graph)
    if attention_backend not in {"dense_int8", "sage"}:
        raise WorkflowContractError(
            "T2V SpeedKit qualification supports only dense_int8 or sage attention"
        )
    if any(
        isinstance(node, Mapping) and node.get("class_type") == SPEEDKIT_NODE
        for node in graph.values()
    ):
        raise WorkflowContractError("T2V graph already contains a SpeedKit patch")

    result = copy.deepcopy(graph)
    lora = _node(result, "117", "LoraLoaderModelOnly")
    lora["inputs"]["lora_name"] = "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors"
    if attention_backend == "dense_int8":
        del result["116"]
        lora["inputs"]["model"] = ["105:6", 0]
    else:
        lora["inputs"]["model"] = ["116", 0]

    speedkit_id = _allocate_node_id(result)
    result[speedkit_id] = {
        "class_type": SPEEDKIT_NODE,
        "inputs": {
            "enabled": True,
            "strict": True,
            "attention_backend": attention_backend,
            "release_embeddings": release_embeddings,
            "model": ["117", 0],
        },
    }
    result["105:16"]["inputs"]["model"] = [speedkit_id, 0]
    result["105:11"]["inputs"]["vae_name"] = "minimax_h3_video_vae_int8_convrot.safetensors"

    for node_id in ("105:10", "105:104"):
        if result[node_id]["inputs"].get("vae") != ["105:11", 0]:
            raise WorkflowContractError(f"{node_id} must remain connected to the T2V video VAE loader")

    return result


def validate_comfystreamer_output_graph(graph: Mapping[str, Any]) -> None:
    """Validate the strict output-only ComfyStreamerH3 graph boundary."""

    _node(graph, "105:10", PIKA_STREAM_VIDEO_NODE)
    _node(graph, "105:23", PIKA_STREAM_AUDIO_NODE)
    _node(graph, "105:91", PIKA_STREAM_OUTPUT_NODE)
    if "92" in graph:
        raise WorkflowContractError("ComfyStreamer output graph must remove the SaveVideo node")

    report_nodes = [
        node_id for node_id, node in graph.items()
        if isinstance(node, Mapping) and node.get("class_type") == PIKA_STREAM_REPORT_NODE
    ]
    if len(report_nodes) != 1:
        raise WorkflowContractError(
            "ComfyStreamer output graph must contain exactly one PikaFlexStreamReport node"
        )
    report_id = report_nodes[0]
    video = _node(graph, "105:10", PIKA_STREAM_VIDEO_NODE)
    audio = _node(graph, "105:23", PIKA_STREAM_AUDIO_NODE)
    output = _node(graph, "105:91", PIKA_STREAM_OUTPUT_NODE)
    if video["inputs"].get("report") != [report_id, 0]:
        raise WorkflowContractError("streaming video decode must consume the stream report")
    if video["inputs"].get("samples") != ["105:14", 0]:
        raise WorkflowContractError("streaming video decode must preserve the production sampler output")
    if video["inputs"].get("audio_vae") != ["105:24", 0]:
        raise WorkflowContractError("streaming video decode must use the production audio VAE")
    if audio["inputs"].get("samples") != ["105:14", 0] or audio["inputs"].get("vae") != ["105:24", 0]:
        raise WorkflowContractError("streaming audio decode changed the production audio inputs")
    if audio["inputs"].get("report") != ["105:10", 1]:
        raise WorkflowContractError("streaming audio decode must consume the video stream report")
    if output["inputs"].get("images") != ["105:10", 0]:
        raise WorkflowContractError("streaming output must consume streamed video images")
    if output["inputs"].get("audio") != ["105:23", 0]:
        raise WorkflowContractError("streaming output must consume the decoded audio")
    if output["inputs"].get("report") != ["105:23", 1]:
        raise WorkflowContractError("streaming output must consume the final audio report")
    if output["inputs"].get("output_backend") != "nvenc":
        raise WorkflowContractError("streaming output must request the NVENC backend")


def _validate_streaming_output_source(graph: Mapping[str, Any]) -> None:
    """Validate the unchanged output boundary after a model/VAE transform."""

    expected_nodes = {
        "105:10": "VAEDecode",
        "105:23": "VAEDecodeAudio",
        "105:91": "CreateVideo",
        "92": "SaveVideo",
        "105:104": "MiniMaxH3ImageToVideo",
        "105:24": "VAELoader",
    }
    for node_id, class_type in expected_nodes.items():
        _node(graph, node_id, class_type)
    _require_input(graph, "105:91", "CreateVideo", "fps", 24)
    _require_input(graph, "92", "SaveVideo", "video", ["105:91", 0])
    _require_input(graph, "105:23", "VAEDecodeAudio", "vae", ["105:24", 0])
    video_vae = graph["105:10"]["inputs"].get("vae")
    if graph["105:104"]["inputs"].get("vae") != video_vae:
        raise WorkflowContractError(
            "streaming output migration requires I2V encoding and video decode to share the video VAE"
        )


def apply_comfystreamer_output_stream(
    graph: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Replace only the Pika output boundary with strict temporal NVENC streaming.

    The sampler, six-step schedule, LoRA, attention owner, I2V conditioning,
    and VAE references are retained. The output node owns the registered
    ComfyStreamerH3 encoder session and publishes the finalized MP4.
    """

    _validate_streaming_output_source(graph)
    result = copy.deepcopy(graph)
    video_vae_ref = result["105:10"]["inputs"]["vae"]
    filename_prefix = result["92"]["inputs"].get("filename_prefix")
    if not isinstance(filename_prefix, str) or not filename_prefix:
        raise WorkflowContractError("SaveVideo filename_prefix is required for output migration")
    fps = result["105:91"]["inputs"].get("fps")
    if fps != 24:
        raise WorkflowContractError(f"Pika Flex streaming requires fps=24, got {fps!r}")

    report_id = _allocate_node_id(result)
    result[report_id] = {
        "class_type": PIKA_STREAM_REPORT_NODE,
        "inputs": {"run_nonce": "", "seed": 0},
    }
    result["105:10"] = {
        "class_type": PIKA_STREAM_VIDEO_NODE,
        "inputs": {
            "samples": ["105:14", 0],
            "vae": video_vae_ref,
            "report": [report_id, 0],
            "audio_vae": ["105:24", 0],
        },
    }
    result["105:23"] = {
        "class_type": PIKA_STREAM_AUDIO_NODE,
        "inputs": {
            "samples": ["105:14", 0],
            "vae": ["105:24", 0],
            "report": ["105:10", 1],
        },
    }
    result["105:91"] = {
        "class_type": PIKA_STREAM_OUTPUT_NODE,
        "inputs": {
            "images": ["105:10", 0],
            "audio": ["105:23", 0],
            "report": ["105:23", 1],
            "filename_prefix": filename_prefix,
            "fps": 24.0,
            "output_backend": "nvenc",
        },
    }
    del result["92"]
    validate_comfystreamer_output_graph(result)
    LOGGER.info(
        "configured ComfyStreamerH3 temporal decode/Triton RGB24/NVENC output node=%s",
        report_id,
    )
    return result


def build_variant(
    graph: Mapping[str, Any],
    variant: str,
    *,
    manifest: Mapping[str, Any] | None = None,
    model_code_dir: str | None = None,
    decoder_engine: str | None = None,
    encoder_engine: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build one supported graph variant and validate its resulting contract."""

    manifest = manifest or load_manifest()
    variant_info = manifest.get("variants", {}).get(variant)
    if not isinstance(variant_info, dict):
        raise WorkflowContractError(f"unknown optimization variant: {variant}")
    validate_variant_combination([variant], manifest=manifest)

    transform = variant_info.get("transform")
    if transform == "none":
        if variant != "baseline":
            raise WorkflowContractError(
                f"variant {variant!r} has no graph-integrated transform; refusing to emit "
                "a baseline graph with runtime-only settings"
            )
        validate_production_graph(graph)
        return copy.deepcopy(graph)
    if transform == "rowchunk":
        return apply_rowchunk(graph, int(variant_info["chunk_rows"]))
    if transform == "pyopt_fp16":
        settings = variant_info.get("settings")
        if not isinstance(settings, dict):
            raise WorkflowContractError(f"pyopt settings missing for {variant}")
        return apply_pyopt_fp16(
            graph,
            settings=settings,
            model_code_dir=model_code_dir or str(variant_info["required_asset"]),
        )
    if transform == "rowchunk_then_pyopt_fp16":
        rowchunked = apply_rowchunk(graph, int(variant_info["chunk_rows"]))
        pyopt_info = manifest["variants"]["pyopt_fp16"]
        return apply_pyopt_fp16(
            rowchunked,
            settings=pyopt_info["settings"],
            model_code_dir=model_code_dir or str(pyopt_info["required_asset"]),
        )
    if transform == "rapid_h3_linear_sage":
        return apply_rapid_h3_linear_sage(graph)
    if transform == "rapid_h3_linear_sage_instrumented":
        return apply_rapid_h3_instrumented(graph, profiler=False)
    if transform == "rapid_h3_linear_sage_profiled":
        return apply_rapid_h3_instrumented(
            graph,
            profiler=True,
            profile_step=int(variant_info.get("profile_step", 3)),
        )
    if transform == "rapid_h3_int8_attention":
        return apply_rapid_h3_int8_attention(
            graph,
            int(variant_info.get("config", 190)),
            attention_node=str(variant_info.get("attention_node", RAPID_ATTN_NODE)),
        )
    if transform == "flashattention_h3":
        return apply_flashattention_h3(graph)
    if transform == "rapid_h3_linear_sage_then_pyopt_fp16":
        rapid = apply_rapid_h3_linear_sage(graph)
        pyopt_info = manifest["variants"]["pyopt_fp16"]
        return apply_pyopt_fp16(
            rapid,
            settings=pyopt_info["settings"],
            model_code_dir=model_code_dir or str(pyopt_info["required_asset"]),
        )
    if transform == "rapid_h3_int8_attention_then_pyopt_fp16":
        rapid = apply_rapid_h3_int8_attention(
            graph,
            int(variant_info.get("config", 190)),
            attention_node=str(variant_info.get("attention_node", RAPID_ATTN_NODE)),
        )
        pyopt_info = manifest["variants"]["pyopt_fp16"]
        return apply_pyopt_fp16(
            rapid,
            settings=pyopt_info["settings"],
            model_code_dir=model_code_dir or str(pyopt_info["required_asset"]),
        )
    if transform == "speedkit_sm120":
        return apply_speedkit_sm120(graph)
    if transform == "speedkit_sm120_then_pyopt_fp16":
        speedkit = apply_speedkit_sm120(graph)
        validate_variant(speedkit, "speedkit_sm120")
        pyopt_info = manifest["variants"]["pyopt_fp16"]
        return apply_pyopt_fp16(
            speedkit,
            settings=pyopt_info["settings"],
            model_code_dir=model_code_dir or str(pyopt_info["required_asset"]),
            validate_graph=False,
        )
    if transform == "pyopt_cuda_graph":
        pyopt_info = manifest["variants"]["pyopt_fp16"]
        return apply_pyopt_cuda_graph(
            graph,
            settings=pyopt_info["settings"],
            model_code_dir=model_code_dir or str(pyopt_info["required_asset"]),
            warmup=int(variant_info.get("warmup", 3)),
        )
    if transform == "tensorrt_video_vae":
        return apply_tensorrt_video_vae(
            graph,
            decoder_engine=decoder_engine or "",
            encoder_engine=encoder_engine or "",
        )

    raise WorkflowContractError(
        f"variant {variant!r} is recorded but not graph-integrated by this module "
        f"(transform={transform!r})"
    )


def validate_variant(
    graph: Mapping[str, Any],
    variant: str,
    *,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Validate the fixed contract and the expected change for a built variant."""

    manifest = manifest or load_manifest()
    variant_info = manifest.get("variants", {}).get(variant)
    if not isinstance(variant_info, dict):
        raise WorkflowContractError(f"unknown optimization variant: {variant}")

    transform = variant_info.get("transform")
    speedkit_variant = transform in {"speedkit_sm120", "speedkit_sm120_then_pyopt_fp16"}

    # Restore the invariant checks that remain valid after each transformation.
    for node_id, class_type in {
        "105:6": "UNETLoader",
        "105:9": "ManualSigmas",
        "105:13": "CLIPLoader",
        "105:15": "RandomNoise",
        "105:17": "KSamplerSelect",
        "105:24": "VAELoader",
        "105:91": "CreateVideo",
        "105:104": "MiniMaxH3ImageToVideo",
    }.items():
        _node(graph, node_id, class_type)
    _node(graph, "105:10", "VAEDecode")
    _node(graph, "105:23", "VAEDecodeAudio")
    _require_input(graph, "105:9", "ManualSigmas", "sigmas", "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0")
    _require_input(graph, "105:17", "KSamplerSelect", "sampler_name", "lcm")
    _require_input(graph, "105:24", "VAELoader", "vae_name", "minimax_h3_audio_vae_fp32.safetensors")
    _require_input(graph, "122", "LoraLoaderModelOnly", "lora_name", "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors")
    _require_input(graph, "122", "LoraLoaderModelOnly", "strength_model", 1.0)
    if speedkit_variant:
        if "121" in graph:
            raise WorkflowContractError("SpeedKit A/B must not retain the Sage override node")
        _require_input(graph, "122", "LoraLoaderModelOnly", "model", ["105:6", 0])
    else:
        _require_input(graph, "121", "PathchSageAttentionKJ", "sage_attention", "auto")
        _require_input(graph, "121", "PathchSageAttentionKJ", "allow_compile", False)
        _require_input(graph, "122", "LoraLoaderModelOnly", "model", ["121", 0])
    video_vae_ref = ["105:11", 0]
    if transform == "pyopt_cuda_graph":
        video_vae_ref = graph["105:10"]["inputs"].get("vae")
        if not isinstance(video_vae_ref, list) or len(video_vae_ref) != 2:
            raise WorkflowContractError("CUDA Graph VAE reference is malformed")
        graph_node = _node(graph, str(video_vae_ref[0]), CUDA_GRAPH_VAE_NODE)
        if graph_node["inputs"].get("vae") != ["105:11", 0]:
            raise WorkflowContractError("CUDA Graph VAE must wrap the PyOpt video VAE")
    if graph["105:10"]["inputs"].get("vae") != video_vae_ref:
        raise WorkflowContractError("VAEDecode must remain connected to the video VAE path")
    if graph["105:104"]["inputs"].get("vae") != video_vae_ref:
        raise WorkflowContractError("MiniMaxH3ImageToVideo must use the video VAE path")
    if graph["105:23"]["inputs"].get("vae") != ["105:24", 0]:
        raise WorkflowContractError("VAEDecodeAudio must remain connected to the native audio VAE")

    if transform in {"rowchunk", "rowchunk_then_pyopt_fp16"}:
        guider = _node(graph, "105:16", "BasicGuider")
        model_ref = guider["inputs"].get("model")
        if not isinstance(model_ref, list) or len(model_ref) != 2:
            raise WorkflowContractError("BasicGuider model input is malformed")
        patch = _node(graph, str(model_ref[0]), ROWCHUNK_NODE)
        if patch["inputs"].get("model") != ["122", 0]:
            raise WorkflowContractError("RowChunk must wrap the Pika LoRA model")
        expected_rows = int(variant_info.get("chunk_rows", 0))
        if patch["inputs"].get("chunk_rows") != expected_rows:
            raise WorkflowContractError("RowChunk chunk_rows does not match the variant")

    if transform in {
        "pyopt_fp16",
        "rowchunk_then_pyopt_fp16",
        "rapid_h3_linear_sage_then_pyopt_fp16",
        "rapid_h3_int8_attention_then_pyopt_fp16",
        "speedkit_sm120_then_pyopt_fp16",
        "pyopt_cuda_graph",
    }:
        pyopt = _node(graph, "105:11", PYOPT_NODE)
        if pyopt["inputs"].get("vae_name") != "minimax_h3_video_vae_fp16.safetensors":
            raise WorkflowContractError("PyOpt must load the production FP16 video VAE")
        if pyopt["inputs"].get("dtype") != "fp16":
            raise WorkflowContractError("PyOpt variant must use fp16")
        if not pyopt["inputs"].get("decode_fusions") or not pyopt["inputs"].get("compile_decoder"):
            raise WorkflowContractError("PyOpt FP16 variant must use compiled decode fusions")
        if pyopt["inputs"].get("int8_decode") or pyopt["inputs"].get("int8_encode"):
            raise WorkflowContractError("PyOpt FP16 variant must not enable INT8 VAE paths")
        if transform == "pyopt_cuda_graph" and pyopt["inputs"].get("tile_batch") != 1:
            raise WorkflowContractError("CUDA Graph VAE variant requires tile_batch=1")

    if transform == "flashattention_h3":
        guider = _node(graph, "105:16", "BasicGuider")
        flash_ref = guider["inputs"].get("model")
        if not isinstance(flash_ref, list) or len(flash_ref) != 2:
            raise WorkflowContractError("FlashAttention variant has no final model patch")
        flash = _node(graph, str(flash_ref[0]), FLASH_NODE)
        if flash["inputs"].get("model") != ["122", 0]:
            raise WorkflowContractError("FlashAttention adapter must wrap the post-LoRA model")

    if transform in {
        "rapid_h3_linear_sage",
        "rapid_h3_linear_sage_instrumented",
        "rapid_h3_linear_sage_profiled",
        "rapid_h3_int8_attention",
        "rapid_h3_linear_sage_then_pyopt_fp16",
        "rapid_h3_int8_attention_then_pyopt_fp16",
    }:
        guider = _node(graph, "105:16", "BasicGuider")
        final_id = str(guider["inputs"].get("model", [None, None])[0])
        final = graph.get(final_id)
        if not isinstance(final, dict):
            raise WorkflowContractError("Rapid-H3 variant has no final model patch")

        expected_final = str(variant_info.get("attention_node", RAPID_ATTN_NODE)) if transform in {
            "rapid_h3_int8_attention",
            "rapid_h3_int8_attention_then_pyopt_fp16",
        } else RAPID_LINEAR_NODE
        if transform in {"rapid_h3_linear_sage_instrumented", "rapid_h3_linear_sage_profiled"}:
            expected_final = RAPID_TIMER_NODE if transform.endswith("instrumented") else RAPID_PROFILE_NODE
        if final.get("class_type") != expected_final:
            raise WorkflowContractError(
                f"Rapid-H3 variant must end in {expected_final}, got {final.get('class_type')!r}"
            )

        if expected_final == RAPID_LINEAR_NODE:
            linear = final
        else:
            linear_id = str(final.get("inputs", {}).get("model", [None, None])[0])
            linear = _node(graph, linear_id, RAPID_LINEAR_NODE)
        if linear["inputs"].get("model") != ["122", 0]:
            raise WorkflowContractError("Rapid-H3 linear patch must wrap the post-LoRA model")
        if linear["inputs"].get("mode") != "int8_rot":
            raise WorkflowContractError("Rapid-H3 production candidate must use int8_rot")
        if linear["inputs"].get("targets") != "qkv_proj,out_proj,fc1,fc2":
            raise WorkflowContractError("Rapid-H3 candidate must cover qkv/out_proj/fc1/fc2")
        if linear["inputs"].get("measure_every") != 0 or not linear["inputs"].get("fuse_block"):
            raise WorkflowContractError("Rapid-H3 performance variant must disable inline measurement and fuse blocks")

        if transform in {"rapid_h3_int8_attention", "rapid_h3_int8_attention_then_pyopt_fp16"}:
            config = final["inputs"].get("config")
            if config not in (90, 190, 194) or final["inputs"].get("exact_rows") != "":
                raise WorkflowContractError("Rapid-H3 attention A/B must use a supported config and no exact-row override")
        if transform == "rapid_h3_linear_sage_instrumented":
            if set(final["inputs"]) != {"model"}:
                raise WorkflowContractError("Rapid-H3 step timer must have only its model input")
        if transform == "rapid_h3_linear_sage_profiled":
            if set(final["inputs"]) != {"model", "step"}:
                raise WorkflowContractError("Rapid-H3 profiler input contract changed")
            if final["inputs"].get("step") != int(variant_info.get("profile_step", 3)):
                raise WorkflowContractError("Rapid-H3 profile step does not match the variant")

    if speedkit_variant:
        guider = _node(graph, "105:16", "BasicGuider")
        final_id = str(guider["inputs"].get("model", [None, None])[0])
        speedkit = _node(graph, final_id, SPEEDKIT_NODE)
        if (
            speedkit["inputs"].get("model") != ["122", 0]
            or speedkit["inputs"].get("enabled") is not True
            or speedkit["inputs"].get("strict") is not True
        ):
            raise WorkflowContractError(
                "SpeedKit must wrap the post-LoRA model, be enabled, and be strict"
            )

    if transform in {"tensorrt_video_vae"}:
        trt = _node(graph, "105:11", TRT_VAE_NODE)
        if not trt["inputs"].get("decoder") or trt["inputs"].get("decoder") == "None":
            raise WorkflowContractError("TensorRT Pika Flex I2V requires an actual decoder engine filename")
        if trt["inputs"].get("encoder") in (None, "", "None"):
            raise WorkflowContractError(
                "TensorRT Pika Flex I2V requires an actual encoder engine filename"
            )


def build_and_validate(
    input_path: Path,
    output_path: Path,
    variant: str,
    *,
    model_code_dir: str | None = None,
    decoder_engine: str | None = None,
    encoder_engine: str | None = None,
) -> str:
    """Build a variant file and return its graph hash."""

    manifest = load_manifest()
    graph = load_workflow(input_path)
    validate_production_graph(graph)
    result = build_variant(
        graph,
        variant,
        manifest=manifest,
        model_code_dir=model_code_dir,
        decoder_engine=decoder_engine,
        encoder_engine=encoder_engine,
    )
    validate_variant(result, variant, manifest=manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    digest = graph_sha256(result)
    LOGGER.info("wrote variant=%s graph_sha256=%s output=%s", variant, digest, output_path)
    return digest


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_WORKFLOW)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--model-code-dir")
    parser.add_argument("--decoder-engine", help="TensorRT VAE decoder engine filename")
    parser.add_argument(
        "--encoder-engine",
        help="TensorRT VAE encoder engine filename; required for the tensorrt_vae I2V variant",
    )
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_and_validate(
        args.input,
        args.output,
        args.variant,
        model_code_dir=args.model_code_dir,
        decoder_engine=args.decoder_engine,
        encoder_engine=args.encoder_engine,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
