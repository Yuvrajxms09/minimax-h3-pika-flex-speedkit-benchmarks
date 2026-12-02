"""Colab installation and graph wiring for the approved Pika Flex arms.

This module keeps the notebook-facing integration small and deterministic. It
does not implement model math: graph transforms remain owned by
``pika_flex_workflow`` and CUDA kernels remain owned by the checked-in
SpeedKit source tree.

Supported arms:

* ``dense_int8``: SpeedKit dense INT8 attention plus native INT8 ConvRot VAE.
* ``sage``: SpeedKit fused kernels around SageAttention plus native INT8
  ConvRot VAE.

Both preserve the Pika Flex LoRA, six LCM forwards, sigma schedule, audio VAE,
and native ``SaveVideo`` boundary. Unsupported choices fail before a prompt is
submitted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from .pika_flex_workflow import (
    WorkflowContractError,
    apply_speedkit_native_int8_vae,
    graph_sha256,
    validate_speedkit_sage_graph,
)


COMFYUI_COMMIT = "b0b743566f65daafc423b4fea8a2fbda94b3384a"
COMFY_KITCHEN_VERSION = "0.2.36"
CUDA_VERSION = "13.0"
PYTORCH_VERSION_PREFIX = "2.12.0"
TRITON_VERSION = "3.7.0"
SAGEATTENTION_REF = "v2.2.0"
SPEEDKIT_SOURCE_COMMIT = "c96d05099ef67fd4594655c51180cc929f82bccc"
CUTLASS_REF = "v4.5.0"
HF_REPO = "Comfy-Org/MiniMax-H3"
NATIVE_INT8_VAE_REVISION = "4b53a35191437de05370da548e59aeabe2a5a09a"
NATIVE_INT8_VAE = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
PIKA_LORA_SOURCE = "loras/pika_h3_flex_fl2va_v1_bf16.safetensors"
PIKA_LORA_NAME = "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors"
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"

BASE_MODEL_FILES = (
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    PIKA_LORA_SOURCE,
)


def _run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    print(f"$ {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=cwd, env=dict(env) if env is not None else None, check=True)


def _missing_files(root: Path, relative_paths: list[str]) -> list[str]:
    return [
        relative
        for relative in relative_paths
        if not (root / relative).is_file() or (root / relative).stat().st_size == 0
    ]


def ensure_h3_assets(models_root: Path, *, hf_token: str | None = None) -> dict[str, Any]:
    """Download only missing H3 assets into ComfyUI's ``models`` directory."""

    from huggingface_hub import snapshot_download

    models_root = Path(models_root).expanduser().resolve()
    models_root.mkdir(parents=True, exist_ok=True)
    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    status: dict[str, str] = {}

    missing_base = _missing_files(models_root, list(BASE_MODEL_FILES))
    if missing_base:
        snapshot_download(
            repo_id=HF_REPO,
            local_dir=str(models_root),
            allow_patterns=missing_base,
            token=token,
            max_workers=8,
        )
    for relative in BASE_MODEL_FILES:
        path = models_root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"H3 asset is missing after snapshot_download: {path}")
        status[relative] = "downloaded" if relative in missing_base else "present"

    native_path = models_root / NATIVE_INT8_VAE
    native_missing = not native_path.is_file() or native_path.stat().st_size == 0
    if native_missing:
        snapshot_download(
            repo_id=HF_REPO,
            revision=NATIVE_INT8_VAE_REVISION,
            local_dir=str(models_root),
            allow_patterns=[NATIVE_INT8_VAE],
            token=token,
            max_workers=8,
        )
    if not native_path.is_file() or native_path.stat().st_size == 0:
        raise FileNotFoundError(f"Native INT8 ConvRot VAE is missing: {native_path}")
    status[NATIVE_INT8_VAE] = "downloaded" if native_missing else "present"

    source = models_root / PIKA_LORA_SOURCE
    target = models_root / "loras" / PIKA_LORA_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() != source.resolve():
        target.unlink()
    if target.exists() and not target.is_symlink():
        if target.resolve() != source.resolve():
            raise FileExistsError(f"Refusing to overwrite an existing LoRA path: {target}")
    elif not target.exists():
        target.symlink_to(source.resolve())
    status[PIKA_LORA_NAME] = "linked"

    report = {
        "repo": HF_REPO,
        "native_int8_vae_revision": NATIVE_INT8_VAE_REVISION,
        "models_root": str(models_root),
        "assets": status,
    }
    print("H3 assets ready:\n" + json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


def _managed_link(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() == source:
            return
        raise FileExistsError(f"Refusing to replace an unrelated custom node: {destination}")
    if destination.exists():
        raise FileExistsError(
            f"Custom-node destination already exists and is not managed by this adapter: {destination}"
        )
    destination.symlink_to(source, target_is_directory=True)


def install_speedkit(
    *,
    repository_root: Path,
    comfy_root: Path,
    cutlass_root: Path,
) -> dict[str, str]:
    """Install the checked-in SpeedKit and VAE guard, then build SM120 kernels."""

    repository_root = Path(repository_root).expanduser().resolve()
    comfy_root = Path(comfy_root).expanduser().resolve()
    cutlass_root = Path(cutlass_root).expanduser().resolve()
    speedkit_root = repository_root / "speedkit"
    guard_root = repository_root / "integration" / "nodes" / "h3_vae_guard"
    if not (speedkit_root / "__init__.py").is_file():
        raise FileNotFoundError(f"SpeedKit source tree is missing: {speedkit_root}")
    if not (guard_root / "__init__.py").is_file():
        raise FileNotFoundError(f"INT8 VAE guard source is missing: {guard_root}")

    custom_nodes = comfy_root / "custom_nodes"
    _managed_link(speedkit_root, custom_nodes / "ComfyUI-H3-SpeedKit")
    _managed_link(guard_root, custom_nodes / "h3_vae_guard")

    if not cutlass_root.exists():
        _run([
            "git", "clone", "--branch", CUTLASS_REF, "--depth", "1",
            "https://github.com/NVIDIA/cutlass.git", str(cutlass_root),
        ])
    elif not (cutlass_root / ".git").is_dir():
        raise RuntimeError(f"CUTLASS path exists but is not a Git checkout: {cutlass_root}")

    _run(
        [sys.executable, "tools/build_kernels.py", "--cutlass", str(cutlass_root)],
        cwd=speedkit_root,
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(speedkit_root), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    _run([sys.executable, "-m", "h3_speedkit", "--probe-cuda"], env=environment)

    source_hash = _source_hash(speedkit_root)
    report = {
        "speedkit_source_commit": SPEEDKIT_SOURCE_COMMIT,
        "speedkit_source_sha256": source_hash,
        "cutlass_ref": CUTLASS_REF,
        "speedkit_node": str(custom_nodes / "ComfyUI-H3-SpeedKit"),
        "vae_guard_node": str(custom_nodes / "h3_vae_guard"),
    }
    print("SpeedKit installation ready:\n" + json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


def _source_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "_native" in path.parts or "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_pika_flex_graph(
    workflow: Mapping[str, Any],
    *,
    attention_backend: str,
) -> dict[str, dict[str, Any]]:
    """Return one of the two approved native-INT8-VAE graph variants."""

    if attention_backend not in {"dense_int8", "sage"}:
        raise WorkflowContractError(
            "attention_backend must be 'dense_int8' or 'sage'; no other attention path is approved"
        )
    graph = apply_speedkit_native_int8_vae(
        copy.deepcopy(dict(workflow)),
        release_embeddings=False,
        attention_backend=attention_backend,
    )
    guard = graph.get("160")
    if not isinstance(guard, dict) or guard.get("class_type") != "H3VAEInt8Guard":
        raise WorkflowContractError("native INT8 graph is missing H3VAEInt8Guard node 160")
    if guard.get("inputs", {}).get("vae") != ["105:11", 0]:
        raise WorkflowContractError("H3VAEInt8Guard must wrap the native video VAE loader")
    if graph.get("105:11", {}).get("inputs", {}).get("vae_name") != (
        "minimax_h3_video_vae_int8_convrot.safetensors"
    ):
        raise WorkflowContractError("native INT8 graph does not load the native ConvRot VAE")
    if graph.get("105:10", {}).get("inputs", {}).get("vae") != ["160", 0]:
        raise WorkflowContractError("VAEDecode is not connected through the native INT8 guard")
    if graph.get("105:104", {}).get("inputs", {}).get("vae") != ["160", 0]:
        raise WorkflowContractError("I2V conditioning is not connected through the native INT8 guard")
    if attention_backend == "sage":
        validate_speedkit_sage_graph(graph)
    else:
        if "121" in graph:
            raise WorkflowContractError("dense INT8 graph retained the competing Sage patch")
        speedkit_id = graph.get("105:16", {}).get("inputs", {}).get("model", [None])[0]
        speedkit = graph.get(str(speedkit_id))
        if not isinstance(speedkit, dict) or speedkit.get("class_type") != "H3SpeedKitOptimize":
            raise WorkflowContractError("dense INT8 graph is missing the SpeedKit model patch")
        if speedkit.get("inputs", {}).get("attention_backend") != "dense_int8":
            raise WorkflowContractError("dense INT8 graph has the wrong SpeedKit attention backend")
    return graph


def configure_pika_flex_graph(
    workflow: Mapping[str, Any],
    *,
    attention_backend: str,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    duration_seconds: float,
    first_frame_filename: str,
    filename_prefix: str = "video/MiniMax_H3_I2V_PikaFlex6",
) -> dict[str, dict[str, Any]]:
    """Build and configure a complete API graph for the notebook's I2V call."""

    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError(f"width and height must be positive multiples of 32, got {width}x{height}")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    graph = build_pika_flex_graph(workflow, attention_backend=attention_backend)
    required = ("105:9", "105:15", "105:17", "105:104", "114", "151", "152", "122", "92")
    missing = [node_id for node_id in required if node_id not in graph]
    if missing:
        raise WorkflowContractError(f"Pika Flex I2V graph is missing required nodes: {missing}")
    graph["114"]["inputs"]["image"] = first_frame_filename
    graph["105:104"]["inputs"]["first_frame"] = ["114", 0]
    graph["105:104"]["inputs"].pop("last_frame", None)
    graph["105:104"]["inputs"]["prompt"] = prompt
    graph["105:9"]["inputs"]["sigmas"] = PIKA_SIGMAS
    graph["105:15"]["inputs"]["noise_seed"] = int(seed)
    graph["105:17"]["inputs"]["sampler_name"] = "lcm"
    graph["105:111"]["inputs"]["value"] = float(duration_seconds)
    graph["151"]["inputs"]["value"] = int(width)
    graph["152"]["inputs"]["value"] = int(height)
    graph["92"]["inputs"]["filename_prefix"] = filename_prefix
    return graph


def graph_report(graph: Mapping[str, Any], *, attention_backend: str) -> dict[str, Any]:
    """Return a compact manifest for notebook logs and reproducibility."""

    lora_inputs = graph.get("122", {}).get("inputs", {})
    return {
        "attention_backend": attention_backend,
        "video_vae": "native_int8_convrot",
        "lora": lora_inputs.get("lora_name"),
        "lora_strength": lora_inputs.get("strength_model"),
        "sigmas": PIKA_SIGMAS,
        "steps": 6,
        "output": "native_SaveVideo",
        "comfyui_commit": COMFYUI_COMMIT,
        "comfy_kitchen": COMFY_KITCHEN_VERSION,
        "cuda": CUDA_VERSION,
        "torch": PYTORCH_VERSION_PREFIX,
        "triton": TRITON_VERSION,
        "graph_sha256": graph_sha256(graph),
    }
