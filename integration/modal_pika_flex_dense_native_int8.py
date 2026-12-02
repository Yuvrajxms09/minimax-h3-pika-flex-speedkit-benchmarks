"""Run the fixed dense SpeedKit + native INT8 VAE Pika Flex arm on Modal.

This is a standalone Modal app for the measured 704x704 native-SaveVideo
configuration. It contains its own image, asset, graph, preflight, strict
kernel-hit, fallback, timing and result logic; it does not import or shell
out to another runner. The existing ``h3-weights`` Volume is reused.

The configuration is intentionally fixed to dense SpeedKit INT8 attention,
the native 36-block INT8 ConvRot video VAE, five warmups and five measured
requests. Use the canonical runner for other explicitly qualified arms.
"""

import copy
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal


COMFYUI_PROFILES = {
    "v034": {
        "ref": "v0.34.0",
        "commit": "2504e68d4d9dedb514e172692f13436623f25aed",
        "kitchen": "0.2.36",
        "release_embeddings": True,
        "qualification": False,
    },
    "v039": {
        "ref": "v0.39.0",
        "commit": "b0b743566f65daafc423b4fea8a2fbda94b3384a",
        "kitchen": "0.2.36",
        "release_embeddings": False,
        "qualification": True,
    },
}
QUALIFICATION_COMFYUI_PROFILE = "v039"
QUALIFICATION_COMFYUI_REF = "v0.39.0"
QUALIFICATION_COMFYUI_COMMIT = "b0b743566f65daafc423b4fea8a2fbda94b3384a"
QUALIFICATION_KITCHEN_VERSION = "0.2.36"
QUALIFICATION_TORCH_PREFIX = "2.12.0"
QUALIFICATION_CUDA = "13.0"
QUALIFICATION_TRITON = "3.7.0"
QUALIFICATION_COMPUTE_CAPABILITY = (12, 0)
COMFYUI_PROFILE = os.environ.get("H3_SPEEDKIT_COMFYUI_PROFILE", QUALIFICATION_COMFYUI_PROFILE).strip().lower()
if COMFYUI_PROFILE not in COMFYUI_PROFILES:
    raise ValueError(
        f"H3_SPEEDKIT_COMFYUI_PROFILE must be one of {sorted(COMFYUI_PROFILES)}, "
        f"got {COMFYUI_PROFILE!r}"
    )
COMFYUI_CONFIG = COMFYUI_PROFILES[COMFYUI_PROFILE]
if not COMFYUI_CONFIG["qualification"]:
    raise ValueError(
        "SpeedKit qualification requires ComfyUI v0.39.0 with CUDA 13.0; "
        "the v0.34 profile is retained only for historical source comparison "
        "and cannot run a benchmark"
    )
COMFY = "/opt/ComfyUI"
CONFIG_ATTENTION_BACKEND = "dense_int8"
CONFIG_VIDEO_VAE_BACKEND = "native_int8_convrot"
CONFIG_WIDTH = 704
CONFIG_HEIGHT = 704
APP_NAME = f"h3-pika-flex-dense-native-int8-{COMFYUI_PROFILE}-704"
WEIGHTS_ROOT = "/weights"
WEIGHTS_VOLUME_NAME = "h3-weights"
GPU = "RTX-PRO-6000"
COMFYUI_REF = COMFYUI_CONFIG["ref"]
COMFYUI_COMMIT = COMFYUI_CONFIG["commit"]
KITCHEN_VERSION = COMFYUI_CONFIG["kitchen"]
RELEASE_EMBEDDINGS = COMFYUI_CONFIG["release_embeddings"]
SPEEDKIT_SOURCE_COMMIT = "c96d05099ef67fd4594655c51180cc929f82bccc"
SPEEDKIT_EMBEDDED_SOURCE_SHA256 = "353ea548d201ac4ad797e230e328bb1cb0143894179438f2aba5c4418f4fcb54"
PYOPT_SOURCE_COMMIT = "5face9697f0170c4e67a39f3728cc8da3f6607e7"
PYOPT_MODEL_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
SAGEATTENTION_REF = "v2.2.0"
_MODULE_PATH = Path(__file__).resolve()
_WORKSPACE_ROOT = (
    _MODULE_PATH.parents[2]
    if len(_MODULE_PATH.parents) > 2 and (_MODULE_PATH.parents[2] / "optimization_repos").is_dir()
    else None
)
SPEEDKIT_ROOT = (
    _MODULE_PATH.parent.parent / "speedkit"
    if (_MODULE_PATH.parent.parent / "speedkit").is_dir()
    else Path(f"{COMFY}/custom_nodes/ComfyUI-H3-SpeedKit")
)
COMFYSTREAMER_ROOT = (
    _WORKSPACE_ROOT / "optimization_repos" / "comfystreamerh3"
    if _WORKSPACE_ROOT is not None
    else Path(f"{COMFY}/custom_nodes/comfystreamerh3")
)
COMFYSTREAMER_SOURCE_COMMIT = "7e201e56252c9b3ed3ac1cbbc6181e5dd3386351"
NSIGHT_SYSTEMS_VERSION = "2026.6.1.251"
NSIGHT_COMPUTE_VERSION = "2026.3.0.13"
NSIGHT_SYSTEMS_DEB_URL = (
    "https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/"
    "NsightSystems-linux-cli-public-2026.6.1.251-39333969.deb"
)
NSIGHT_SYSTEMS_DEB_SHA256 = "3455b6832266542fcf3b5a4c60a3abcdd1340444c7307c9ad20731efbeb0686a"
NSIGHT_COMPUTE_DEB_URL = (
    "https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/"
    "nsight-compute-2026.3.0_2026.3.0.13-1_amd64.deb"
)
NSIGHT_COMPUTE_DEB_SHA256 = "84feeebbe340239f3d33a9900279cacbb33a6ceb8780f65897574e0c2add9564"
NSIGHT_ARTIFACT_ROOT = Path("/weights/benchmark_results/nsight")
PYOPT_PATCH = (
    _MODULE_PATH.with_name("patches") / "pyopt_kitchen_0236.patch"
    if (_MODULE_PATH.with_name("patches") / "pyopt_kitchen_0236.patch").is_file()
    else Path("/tmp/pyopt_kitchen_0236.patch")
)
VAE_GUARD_SOURCE = (
    _MODULE_PATH.with_name("nodes") / "h3_vae_guard"
    if (_MODULE_PATH.with_name("nodes") / "h3_vae_guard").is_dir()
    else Path(f"{COMFY}/custom_nodes/h3_vae_guard")
)
PIKA_STREAM_SOURCE = (
    _MODULE_PATH.with_name("nodes") / "pika_flex_streaming"
    if (_MODULE_PATH.with_name("nodes") / "pika_flex_streaming").is_dir()
    else Path(f"{COMFY}/custom_nodes/pika_flex_streaming")
)
WORKFLOW_DEFAULT = (
    _MODULE_PATH.with_name("workflows") / "i2v_v1_pika_flex.json"
    if (_MODULE_PATH.with_name("workflows") / "i2v_v1_pika_flex.json").is_file()
    else Path("/tmp/i2v_v1_pika_flex.json")
)
FIRST_FRAME_DEFAULT = Path("/Users/yuvraj/Downloads/rdj_far.webp")
RESULTS_DEFAULT = (
    Path(__file__).with_name("results")
    / f"pika_flex_modal_speedkit_{COMFYUI_PROFILE}_dense_int8_native_int8_convrot_704x704.json"
)

MODEL_FILES = {
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors":
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors":
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors":
        "vae/minimax_h3_video_vae_fp16.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors":
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    "loras/minimax/pika_h3_flex_fl2va_v1_bf16.safetensors":
        "loras/minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
}
NATIVE_INT8_VAE_FILE = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
NATIVE_INT8_VAE_REVISION = "4b53a35191437de05370da548e59aeabe2a5a09a"
HF_REPO = "Comfy-Org/MiniMax-H3"
PYOPT_HF_REPO = "MiniMaxAI/MiniMax-H3"
PYOPT_MODEL_CODE_ROOT = "/weights/h3vae/FL2VA/video_vae"
PYOPT_MODEL_CODE_FILES = (
    "attention.py", "base_module.py", "config.json", "conv.py", "flash.py",
    "func.py", "klvae.py", "minimax_h3_video_vae.py", "norm.py",
    "normalize.py", "parallel.py", "utils.py", "vae_cnn.py",
    "vae_module.py", "vae_processor.py", "vae_vit.py", "source/config.json",
)


def _speedkit_embedded_source_sha256() -> str:
    """Fingerprint exactly the vendored source and build inputs used by this runner."""
    paths = []
    for directory in ("h3_speedkit", "kernels", "tools", "configs"):
        paths.extend(
            path for path in (SPEEDKIT_ROOT / directory).rglob("*")
            if path.is_file() and not {"__pycache__", "_native"}.intersection(path.parts)
        )
    paths.extend(SPEEDKIT_ROOT / name for name in ("pyproject.toml", "__init__.py"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(SPEEDKIT_ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()

weights = modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=False)
app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.0-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential")
    .pip_install(
        "torch==2.12.0",
        "torchvision==0.27.0",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install("setuptools", "wheel", "packaging", "ninja", "requests", "av>=14,<16")
    .run_commands(
        f"git clone --branch {COMFYUI_REF} --depth 1 https://github.com/comfyanonymous/ComfyUI.git {COMFY}",
        f"cd {COMFY} && git fetch --depth 1 origin {COMFYUI_COMMIT} && git checkout --detach {COMFYUI_COMMIT}",
        f"pip install --no-cache-dir -r {COMFY}/requirements.txt",
        f"pip install --no-cache-dir 'comfy-kitchen=={KITCHEN_VERSION}' 'huggingface-hub<2.0'",
        "pip install --no-cache-dir 'diffusers==0.32.2'",
        f"cd {COMFY}/custom_nodes && git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git",
        f"cd {COMFY}/custom_nodes && git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
        f"cd {COMFY}/custom_nodes && for d in */; do [ -f \"$d/requirements.txt\" ] && pip install --no-cache-dir -r \"$d/requirements.txt\"; done; true",
        "python -m pip install --no-cache-dir --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu130 'torchaudio==2.11.0+cu130'",
        "python -c \"import torch, torchaudio; print('Torch ABI preflight:', torch.__version__, torchaudio.__version__); assert torch.__version__.startswith('2.12.0'), torch.__version__; assert torchaudio.__version__.startswith('2.11.0'), torchaudio.__version__\"",
        f"git clone --branch {SAGEATTENTION_REF} --depth 1 https://github.com/thu-ml/SageAttention.git /tmp/sage",
        "cd /tmp/sage && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=8 pip install . --no-build-isolation",
        "rm -rf /tmp/sage",
        "python -c \"import sageattention, importlib.metadata; print('SageAttention ABI preflight:', importlib.metadata.version('sageattention'), sageattention.__file__)\"",
        "python -m pip show torch torchvision comfy-kitchen triton",
        "python -c \"import av; print('PyAV preflight:', av.__version__)\"",
        f"cat > {COMFY}/extra_model_paths.yaml <<'EOF'\n"
        f"h3:\n  base_path: {WEIGHTS_ROOT}\n"
        f"  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n"
        f"  vae: vae\n  loras: loras\nEOF",
    )
    .add_local_dir(
        SPEEDKIT_ROOT,
        f"{COMFY}/custom_nodes/ComfyUI-H3-SpeedKit",
        copy=True,
        ignore=["**/.git/**", "**/__pycache__/**", "h3_speedkit/_native/**"],
    )
    .add_local_dir(VAE_GUARD_SOURCE, f"{COMFY}/custom_nodes/h3_vae_guard", copy=True)
    .add_local_dir(
        COMFYSTREAMER_ROOT,
        f"{COMFY}/custom_nodes/comfystreamerh3",
        copy=True,
        ignore=[
            "**/.git/**",
            "**/__pycache__/**",
            "benchmark-results/**",
            "docs/**",
            "examples/**",
            "*.md",
            "*.mp4",
        ],
    )
    .add_local_dir(
        PIKA_STREAM_SOURCE,
        f"{COMFY}/custom_nodes/pika_flex_streaming",
        copy=True,
    )
    .run_commands(
        "git clone --branch v4.5.0 --depth 1 https://github.com/NVIDIA/cutlass.git /opt/cutlass",
        f"cd {COMFY}/custom_nodes/ComfyUI-H3-SpeedKit && python tools/build_kernels.py --cutlass /opt/cutlass",
        f"PYTHONPATH={COMFY}/custom_nodes/ComfyUI-H3-SpeedKit python -m h3_speedkit --probe-cuda",
        f"python -m compileall -q {COMFY}/custom_nodes/comfystreamerh3 {COMFY}/custom_nodes/pika_flex_streaming",
    )
    .add_local_file(str(PYOPT_PATCH), "/tmp/pyopt_kitchen_0236.patch", copy=True)
    .run_commands(
        f"git clone --depth 1 https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt.git {COMFY}/custom_nodes/ComfyUI-H3VAE-PyOpt",
        f"cd {COMFY}/custom_nodes/ComfyUI-H3VAE-PyOpt && git fetch --depth 1 origin {PYOPT_SOURCE_COMMIT} && git checkout --detach {PYOPT_SOURCE_COMMIT}",
        f"cd {COMFY}/custom_nodes/ComfyUI-H3VAE-PyOpt && git apply --check /tmp/pyopt_kitchen_0236.patch && git apply /tmp/pyopt_kitchen_0236.patch",
        f"python -m compileall -q {COMFY}/custom_nodes/ComfyUI-H3VAE-PyOpt",
        "python -c \"import comfy_kitchen as ck, importlib.metadata as md; assert md.version('comfy-kitchen') == '0.2.36'; assert callable(ck.quantize_int8_rowwise) and callable(ck.int8_linear)\"",
    )
)

profiling_image = (
    image
    .apt_install("ca-certificates", "wget")
    .run_commands(
        f"wget -q -O /tmp/nsight-systems.deb {NSIGHT_SYSTEMS_DEB_URL}",
        f"echo '{NSIGHT_SYSTEMS_DEB_SHA256}  /tmp/nsight-systems.deb' | sha256sum -c -",
        "dpkg -i /tmp/nsight-systems.deb",
        "rm -f /tmp/nsight-systems.deb",
        f"wget -q -O /tmp/nsight-compute.deb {NSIGHT_COMPUTE_DEB_URL}",
        f"echo '{NSIGHT_COMPUTE_DEB_SHA256}  /tmp/nsight-compute.deb' | sha256sum -c -",
        "dpkg -i /tmp/nsight-compute.deb",
        "rm -f /tmp/nsight-compute.deb",
        "nsys --version",
        "ncu --version",
    )
)


def _download_missing_assets(
    *, include_pyopt: bool = False, include_native_int8: bool = False,
) -> dict[str, str]:
    from huggingface_hub import snapshot_download

    target_root = Path(WEIGHTS_ROOT)
    present = {
        target: (target_root / target).is_file() and (target_root / target).stat().st_size > 0
        for target in MODEL_FILES
    }
    missing = [target for target, is_present in present.items() if not is_present]
    if missing:
        snapshot_download(
            repo_id=HF_REPO,
            local_dir=WEIGHTS_ROOT,
            allow_patterns=sorted(MODEL_FILES[target] for target in missing),
            token=os.environ.get("HF_TOKEN") or None,
            max_workers=8,
        )

    source = target_root / "loras/pika_h3_flex_fl2va_v1_bf16.safetensors"
    target = target_root / "loras/minimax/pika_h3_flex_fl2va_v1_bf16.safetensors"
    if source.is_file() and not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))

    result: dict[str, str] = {}
    for name in MODEL_FILES:
        path = target_root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing H3 asset after snapshot_download: {path}")
        result[name] = "present" if present[name] else "snapshot_downloaded"
    if include_native_int8:
        path = target_root / NATIVE_INT8_VAE_FILE
        had_file = path.is_file() and path.stat().st_size > 0
        if not had_file:
            snapshot_download(
                repo_id=HF_REPO,
                revision=NATIVE_INT8_VAE_REVISION,
                local_dir=WEIGHTS_ROOT,
                allow_patterns=[NATIVE_INT8_VAE_FILE],
                token=os.environ.get("HF_TOKEN") or None,
                max_workers=8,
            )
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing native INT8 video VAE: {path}")
        result[NATIVE_INT8_VAE_FILE] = "present" if had_file else "snapshot_downloaded"
    if include_pyopt:
        code_root = Path(PYOPT_MODEL_CODE_ROOT)
        missing_code = [
            name for name in PYOPT_MODEL_CODE_FILES
            if not (code_root / name).is_file() or (code_root / name).stat().st_size == 0
        ]
        if missing_code:
            snapshot_download(
                repo_id=PYOPT_HF_REPO,
                revision=PYOPT_MODEL_REVISION,
                local_dir="/weights/h3vae",
                allow_patterns=[f"FL2VA/video_vae/{name}" for name in missing_code],
                token=os.environ.get("HF_TOKEN") or None,
                max_workers=8,
            )
        for name in PYOPT_MODEL_CODE_FILES:
            path = code_root / name
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing PyOpt model code after snapshot_download: {path}")
            result[f"h3vae/FL2VA/video_vae/{name}"] = (
                "snapshot_downloaded" if name in missing_code else "present"
            )
    return result


@app.function(image=image, volumes={WEIGHTS_ROOT: weights}, timeout=60 * 60)
def ensure_assets(
    include_pyopt: bool = False, include_native_int8: bool = False,
) -> dict[str, str]:
    result = _download_missing_assets(
        include_pyopt=include_pyopt, include_native_int8=include_native_int8,
    )
    if any(status != "present" for status in result.values()):
        weights.commit()
    print("H3 asset status:\n" + json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


@app.function(image=image, volumes={WEIGHTS_ROOT: weights}, timeout=60 * 10)
def preflight_pyopt_int8() -> dict[str, str]:
    """Check the custom node, public Kitchen APIs, and VAE code on CPU first."""
    import importlib.metadata
    import sys
    import comfy_kitchen as ck

    if importlib.metadata.version("comfy-kitchen") != QUALIFICATION_KITCHEN_VERSION:
        raise RuntimeError("PyOpt preflight found the wrong Comfy-Kitchen version")
    if not callable(getattr(ck, "quantize_int8_rowwise", None)) or not callable(getattr(ck, "int8_linear", None)):
        raise RuntimeError("PyOpt preflight cannot find the required INT8 Kitchen APIs")
    for name in PYOPT_MODEL_CODE_FILES:
        path = Path(PYOPT_MODEL_CODE_ROOT) / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    sys.path.insert(0, COMFY)
    sys.path.insert(0, f"{COMFY}/custom_nodes/ComfyUI-H3VAE-PyOpt")
    sys.path.insert(0, "/weights/h3vae/FL2VA")
    from h3vae_nodes import NODE_CLASS_MAPPINGS
    from opt.int8_swiglu_fused import require_backend
    from video_vae.klvae import AutoencoderKLLegacy

    if "H3VAEPyOptLoader" not in NODE_CLASS_MAPPINGS:
        raise RuntimeError("PyOpt loader did not register")
    if "cache_namespace" not in NODE_CLASS_MAPPINGS["H3VAEPyOptLoader"].INPUT_TYPES()["optional"]:
        raise RuntimeError("Pinned PyOpt compatibility patch was not loaded")
    backend = require_backend()
    if not callable(getattr(backend._C, "cutlass_int8_dequant", None)):
        raise RuntimeError("PyOpt fused INT8 decoder CUTLASS entry point is unavailable")
    report = {
        "comfy_kitchen": QUALIFICATION_KITCHEN_VERSION,
        "pyopt_commit": PYOPT_SOURCE_COMMIT,
        "model_code_revision": PYOPT_MODEL_REVISION,
        "loader": NODE_CLASS_MAPPINGS["H3VAEPyOptLoader"].__name__,
        "vae_class": AutoencoderKLLegacy.__name__,
        "fused_int8_gemm": "cutlass_int8_dequant",
    }
    print("PyOpt CPU preflight passed: " + json.dumps(report, sort_keys=True), flush=True)
    return report


@app.function(image=image, volumes={WEIGHTS_ROOT: weights}, timeout=60 * 5)
def preflight_native_int8_vae() -> dict[str, Any]:
    """Verify the downloaded checkpoint's 36-block ConvRot INT8 contract."""
    from safetensors import safe_open

    path = Path(WEIGHTS_ROOT) / NATIVE_INT8_VAE_FILE
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    checked = 0
    with safe_open(path, framework="pt", device="cpu") as weights_file:
        for index in range(36):
            prefix = f"decoder.transformer_blocks.{index}."
            for name in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"):
                base = prefix + name
                weight = weights_file.get_slice(base + ".weight")
                scale = weights_file.get_slice(base + ".weight_scale")
                metadata = weights_file.get_tensor(base + ".comfy_quant")
                quant = json.loads(bytes(metadata.tolist()))
                if (
                    weight.get_dtype() != "I8"
                    or scale.get_dtype() != "F32"
                    or scale.get_shape() != [weight.get_shape()[0], 1]
                    or quant.get("format") != "int8_tensorwise"
                    or quant.get("convrot") is not True
                    or quant.get("convrot_groupsize") != 256
                ):
                    raise RuntimeError(f"Invalid INT8 ConvRot VAE checkpoint tensor: {base}")
                checked += 1
        if any(key.startswith("decoder.transformer_blocks.36.") for key in weights_file.keys()):
            raise RuntimeError("Native INT8 VAE checkpoint has more than 36 decoder blocks")
    report = {
        "path": NATIVE_INT8_VAE_FILE,
        "revision": NATIVE_INT8_VAE_REVISION,
        "bytes": path.stat().st_size,
        "verified_int8_convrot_linears": checked,
    }
    print("Native INT8 VAE CPU preflight passed: " + json.dumps(report, sort_keys=True), flush=True)
    return report


@app.function(image=profiling_image, timeout=60 * 5)
def preflight_nsight_tools() -> dict[str, str]:
    """Validate profiler binaries in a CPU-only Modal container before GPU scheduling."""

    report: dict[str, str] = {}
    for tool in ("nsys", "ncu"):
        path = shutil.which(tool)
        if not path:
            raise RuntimeError(f"Required profiler binary is missing from the image: {tool}")
        completed = subprocess.run([tool, "--version"], check=True, capture_output=True, text=True)
        report[tool] = (completed.stdout.strip() or completed.stderr.strip())
    print("Nsight tool CPU preflight passed: " + json.dumps(report, sort_keys=True), flush=True)
    return report


def _gpu_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return {"error": str(error)}
    fields = [field.strip() for field in output.splitlines()[0].split(",")]
    snapshot: dict[str, Any] = dict(zip(("name", "memory_used_mib", "memory_total_mib", "driver_version"), fields))
    for name in ("memory_used_mib", "memory_total_mib"):
        if name in snapshot:
            try:
                snapshot[name] = int(snapshot[name])
            except ValueError:
                pass
    return snapshot


def _latest_comfy_execution_seconds(log_path: Path) -> float | None:
    matches = re.findall(r"Prompt executed in ([0-9]+(?:\.[0-9]+)?) seconds", log_path.read_text(errors="replace"))
    return float(matches[-1]) if matches else None


def _output_metadata(history: dict[str, Any]) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for node_output in (history.get("outputs") or {}).values():
        if not isinstance(node_output, dict):
            continue
        for values in node_output.values():
            if not isinstance(values, list):
                continue
            for value in values:
                if not isinstance(value, dict) or "filename" not in value:
                    continue
                filename = str(value["filename"])
                path = Path("/tmp/comfy/output") / str(value.get("subfolder", "")) / filename
                outputs.append({
                    "filename": filename,
                    "subfolder": str(value.get("subfolder", "")),
                    "type": str(value.get("type", "output")),
                    "bytes": path.stat().st_size if path.is_file() else None,
                })
    return outputs


def _find_single_node_id(workflow: dict[str, Any], class_type: str) -> str:
    matches = [
        node_id for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") == class_type
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one {class_type} node, found {matches!r}"
        )
    return matches[0]


def _execution_error_summary(status: dict[str, Any]) -> dict[str, Any]:
    """Extract the actionable ComfyUI error without serializing tensor inputs."""

    for message in status.get("messages", []):
        if not isinstance(message, list) or len(message) != 2 or message[0] != "execution_error":
            continue
        payload = message[1]
        if not isinstance(payload, dict):
            continue
        return {
            key: payload[key]
            for key in ("node_id", "node_type", "exception_type", "exception_message", "traceback")
            if key in payload
        }
    return {"status_str": status.get("status_str"), "messages": status.get("messages", [])[-1:]}


def _speedkit_evidence(lines: list[str]) -> dict[str, Any]:
    speedkit_lines = [line for line in lines if "SpeedKit" in line or "speedkit" in line]
    hit_reports = [line for line in speedkit_lines if "hit report" in line.lower()]
    failures = [
        line for line in speedkit_lines
        if re.search(r"fallback|strict .*fail|verification failed|error", line, re.IGNORECASE)
    ]
    required_counts = ("'qkv': 50", "'attention': 50", "'norm_quant': 100", "'fc1': 50", "'gate': 100")
    complete_hits = bool(hit_reports) and all(any(expected in line for line in hit_reports) for expected in required_counts)
    return {
        "speedkit_lines": speedkit_lines,
        "hit_reports": hit_reports,
        "failure_or_fallback_lines": failures,
        "complete_50_block_hit_report": complete_hits,
    }


def _sage_lines(lines: list[str]) -> list[str]:
    return [
        line for line in lines
        if re.search(r"sage.*attention|attention.*sage", line, re.IGNORECASE)
    ]


def _sage_fallback_lines(lines: list[str]) -> list[str]:
    return [
        line for line in lines
        if re.search(r"sage.*(fallback|pytorch)|using pytorch.*attention", line, re.IGNORECASE)
    ]


def _streaming_evidence(lines: list[str]) -> dict[str, Any]:
    """Parse and validate the strict ComfyStreamerH3 output proof."""

    marker = "FASTH3_BENCHMARK_REPORT "
    report_lines = [line for line in lines if marker in line]
    reports = []
    parse_errors = []
    for line in report_lines:
        try:
            reports.append(json.loads(line.split(marker, 1)[1].strip()))
        except json.JSONDecodeError as error:
            parse_errors.append(f"{type(error).__name__}: {error}: {line}")

    ready_lines = [line for line in lines if "PIKA_STREAM_DECODE_READY" in line]
    failed_lines = [
        line for line in lines
        if "PIKA_STREAM_DECODE_FAILED" in line
        or re.search(r"fused_output_pack.*(?:unavailable|fallback)|stream.*fallback|save_fallback",
                     line, re.IGNORECASE)
    ]
    if parse_errors:
        raise RuntimeError("ComfyStreamerH3 report parsing failed: " + "\n".join(parse_errors[-5:]))
    if len(reports) != 1:
        raise RuntimeError(
            "ComfyStreamerH3 requires exactly one successful output report per prompt; "
            f"found {len(reports)}"
        )
    report = reports[0]
    compact = report.get("compact_output")
    settings = compact.get("settings") if isinstance(compact, dict) else None
    output_pack = compact.get("output_pack") if isinstance(compact, dict) else None
    stream_encode = report.get("stream_encode")
    mode = report.get("stream_decode_mode")
    if report.get("status") != "SUCCEEDED":
        raise RuntimeError(f"ComfyStreamerH3 report did not succeed: {report.get('status')!r}")
    if report.get("output_backend") != "nvenc":
        raise RuntimeError(f"ComfyStreamerH3 output backend was not NVENC: {report.get('output_backend')!r}")
    if report.get("output_host_copy") != "pinned":
        raise RuntimeError(
            f"ComfyStreamerH3 pinned output copy was not proven: {report.get('output_host_copy')!r}"
        )
    if not isinstance(compact, dict) or settings is None or output_pack is None:
        raise RuntimeError("ComfyStreamerH3 report is missing compact output evidence")
    if settings.get("codec") != "h264_nvenc" or settings.get("fused_output_pack") is not True:
        raise RuntimeError(f"ComfyStreamerH3 NVENC/fused-pack settings are not proven: {settings!r}")
    if output_pack.get("backend") != "triton" or output_pack.get("requested") != "triton":
        raise RuntimeError(f"ComfyStreamerH3 Triton output packing is not proven: {output_pack!r}")
    if output_pack.get("calls", 0) < 1:
        raise RuntimeError(f"ComfyStreamerH3 reported no Triton packing calls: {output_pack!r}")
    resources = compact.get("resources")
    if not isinstance(resources, dict) or int(resources.get("pinned_peak_bytes", 0)) <= 0:
        raise RuntimeError(f"ComfyStreamerH3 pinned GPU-to-CPU staging is not proven: {resources!r}")
    if mode not in {"temporal_write_part", "temporal_write_part_replay"}:
        raise RuntimeError(f"ComfyStreamerH3 native temporal decode is not proven: {mode!r}")
    if not isinstance(stream_encode, dict) or stream_encode.get("encode_backend") != "nvenc":
        raise RuntimeError(f"ComfyStreamerH3 stream encoder evidence is incomplete: {stream_encode!r}")
    if stream_encode.get("save_fallback") is not None:
        raise RuntimeError(f"ComfyStreamerH3 output fell back from the stream session: {stream_encode!r}")
    retention = report.get("decoded_image_retention")
    if (
        not isinstance(retention, dict)
        or retention.get("mode") != "final_frame"
        or retention.get("decoded_frames") != compact.get("frames")
        or retention.get("returned_frames") != 1
    ):
        raise RuntimeError(f"ComfyStreamerH3 final-frame retention is not proven: {retention!r}")
    if report.get("save_video_wrap") != "file":
        raise RuntimeError(
            f"ComfyStreamerH3 output did not use the file-backed VIDEO wrapper: "
            f"{report.get('save_video_wrap')!r}"
        )
    if not ready_lines or failed_lines:
        raise RuntimeError(
            "ComfyStreamerH3 stream markers are incomplete or contain fallback evidence: "
            + "\n".join((ready_lines + failed_lines)[-20:])
        )
    return {
        "ready_markers": ready_lines,
        "failure_markers": failed_lines,
        "report": report,
        "timings_ms": report.get("timings_ms", {}),
        "compact_output": compact,
    }


@app.cls(
    image=profiling_image,
    volumes={WEIGHTS_ROOT: weights},
    gpu=GPU,
    timeout=60 * 60,
    startup_timeout=60 * 20,
    scaledown_window=60 * 10,
    max_containers=1,
)
class PikaFlexSpeedKitBenchmark:
    nsight_tool: str = modal.parameter(default="none")
    nsight_kernel_regex: str = modal.parameter(default="")
    nsight_run_id: str = modal.parameter(default="")

    @modal.enter()
    def start(self) -> None:
        for directory in ("input", "output", "user", "temp"):
            Path("/tmp/comfy", directory).mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update({
            "PYTHONNOUSERSITE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PIKA_PROFILE_WORKER": "1",
        })
        self.log_path = Path("/tmp/comfy/comfyui.log")
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        self.started_at = time.perf_counter()
        if self.nsight_tool not in ("none", "nsys", "ncu"):
            raise RuntimeError(f"Unsupported nsight_tool parameter: {self.nsight_tool!r}")
        if self.nsight_tool != "none" and not self.nsight_run_id:
            raise RuntimeError("Nsight profiling requires a unique nsight_run_id")
        if self.nsight_tool != "none" and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.nsight_run_id
        ):
            raise RuntimeError(
                "nsight_run_id must contain only letters, digits, '.', '_' or '-' "
                "and be at most 128 characters"
            )
        if self.nsight_tool == "ncu" and not self.nsight_kernel_regex:
            raise RuntimeError("Nsight Compute requires an observed kernel regex from Nsight Systems")

        server_command = [
            "python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
            "--disable-auto-launch", "--dont-print-server", "--disable-cuda-malloc",
            "--extra-model-paths-config", f"{COMFY}/extra_model_paths.yaml",
            "--input-directory", "/tmp/comfy/input", "--output-directory", "/tmp/comfy/output",
            "--user-directory", "/tmp/comfy/user", "--temp-directory", "/tmp/comfy/temp",
        ]
        self.nsight_artifact_dir: Path | None = None
        if self.nsight_tool != "none":
            self.nsight_artifact_dir = NSIGHT_ARTIFACT_ROOT / self.nsight_run_id
            self.nsight_artifact_dir.mkdir(parents=True, exist_ok=True)
            if self.nsight_tool == "nsys":
                profiler_command = [
                    "nsys", "profile",
                    "--capture-range=cudaProfilerApi",
                    "--stop-on-range-end=true",
                    "--trace=cuda,nvtx,osrt",
                    "--sample=none",
                    "--force-overwrite=true",
                    f"--output={self.nsight_artifact_dir / 'pika_flex_savevideo'}",
                ]
            else:
                profiler_command = [
                    "ncu",
                    "--profile-from-start", "off",
                    "--target-processes", "all",
                    "--set", "basic",
                    "--launch-count", "1",
                    "--kernel-name-base", "demangled",
                    "--kernel-name", f"regex:{self.nsight_kernel_regex}",
                    "--force-overwrite",
                    "--export", str(self.nsight_artifact_dir / "pika_flex_savevideo.ncu-rep"),
                ]
            server_command = profiler_command + server_command
            tool_version = subprocess.run(
                ["nsys" if self.nsight_tool == "nsys" else "ncu", "--version"],
                check=True, capture_output=True, text=True,
            )
            print(
                "PIKA_NSIGHT_TOOL_READY "
                + json.dumps({
                    "tool": self.nsight_tool,
                    "run_id": self.nsight_run_id,
                    "version": tool_version.stdout.strip() or tool_version.stderr.strip(),
                    "kernel_regex": self.nsight_kernel_regex or None,
                }, sort_keys=True),
                flush=True,
            )
        self.server_command = server_command
        self.process = subprocess.Popen(
            server_command,
            cwd=COMFY,
            env=environment,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
        )
        deadline = time.perf_counter() + 60 * 20
        while time.perf_counter() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"ComfyUI exited during startup with code {self.process.returncode}\n{self.log_path.read_text(errors='replace')[-16000:]}")
            try:
                import requests
                response = requests.get("http://127.0.0.1:8188/system_stats", timeout=2)
                if response.ok:
                    self.server_ready_seconds = time.perf_counter() - self.started_at
                    print(f"ComfyUI ready in {self.server_ready_seconds:.3f}s", flush=True)
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise TimeoutError("ComfyUI did not become ready")

    def _preflight_graph(
        self,
        workflow: dict[str, Any],
        *,
        comfyui_profile: str,
        comfyui_ref: str,
        comfyui_commit: str,
        kitchen_version: str,
        release_embeddings: bool,
    ) -> dict[str, Any]:
        import requests
        import importlib.metadata
        import torch

        if (
            comfyui_profile != QUALIFICATION_COMFYUI_PROFILE
            or comfyui_ref != QUALIFICATION_COMFYUI_REF
            or comfyui_commit != QUALIFICATION_COMFYUI_COMMIT
            or kitchen_version != QUALIFICATION_KITCHEN_VERSION
            or release_embeddings
        ):
            raise RuntimeError(
                "SpeedKit qualification is hard-gated to ComfyUI v0.39.0, "
                "commit b0b743566f65daafc423b4fea8a2fbda94b3384a, "
                "Comfy-Kitchen 0.2.36, and release_embeddings=false"
            )
        if not str(torch.__version__).startswith(QUALIFICATION_TORCH_PREFIX):
            raise RuntimeError(f"qualification requires PyTorch {QUALIFICATION_TORCH_PREFIX}.*, got {torch.__version__}")
        if str(torch.version.cuda) != QUALIFICATION_CUDA:
            raise RuntimeError(f"qualification requires CUDA {QUALIFICATION_CUDA}, got {torch.version.cuda}")
        actual_capability = tuple(torch.cuda.get_device_capability(0))
        if actual_capability != QUALIFICATION_COMPUTE_CAPABILITY:
            raise RuntimeError(
                f"qualification requires SM120 / compute capability 12.0, got {actual_capability}"
            )
        gpu_name = torch.cuda.get_device_name(0)
        if "RTX PRO 6000" not in gpu_name.upper():
            raise RuntimeError(f"qualification requires RTX PRO 6000, got {gpu_name!r}")
        try:
            kitchen_actual = importlib.metadata.version("comfy-kitchen")
            triton_actual = importlib.metadata.version("triton")
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError("qualification requires installed Comfy-Kitchen and Triton packages") from error
        if kitchen_actual != QUALIFICATION_KITCHEN_VERSION:
            raise RuntimeError(f"qualification requires Comfy-Kitchen {QUALIFICATION_KITCHEN_VERSION}, got {kitchen_actual}")
        if triton_actual != QUALIFICATION_TRITON:
            raise RuntimeError(f"qualification requires Triton {QUALIFICATION_TRITON}, got {triton_actual}")
        actual_comfy_commit = subprocess.check_output(
            ["git", "-C", COMFY, "rev-parse", "HEAD"], text=True
        ).strip()
        if actual_comfy_commit != QUALIFICATION_COMFYUI_COMMIT:
            raise RuntimeError(
                f"ComfyUI checkout mismatch: expected {QUALIFICATION_COMFYUI_COMMIT}, "
                f"got {actual_comfy_commit}"
            )

        object_info = requests.get("http://127.0.0.1:8188/object_info", timeout=60)
        object_info.raise_for_status()
        registered = object_info.json()
        required_nodes = sorted({
            node.get("class_type")
            for node in workflow.values()
            if isinstance(node, dict) and isinstance(node.get("class_type"), str)
        })
        missing_nodes = [node_id for node_id in required_nodes if node_id not in registered]
        if missing_nodes:
            raise RuntimeError(
                "ComfyUI node-registration preflight failed; refusing to spend GPU time: "
                f"missing={missing_nodes}; log_tail=\n{self.log_path.read_text(errors='replace')[-16000:]}"
            )
        stats = requests.get("http://127.0.0.1:8188/system_stats", timeout=30)
        stats.raise_for_status()
        report = {
            "comfyui_profile": comfyui_profile,
            "comfyui_ref": comfyui_ref,
            "comfyui_commit": comfyui_commit,
            "comfy_kitchen": kitchen_version,
            "release_embeddings": release_embeddings,
            "required_nodes": required_nodes,
            "registered_nodes": len(registered),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "triton": triton_actual,
            "sageattention": importlib.metadata.version("sageattention"),
            "gpu": gpu_name,
            "compute_capability": list(actual_capability),
            "comfyui_actual_commit": actual_comfy_commit,
            "system_stats": stats.json(),
            "output_preflight": (
                "PikaFlexStreamReport performs h264_nvenc, Triton, and file-wrapper "
                "checks inside the ComfyUI server process before denoising"
                if "ComfyStreamerH3BenchmarkOutput" in required_nodes else None
            ),
        }
        print("Preflight passed:\n" + json.dumps(report, indent=2, sort_keys=True), flush=True)
        return report

    def _run_once(
        self,
        workflow: dict[str, Any],
        label: str,
        seed: int,
        *,
        attention_backend: str,
        video_vae_backend: str,
        streaming_output: bool,
        profile_e2e: bool = False,
        nsight_tool: str = "none",
    ) -> dict[str, Any]:
        import requests

        graph = copy.deepcopy(workflow)
        graph["105:15"]["inputs"]["noise_seed"] = seed
        if streaming_output:
            report_node = _find_single_node_id(graph, "PikaFlexStreamReport")
            output_node = _find_single_node_id(graph, "ComfyStreamerH3BenchmarkOutput")
            run_nonce = uuid.uuid4().hex
            graph[report_node]["inputs"]["run_nonce"] = run_nonce
            graph[report_node]["inputs"]["seed"] = seed
            graph[output_node]["inputs"]["filename_prefix"] = (
                f"benchmark/pika_flex_speedkit_stream/{label}_{seed}"
            )
        else:
            suffix = (
                f"_{self.nsight_tool}_{self.nsight_run_id}"
                if self.nsight_tool != "none" else ""
            )
            graph["92"]["inputs"]["filename_prefix"] = (
                f"benchmark/pika_flex_speedkit/{label}_{seed}{suffix}"
            )
        client_id = uuid.uuid4().hex
        log_before = len(self.log_path.read_text(errors="replace"))
        started = time.perf_counter()
        before = _gpu_snapshot()
        response = requests.post(
            "http://127.0.0.1:8188/prompt",
            json={"prompt": graph, "client_id": client_id,
                  "extra_data": {
                      "pika_e2e_profile": profile_e2e,
                      "pika_nsight_profile": nsight_tool if nsight_tool != "none" else None,
                  }},
            timeout=60,
        )
        if not response.ok:
            raise RuntimeError(f"ComfyUI POST /prompt failed: HTTP {response.status_code} {response.text[:12000]}")
        prompt_id = response.json().get("prompt_id")
        if not isinstance(prompt_id, str):
            raise RuntimeError(f"ComfyUI did not return prompt_id: {response.text[:4000]}")

        deadline = time.perf_counter() + 60 * 60
        history: dict[str, Any] | None = None
        while time.perf_counter() < deadline:
            result = requests.get(f"http://127.0.0.1:8188/history/{prompt_id}", timeout=30)
            result.raise_for_status()
            payload = result.json()
            candidate = payload.get(prompt_id)
            if isinstance(candidate, dict):
                status = candidate.get("status") or {}
                if status.get("completed") is True:
                    history = candidate
                    break
                if status.get("status_str") == "error":
                    raise RuntimeError(
                        "ComfyUI prompt failed (strict SpeedKit has no fallback): "
                        + json.dumps(_execution_error_summary(status), sort_keys=True)[:12000]
                    )
            time.sleep(0.25)
        if history is None:
            raise TimeoutError(f"ComfyUI did not complete prompt {prompt_id}")

        finished = time.perf_counter()
        after = _gpu_snapshot()
        log_delta = self.log_path.read_text(errors="replace")[log_before:].splitlines()
        if nsight_tool != "none":
            starts = [line for line in log_delta if "PIKA_NSIGHT_CAPTURE_START" in line]
            stops = [line for line in log_delta if "PIKA_NSIGHT_CAPTURE_STOP" in line]
            ready = [line for line in log_delta if "PIKA_NSIGHT_CAPTURE_READY" in line]
            if len(starts) != 1 or len(stops) != 1 or len(ready) != 1:
                raise RuntimeError(
                    f"Nsight capture markers are incomplete for {label}: "
                    f"starts={starts[-3:]}, stops={stops[-3:]}, ready={ready[-3:]}"
                )
        evidence = _speedkit_evidence(log_delta)
        stream_evidence = _streaming_evidence(log_delta) if streaming_output else None
        profile_summary = None
        if profile_e2e:
            profile_path = Path("/tmp/comfy/output/profiles") / f"{prompt_id}.summary.json"
            if not profile_path.is_file():
                raise RuntimeError(f"PyTorch profiler summary missing for {prompt_id}; log tail: {log_delta[-30:]}")
            profile_summary = json.loads(profile_path.read_text(encoding="utf-8"))
            if profile_summary.get("prompt_id") != prompt_id or not profile_summary.get("torch_ranges"):
                raise RuntimeError(f"PyTorch profiler did not record this prompt: {profile_summary!r}")
            trace_path = profile_path.with_name(f"{prompt_id}.trace.json")
            if not trace_path.is_file() or trace_path.stat().st_size == 0:
                raise RuntimeError(f"PyTorch profiler trace is empty or missing: {trace_path}")
            target_dir = Path("/weights/benchmark_results/profiles")
            target_dir.mkdir(parents=True, exist_ok=True)
            for source in (profile_path, trace_path):
                shutil.copy2(source, target_dir / source.name)
            profile_summary["volume_trace_path"] = f"benchmark_results/profiles/{trace_path.name}"
            profile_summary["volume_summary_path"] = f"benchmark_results/profiles/{profile_path.name}"
        sage_lines = _sage_lines(log_delta)
        sage_fallback_lines = _sage_fallback_lines(log_delta)
        sage_dispatch_seen = any("attention_backend=sage" in line for line in evidence["hit_reports"])
        vae_lines = [line for line in log_delta if "[H3VAE-PyOpt]" in line]
        native_int8_vae_lines = [
            line for line in log_delta if "H3 VAE guard verified" in line
        ]
        if video_vae_backend == "pyopt_int8_decoder":
            if not any("decode #" in line for line in vae_lines):
                raise RuntimeError(f"PyOpt INT8 decode evidence missing for {label}")
            if any(re.search(r"fallback|failed|error", line, re.IGNORECASE) for line in vae_lines):
                raise RuntimeError(f"PyOpt emitted failure/fallback evidence for {label}: {vae_lines[-20:]}")
        if not evidence["complete_50_block_hit_report"]:
            raise RuntimeError(
                f"SpeedKit hit proof missing or incomplete for {label}; log evidence:\n"
                + "\n".join(log_delta[-160:])
            )
        if evidence["failure_or_fallback_lines"]:
            raise RuntimeError(
                f"SpeedKit emitted failure/fallback evidence for {label}:\n"
                + "\n".join(evidence["failure_or_fallback_lines"][-20:])
            )
        if attention_backend == "sage" and sage_fallback_lines:
            raise RuntimeError(
                "Sage attention emitted fallback evidence; refusing to report a Sage timing:\n"
                + "\n".join(sage_fallback_lines[-20:])
            )

        item = {
            "label": label,
            "seed": seed,
            "prompt_id": prompt_id,
            "wall_seconds": finished - started,
            "comfy_execution_seconds": _latest_comfy_execution_seconds(self.log_path),
            "gpu_before": before,
            "gpu_after": after,
            "speedkit_evidence": evidence,
            "sage_log_evidence": sage_lines,
            "sage_fallback_evidence": sage_fallback_lines,
            "sage_dispatch_seen": sage_dispatch_seen,
            "pyopt_vae_evidence": vae_lines,
            "native_int8_vae_evidence": native_int8_vae_lines,
            "outputs": _output_metadata(history),
            "streaming_output_evidence": stream_evidence,
            "diagnostic_profile": profile_summary,
            "nsight_tool": nsight_tool if nsight_tool != "none" else None,
        }
        print(
            f"{label}: wall={item['wall_seconds']:.3f}s "
            f"comfy={item['comfy_execution_seconds']}s "
            f"speedkit=50-block-hit attention={attention_backend} "
            f"output={'comfystreamer_nvenc' if streaming_output else 'native_save_video'}",
            flush=True,
        )
        return item

    def _terminate_process(self) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

    def _collect_nsight_artifacts(self, *, request: dict[str, Any]) -> dict[str, Any]:
        if self.nsight_tool == "none" or self.nsight_artifact_dir is None:
            return {}

        # Nsight Compute writes its report when the target exits. Nsight Systems
        # may flush asynchronously after cudaProfilerStop; stopping the server
        # here gives both tools a deterministic report boundary.
        self._terminate_process()
        suffix = ".nsys-rep" if self.nsight_tool == "nsys" else ".ncu-rep"
        deadline = time.perf_counter() + 60
        reports: list[Path] = []
        while time.perf_counter() < deadline:
            reports = [
                path for path in self.nsight_artifact_dir.glob(f"*{suffix}")
                if path.is_file() and path.stat().st_size > 0
            ]
            if reports:
                break
            time.sleep(1)
        if len(reports) != 1:
            raise RuntimeError(
                f"Expected exactly one non-empty {self.nsight_tool} report in "
                f"{self.nsight_artifact_dir}, found {reports!r}"
            )

        report = reports[0]
        analysis: dict[str, Any] = {}
        if self.nsight_tool == "nsys":
            for name in ("cuda_gpu_kern_sum", "cuda_api_sum", "nvtx_sum"):
                command = ["nsys", "stats", "--report", name, "--format", "column", str(report)]
                completed = subprocess.run(command, capture_output=True, text=True)
                output_path = self.nsight_artifact_dir / f"{name}.txt"
                output_path.write_text(
                    completed.stdout + ("\nSTDERR:\n" + completed.stderr if completed.stderr else ""),
                    encoding="utf-8",
                )
                analysis[name] = {
                    "returncode": completed.returncode,
                    "path": str(output_path),
                    "bytes": output_path.stat().st_size,
                }

        files = []
        for path in sorted(self.nsight_artifact_dir.iterdir()):
            if not path.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({
                "path": str(path),
                "relative_path": str(path.relative_to(NSIGHT_ARTIFACT_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": digest,
            })
        manifest = {
            "schema": "pika-flex-modal-nsight-profile/1",
            "tool": self.nsight_tool,
            "run_id": self.nsight_run_id,
            "kernel_regex": self.nsight_kernel_regex or None,
            "request": request,
            "profiler_command": self.server_command,
            "files": files,
            "analysis": analysis,
        }
        manifest_path = self.nsight_artifact_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        weights.commit()
        print("PIKA_NSIGHT_ARTIFACTS_READY " + json.dumps(manifest, sort_keys=True), flush=True)
        return manifest

    @modal.method()
    def preflight(
        self,
        workflow: dict[str, Any],
        *,
        width: int,
        height: int,
        comfyui_profile: str = QUALIFICATION_COMFYUI_PROFILE,
        comfyui_ref: str = QUALIFICATION_COMFYUI_REF,
        comfyui_commit: str = QUALIFICATION_COMFYUI_COMMIT,
        kitchen_version: str = QUALIFICATION_KITCHEN_VERSION,
        release_embeddings: bool = False,
    ) -> str:
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError(f"width and height must be positive multiples of 32, got {width}x{height}")
        workflow = copy.deepcopy(workflow)
        workflow["151"]["inputs"]["value"] = width
        workflow["152"]["inputs"]["value"] = height
        report = self._preflight_graph(
            workflow,
            comfyui_profile=comfyui_profile,
            comfyui_ref=comfyui_ref,
            comfyui_commit=comfyui_commit,
            kitchen_version=kitchen_version,
            release_embeddings=release_embeddings,
        )
        report["preflight_only"] = True
        report["shape"] = [width, height]
        print("Preflight-only validation passed:\n" + json.dumps(report, indent=2, sort_keys=True), flush=True)
        return json.dumps(report, sort_keys=True)

    @modal.method()
    def benchmark(
        self,
        workflow: dict[str, Any],
        first_frame_name: str,
        first_frame_bytes: bytes,
        warmup_runs: int = 5,
        measured_runs: int = 5,
        base_seed: int = 257954614085182,
        width: int = CONFIG_WIDTH,
        height: int = CONFIG_HEIGHT,
        attention_backend: str = CONFIG_ATTENTION_BACKEND,
        video_vae_backend: str = CONFIG_VIDEO_VAE_BACKEND,
        comfyui_profile: str = QUALIFICATION_COMFYUI_PROFILE,
        comfyui_ref: str = QUALIFICATION_COMFYUI_REF,
        comfyui_commit: str = QUALIFICATION_COMFYUI_COMMIT,
        kitchen_version: str = QUALIFICATION_KITCHEN_VERSION,
        release_embeddings: bool = False,
        streaming_output: bool = False,
        profile_e2e: bool = False,
        nsight_tool: str = "none",
    ) -> str:
        if nsight_tool != self.nsight_tool:
            raise RuntimeError(
                f"Nsight tool mismatch between class parameter {self.nsight_tool!r} "
                f"and benchmark request {nsight_tool!r}"
            )
        if profile_e2e and nsight_tool != "none":
            raise ValueError("PyTorch and Nsight profiling cannot be enabled together")
        if nsight_tool != "none" and measured_runs != 1:
            raise ValueError("Nsight capture requires exactly one measured request after warmups")
        if attention_backend not in ("dense_int8", "sage"):
            raise ValueError(f"Unsupported SpeedKit attention backend: {attention_backend!r}")
        if video_vae_backend not in ("native_fp16", "pyopt_int8_decoder", "native_int8_convrot"):
            raise ValueError(f"Unsupported video VAE backend: {video_vae_backend!r}")
        if attention_backend != CONFIG_ATTENTION_BACKEND:
            raise ValueError(
                f"This standalone runner is pinned to {CONFIG_ATTENTION_BACKEND!r} attention"
            )
        if video_vae_backend != CONFIG_VIDEO_VAE_BACKEND:
            raise ValueError(
                f"This standalone runner is pinned to {CONFIG_VIDEO_VAE_BACKEND!r} video VAE"
            )
        if video_vae_backend == "pyopt_int8_decoder" and attention_backend != "dense_int8":
            raise ValueError("PyOpt INT8 VAE qualification requires SpeedKit dense INT8 attention")
        vae_node = workflow.get("105:11", {})
        expected_node = "H3VAEPyOptLoader" if video_vae_backend == "pyopt_int8_decoder" else "VAELoader"
        if vae_node.get("class_type") != expected_node:
            raise RuntimeError(f"Video VAE graph mismatch: expected {expected_node}, got {vae_node.get('class_type')}")
        if video_vae_backend == "pyopt_int8_decoder":
            vae_inputs = vae_node.get("inputs", {})
            required = {"int8_decode": True, "int8_encode": False, "decode_fusions": True,
                        "dtype": "fp16", "tile_batch": 4, "model_code_dir": PYOPT_MODEL_CODE_ROOT}
            if any(vae_inputs.get(key) != value for key, value in required.items()):
                raise RuntimeError(f"PyOpt INT8 VAE graph settings mismatch: expected {required}")
        if video_vae_backend == "native_int8_convrot":
            if vae_node.get("inputs", {}).get("vae_name") != Path(NATIVE_INT8_VAE_FILE).name:
                raise RuntimeError("Native INT8 arm does not load the matching INT8 ConvRot VAE")
            if workflow.get("160", {}).get("class_type") != "H3VAEInt8Guard":
                raise RuntimeError("Native INT8 arm lacks its strict VAE guard")
            if any(workflow[node]["inputs"].get("vae") != ["160", 0]
                   for node in ("105:10", "105:104")):
                raise RuntimeError("Native INT8 VAE must feed both I2V encoding and output decoding")
        if streaming_output:
            _find_single_node_id(workflow, "PikaFlexStreamReport")
            _find_single_node_id(workflow, "PikaFlexStreamingVideoDecode")
            _find_single_node_id(workflow, "ComfyStreamerH3BenchmarkOutput")
            if "92" in workflow:
                raise RuntimeError("Streaming output graph still contains the SaveVideo node")
        if profile_e2e and not (streaming_output and attention_backend == "dense_int8"
                                and video_vae_backend == "native_int8_convrot"):
            raise ValueError("E2E profile is pinned to the best dense INT8/native INT8 VAE/streaming graph")
        if profile_e2e and measured_runs != 1:
            raise ValueError("Profile exactly one measured request after warmup")
        if warmup_runs < 1:
            raise ValueError("warmup_runs must be positive")
        if measured_runs < 1:
            raise ValueError("measured_runs must be positive")
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError(f"width and height must be positive multiples of 32, got {width}x{height}")
        workflow = copy.deepcopy(workflow)
        workflow["151"]["inputs"]["value"] = width
        workflow["152"]["inputs"]["value"] = height
        self.preflight_report = self._preflight_graph(
            workflow,
            comfyui_profile=comfyui_profile,
            comfyui_ref=comfyui_ref,
            comfyui_commit=comfyui_commit,
            kitchen_version=kitchen_version,
            release_embeddings=release_embeddings,
        )
        Path("/tmp/comfy/input", first_frame_name).write_bytes(first_frame_bytes)
        workflow["114"]["inputs"]["image"] = first_frame_name
        workflow["115"]["inputs"]["image"] = ""

        warmups = [
            self._run_once(
                workflow,
                f"warmup_{index + 1}",
                base_seed + index,
                attention_backend=attention_backend,
                video_vae_backend=video_vae_backend,
                streaming_output=streaming_output,
                nsight_tool="none",
            )
            for index in range(warmup_runs)
        ]
        measured_workflow = workflow
        if profile_e2e:
            # An identical image under a new filename invalidates only the
            # conditioning branch. It forces text and I2V encode to execute
            # while retaining the warmed model weights and exact image pixels.
            source = Path("/tmp/comfy/input", first_frame_name)
            profile_name = f"{source.stem}_pika_profile_{uuid.uuid4().hex}{source.suffix}"
            shutil.copy2(source, source.with_name(profile_name))
            measured_workflow = copy.deepcopy(workflow)
            measured_workflow["114"]["inputs"]["image"] = profile_name
        measured = [
            self._run_once(
                measured_workflow,
                f"steady_{index + 1}",
                base_seed + warmup_runs + index,
                attention_backend=attention_backend,
                video_vae_backend=video_vae_backend,
                streaming_output=streaming_output,
                profile_e2e=profile_e2e,
                nsight_tool=nsight_tool,
            )
            for index in range(measured_runs)
        ]
        if profile_e2e:
            profiled = measured[0]["diagnostic_profile"]
            required = {"MiniMaxH3ImageToVideo", "SamplerCustomAdvanced",
                        "PikaFlexStreamingVideoDecode", "ComfyStreamerH3BenchmarkVAEDecodeAudio",
                        "ComfyStreamerH3BenchmarkOutput"}
            seen = {row["class_type"] for row in profiled["node_wall_ms"]}
            ranges = {row["name"] for row in profiled["torch_ranges"]}
            if not required.issubset(seen) or not {
                "pika/substage/text_encode", "pika/substage/video_vae_encode",
                "pika/substage/dit_forward",
            }.issubset(ranges):
                raise RuntimeError(f"E2E profiler missed required stages: nodes={sorted(seen)}, ranges={sorted(ranges)}")
            if len(profiled["model_forward_wall_ms"]) != 6:
                raise RuntimeError(
                    "E2E profiler expected exactly six transformer forwards; "
                    f"observed {len(profiled['model_forward_wall_ms'])}"
                )
            profiled["conditioning_cache_refresh"] = {
                "method": "same_input_bytes_new_filename",
                "source_filename": first_frame_name,
                "profile_filename": profile_name,
                "source_sha256": hashlib.sha256(first_frame_bytes).hexdigest(),
            }
        if attention_backend == "sage" and not all(
            item["sage_dispatch_seen"] for item in [*warmups, *measured]
        ):
            raise RuntimeError("Sage backend dispatch evidence was missing from at least one completed run")
        if video_vae_backend == "pyopt_int8_decoder":
            first_logs = warmups[0]["pyopt_vae_evidence"]
            if not any("encode #" in line for line in first_logs):
                raise RuntimeError("PyOpt first-frame encode evidence missing on the initial prompt")
            if not any("experimental comfy-kitchen INT8 FFNs: 36" in line for line in first_logs):
                raise RuntimeError("PyOpt did not prove that all 36 VAE decoder FFNs use INT8")
            if not any("runtime ready:" in line and "int8_decode=True" in line and
                       "int8_encode=False" in line and "decode_fusions=True" in line
                       for line in first_logs):
                raise RuntimeError("PyOpt INT8 decoder runtime initialization evidence missing")
        if video_vae_backend == "native_int8_convrot":
            if not any("144/144 INT8 ConvRot" in line
                       for item in warmups for line in item["native_int8_vae_evidence"]):
                raise RuntimeError("ComfyUI native INT8 VAE did not pass its 36-block guard")
        nsight_manifest = self._collect_nsight_artifacts(
            request={
                "attention_backend": attention_backend,
                "video_vae_backend": video_vae_backend,
                "streaming_output": streaming_output,
                "profile_e2e": profile_e2e,
                "nsight_tool": nsight_tool,
                "warmup_runs": warmup_runs,
                "measured_runs": measured_runs,
                "base_seed": base_seed,
                "shape": [width, height],
            }
        )
        steady_wall = [item["wall_seconds"] for item in measured]
        steady_comfy = [item["comfy_execution_seconds"] for item in measured if item["comfy_execution_seconds"] is not None]
        import torch

        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "app": APP_NAME,
            "gpu_request": GPU,
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "torch": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "comfyui_profile": comfyui_profile,
            "comfyui_commit": comfyui_commit,
            "comfy_kitchen": kitchen_version,
            "speedkit_source_commit": SPEEDKIT_SOURCE_COMMIT,
            "speedkit_embedded_source_sha256": SPEEDKIT_EMBEDDED_SOURCE_SHA256,
            "pyopt_source_commit": PYOPT_SOURCE_COMMIT if video_vae_backend == "pyopt_int8_decoder" else None,
            "pyopt_model_code_revision": PYOPT_MODEL_REVISION if video_vae_backend == "pyopt_int8_decoder" else None,
            "native_int8_vae_revision": NATIVE_INT8_VAE_REVISION if video_vae_backend == "native_int8_convrot" else None,
            "comfy_server_ready_seconds": self.server_ready_seconds,
            "preflight": self.preflight_report,
            "contract": {
                "attention": attention_backend,
                "video_vae": video_vae_backend,
                "sage_override_requested": attention_backend == "sage",
                "speedkit_strict": True,
                "release_embeddings": release_embeddings,
                "sol_attention": False,
                "lora": "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
                "lora_strength": 1.0,
                "sampler": "lcm",
                "steps": 6,
                "shape": [width, height],
                "frames": 124,
                "fps": 24,
                "offload_requested": False,
                "kernel_surfaces": [
                    "SM120 ConvRot GEMMs",
                    "fused norm/modulation/quantization",
                    "QKV and RoPE preparation",
                    "SageAttention" if attention_backend == "sage" else "dense INT8 attention",
                    "FC1/FC2 epilogues",
                ],
                "output_optimization": (
                    "comfystreamer_temporal_decode_triton_rgb24_nvenc"
                    if streaming_output else "native_save_video"
                ),
                "output_backend": "h264_nvenc" if streaming_output else "native_save_video",
                "comfystreamer_source_commit": (
                    COMFYSTREAMER_SOURCE_COMMIT if streaming_output else None
                ),
            },
            "streaming_output": streaming_output,
            "diagnostic_profile": measured[0]["diagnostic_profile"] if profile_e2e else None,
            "nsight_profile": nsight_manifest or None,
            "warmup_runs": warmups,
            "steady_runs": measured,
            "steady_wall_summary_seconds": {
                "median": statistics.median(steady_wall),
                "mean": statistics.fmean(steady_wall),
                "min": min(steady_wall),
                "max": max(steady_wall),
            },
            "steady_comfy_execution_summary_seconds": (
                {
                    "median": statistics.median(steady_comfy),
                    "mean": statistics.fmean(steady_comfy),
                    "min": min(steady_comfy),
                    "max": max(steady_comfy),
                }
                if steady_comfy else None
            ),
            "warmup_first_vs_later": {
                "first_exact_pika_wall_seconds": warmups[0]["wall_seconds"],
                "later_exact_pika_wall_seconds": [item["wall_seconds"] for item in warmups[1:]],
            },
            "graph_sha256": hashlib.sha256(
                json.dumps(workflow, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }
        preview = measured[-1]["outputs"][0] if measured[-1]["outputs"] else None
        if preview is None:
            raise RuntimeError("SpeedKit benchmark produced no output artifact to preview")
        preview_source = (
            Path("/tmp/comfy/output")
            / preview["subfolder"]
            / preview["filename"]
        )
        if not preview_source.is_file() or preview_source.stat().st_size == 0:
            raise RuntimeError(f"SpeedKit preview artifact is missing or empty: {preview_source}")
        output_tag = "comfystreamer" if streaming_output else "native_save_video"
        artifact_suffix = (
            f"_nsight_{self.nsight_tool}_{self.nsight_run_id}"
            if self.nsight_tool != "none" else ""
        )
        preview_target = Path(
            f"/weights/benchmark_results/pika_flex_speedkit_{comfyui_profile}_{attention_backend}_"
            f"{video_vae_backend}_{output_tag}{artifact_suffix}_preview.mp4"
        )
        preview_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview_source, preview_target)
        result["preview_artifact"] = {
            "volume_path": f"benchmark_results/{preview_target.name}",
            "source_filename": preview["filename"],
            "bytes": preview_target.stat().st_size,
            "seed": measured[-1]["seed"],
        }
        serialized = json.dumps(result, indent=2, sort_keys=True)
        remote_result = (
            Path("/weights/benchmark_results")
            / f"pika_flex_modal_speedkit_{comfyui_profile}_{attention_backend}_{video_vae_backend}_"
            f"{output_tag}{artifact_suffix}.json"
        )
        remote_result.parent.mkdir(parents=True, exist_ok=True)
        remote_result.write_text(serialized + "\n", encoding="utf-8")
        weights.commit()
        print(serialized, flush=True)
        return serialized

    @modal.exit()
    def stop(self) -> None:
        self._terminate_process()
        handle = getattr(self, "log_handle", None)
        if handle is not None:
            handle.close()


@app.local_entrypoint()
def main(
    workflow_path: str = str(WORKFLOW_DEFAULT),
    first_frame_path: str = str(FIRST_FRAME_DEFAULT),
    warmup_runs: int = 5,
    measured_runs: int = 5,
    base_seed: int = 257954614085182,
    result_path: str = str(RESULTS_DEFAULT),
    width: int = CONFIG_WIDTH,
    height: int = CONFIG_HEIGHT,
    attention_backend: str = CONFIG_ATTENTION_BACKEND,
    video_vae_backend: str = CONFIG_VIDEO_VAE_BACKEND,
    streaming_output: bool = False,
    profile_e2e: bool = False,
    preflight_only: bool = False,
    nsight_tool: str = "none",
    nsight_kernel_regex: str = "",
    nsight_run_id: str = "",
    preflight_tools: bool = False,
) -> None:
    workflow_file = Path(workflow_path).expanduser().resolve()
    first_frame_file = Path(first_frame_path).expanduser().resolve()
    if not workflow_file.is_file():
        raise FileNotFoundError(workflow_file)
    if not first_frame_file.is_file():
        raise FileNotFoundError(first_frame_file)
    if warmup_runs < 1:
        raise ValueError("warmup_runs must be positive")
    if attention_backend != CONFIG_ATTENTION_BACKEND:
        raise ValueError(
            f"This standalone runner is pinned to {CONFIG_ATTENTION_BACKEND!r} attention"
        )
    if video_vae_backend != CONFIG_VIDEO_VAE_BACKEND:
        raise ValueError(
            f"This standalone runner is pinned to {CONFIG_VIDEO_VAE_BACKEND!r} video VAE"
        )
    if (width, height) != (CONFIG_WIDTH, CONFIG_HEIGHT):
        raise ValueError(
            f"This standalone runner is pinned to {CONFIG_WIDTH}x{CONFIG_HEIGHT}"
        )
    if streaming_output:
        raise ValueError(
            "This standalone runner is pinned to native SaveVideo; use the canonical "
            "runner for the ComfyStreamerH3 output arm"
        )
    if profile_e2e and measured_runs != 1:
        raise ValueError("Use one measured run for the diagnostic PyTorch profile")
    if nsight_tool not in ("none", "nsys", "ncu"):
        raise ValueError(f"nsight_tool must be one of none, nsys, ncu; got {nsight_tool!r}")
    if profile_e2e and nsight_tool != "none":
        raise ValueError("PyTorch and Nsight profiling cannot be enabled together")
    if nsight_tool != "none" and measured_runs != 1:
        raise ValueError("Nsight profiling requires exactly one measured request after warmups")
    if nsight_tool == "ncu" and not nsight_kernel_regex:
        raise ValueError("Nsight Compute requires --nsight-kernel-regex from the Systems capture")
    if nsight_tool != "none" and not nsight_run_id:
        nsight_run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    if preflight_tools:
        print(json.dumps(preflight_nsight_tools.remote(), indent=2, sort_keys=True), flush=True)
        return
    actual_speedkit_hash = _speedkit_embedded_source_sha256()
    if actual_speedkit_hash != SPEEDKIT_EMBEDDED_SOURCE_SHA256:
        raise RuntimeError(
            "Packaged SpeedKit source changed; expected "
            f"{SPEEDKIT_EMBEDDED_SOURCE_SHA256}, got {actual_speedkit_hash}"
        )

    from pika_flex_workflow import (
        apply_speedkit_sm120,
        apply_speedkit_sm120_with_sage,
        apply_speedkit_pyopt_int8_decoder,
        apply_speedkit_native_int8_vae,
        apply_comfystreamer_output_stream,
        load_workflow,
        graph_sha256,
        validate_variant,
    )

    if video_vae_backend == "pyopt_int8_decoder":
        if attention_backend != "dense_int8":
            raise ValueError("The PyOpt INT8 VAE qualification arm requires SpeedKit dense INT8 attention")
        graph = apply_speedkit_pyopt_int8_decoder(
            load_workflow(workflow_file), release_embeddings=RELEASE_EMBEDDINGS,
        )
    elif video_vae_backend == "native_int8_convrot":
        graph = apply_speedkit_native_int8_vae(
            load_workflow(workflow_file),
            release_embeddings=RELEASE_EMBEDDINGS,
            attention_backend=attention_backend,
        )
    elif video_vae_backend != "native_fp16":
        raise ValueError(f"Unsupported video VAE backend: {video_vae_backend!r}")
    elif attention_backend == "sage":
        graph = apply_speedkit_sm120_with_sage(
            load_workflow(workflow_file),
            release_embeddings=RELEASE_EMBEDDINGS,
        )
    elif attention_backend == "dense_int8":
        graph = apply_speedkit_sm120(
            load_workflow(workflow_file),
            release_embeddings=RELEASE_EMBEDDINGS,
        )
        validate_variant(graph, "speedkit_sm120")
    else:
        raise ValueError(f"Unsupported SpeedKit attention backend: {attention_backend!r}")
    if streaming_output:
        if video_vae_backend != "native_int8_convrot":
            raise ValueError(
                "ComfyStreamerH3 qualification is pinned to SpeedKit dense INT8 "
                "+ native INT8 VAE"
            )
        graph = apply_comfystreamer_output_stream(graph)
    print(f"Starting isolated {APP_NAME}; graph={graph_sha256(graph)}; GPU={GPU}", flush=True)
    print("SpeedKit strict mode is enabled; any unsupported shape, verification mismatch, or fallback aborts the run.", flush=True)
    print(f"SpeedKit attention backend: {attention_backend}", flush=True)
    print(f"Video VAE backend: {video_vae_backend}", flush=True)
    print(
        "Output optimization: "
        f"{'ComfyStreamerH3 temporal NVENC' if streaming_output else 'native SaveVideo'}",
        flush=True,
    )
    print(json.dumps(ensure_assets.remote(
        include_pyopt=video_vae_backend == "pyopt_int8_decoder",
        include_native_int8=video_vae_backend == "native_int8_convrot",
    ), indent=2, sort_keys=True), flush=True)
    if video_vae_backend == "pyopt_int8_decoder":
        print(json.dumps(preflight_pyopt_int8.remote(), indent=2, sort_keys=True), flush=True)
    if video_vae_backend == "native_int8_convrot":
        print(json.dumps(preflight_native_int8_vae.remote(), indent=2, sort_keys=True), flush=True)
    if preflight_only:
        preflight_json = PikaFlexSpeedKitBenchmark().preflight.remote(
            workflow=graph,
            width=width,
            height=height,
            comfyui_profile=COMFYUI_PROFILE,
            comfyui_ref=COMFYUI_REF,
            comfyui_commit=COMFYUI_COMMIT,
            kitchen_version=KITCHEN_VERSION,
            release_embeddings=RELEASE_EMBEDDINGS,
        )
        print(preflight_json, flush=True)
        return
    result_json = PikaFlexSpeedKitBenchmark(
        nsight_tool=nsight_tool,
        nsight_kernel_regex=nsight_kernel_regex,
        nsight_run_id=nsight_run_id,
    ).benchmark.remote(
        workflow=graph,
        first_frame_name=first_frame_file.name,
        first_frame_bytes=first_frame_file.read_bytes(),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        base_seed=base_seed,
        width=width,
        height=height,
        attention_backend=attention_backend,
        video_vae_backend=video_vae_backend,
        comfyui_profile=COMFYUI_PROFILE,
        comfyui_ref=COMFYUI_REF,
        comfyui_commit=COMFYUI_COMMIT,
        kitchen_version=KITCHEN_VERSION,
        release_embeddings=RELEASE_EMBEDDINGS,
        streaming_output=streaming_output,
        profile_e2e=profile_e2e,
        nsight_tool=nsight_tool,
    )
    result = json.loads(result_json)
    default_result_path = result_path == str(RESULTS_DEFAULT)
    if nsight_tool != "none" and default_result_path:
        result_path = str(
            Path(__file__).resolve().parent.parent / "results"
            / f"pika_flex_modal_speedkit_{COMFYUI_PROFILE}_{attention_backend}_{video_vae_backend}_nsight_{nsight_tool}_{width}x{height}_{nsight_run_id}.json"
        )
    elif (video_vae_backend != "native_fp16" or streaming_output) and default_result_path:
        output_tag = "comfystreamer" if streaming_output else "native_save_video"
        result_path = str(
            Path(__file__).resolve().parent.parent / "results"
            / f"pika_flex_modal_speedkit_{COMFYUI_PROFILE}_{attention_backend}_{video_vae_backend}_{output_tag}_{width}x{height}.json"
        )
    output_path = Path(result_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved benchmark result to {output_path}", flush=True)
