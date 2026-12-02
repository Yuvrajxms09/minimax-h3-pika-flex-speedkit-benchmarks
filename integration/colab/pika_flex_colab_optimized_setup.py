"""Paste this entire file into one Colab cell before starting ComfyUI.

The notebook already installs ComfyUI, KJNodes, SageAttention, the base H3
weights, the audio/FP16 video VAEs, and the Pika Flex LoRA.  This cell adds
only the dependencies and artifacts needed by the two optimized runners:

* SpeedKit's SM120 kernels and ComfyUI node;
* the strict native INT8 ConvRot VAE guard node; and
* Comfy-Org's pinned native INT8 video VAE checkpoint.

It intentionally has top-level execution because this file is a notebook
cell artifact, not a command-line entry point.  It does not start ComfyUI or
submit a workflow.  Restart the ComfyUI process after this cell completes.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


# The setup is deliberately pinned to the environment used by the benchmark.
COMFYUI_COMMIT = "b0b743566f65daafc423b4fea8a2fbda94b3384a"
CUDA_VERSION = "13.0"
PYTORCH_VERSION_PREFIX = "2.12.0"
TRITON_VERSION = "3.7.0"
COMFY_KITCHEN_VERSION = "0.2.36"
SAGEATTENTION_VERSION = "2.2.0"

BENCHMARK_REPOSITORY = (
    "https://github.com/Yuvrajxms09/minimax-h3-pika-flex-speedkit-benchmarks.git"
)
BENCHMARK_TAG = "colab-speedkit-v1"
BENCHMARK_COMMIT = "e98b0d0723a66a0bb80590a2cf69aa49226ec419"
CUTLASS_TAG = "v4.5.0"

HF_REPOSITORY = "Comfy-Org/MiniMax-H3"
NATIVE_INT8_VAE_REVISION = "4b53a35191437de05370da548e59aeabe2a5a09a"
NATIVE_INT8_VAE = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
NATIVE_INT8_VAE_BYTES = 2_811_065_184

COMFY_ROOT = (
    Path(os.environ.get("COMFY_ROOT", "/content/ComfyUI")).expanduser().resolve()
)
MODELS_ROOT = COMFY_ROOT / "models"
CUSTOM_NODES_ROOT = COMFY_ROOT / "custom_nodes"
BENCHMARK_ROOT = (
    Path(
        os.environ.get(
            "PIKA_FLEX_BENCHMARK_ROOT",
            "/content/minimax_h3_pika_flex_speedkit_benchmarks",
        )
    )
    .expanduser()
    .resolve()
)
CUTLASS_ROOT = (
    Path(os.environ.get("PIKA_FLEX_CUTLASS_ROOT", "/content/h3-cutlass"))
    .expanduser()
    .resolve()
)


def _secret(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        from google.colab import userdata

        return (userdata.get(name) or "").strip()
    except Exception:
        return ""


def _run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    rendered = " ".join(shlex.quote(str(part)) for part in command)
    print(f"$ {rendered}", flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _capture(command: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def _require_file(path: Path, description: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"{description} is missing or empty: {path}")


def _require_directory(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{description} is missing: {path}")


def _require_git_commit(repository: Path, expected: str, description: str) -> None:
    actual = _capture(["git", "rev-parse", "HEAD"], cwd=repository)
    if actual != expected:
        raise RuntimeError(
            f"{description} is at {actual}, but this setup requires {expected}. "
            "Use the pinned checkout; do not continue with a different source."
        )


def _check_runtime_before_mutation() -> dict[str, str]:
    """Reject an incompatible runtime before pip installs or kernel builds."""

    _require_directory(COMFY_ROOT, "ComfyUI checkout")
    _require_directory(COMFY_ROOT / ".git", "ComfyUI Git metadata")
    _require_git_commit(COMFY_ROOT, COMFYUI_COMMIT, "ComfyUI")

    import torch

    torch_version = str(torch.__version__)
    cuda_version = str(torch.version.cuda)
    capability = (
        tuple(torch.cuda.get_device_capability(0))
        if torch.cuda.is_available()
        else None
    )
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required before installing the SM120 kernels."
        )
    if cuda_version != CUDA_VERSION:
        raise RuntimeError(
            f"This setup requires PyTorch CUDA {CUDA_VERSION}, found {cuda_version}. "
            "The notebook's CUDA 12.1 install must be replaced with the CUDA 13.0 "
            "PyTorch install before running this cell."
        )
    if not torch_version.startswith(PYTORCH_VERSION_PREFIX):
        raise RuntimeError(
            f"This setup requires PyTorch {PYTORCH_VERSION_PREFIX}+cu130, found "
            f"{torch_version}."
        )
    if capability != (12, 0):
        raise RuntimeError(
            f"This setup builds SM120 kernels and requires compute capability 12.0; "
            f"found {capability} on {device_name!r}."
        )
    if "RTX PRO 6000" not in device_name.upper():
        raise RuntimeError(
            f"The qualification target is RTX PRO 6000; found {device_name!r}. "
            "Do not label another GPU as the production result."
        )

    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA 13 nvcc is not on PATH; the SM120 build cannot start.")
    nvcc_version = _capture([nvcc, "--version"])
    if "release 13.0" not in nvcc_version:
        raise RuntimeError(
            "CUDA 13.0 nvcc is required for the pinned build; found:\n" + nvcc_version
        )

    kjnodes = CUSTOM_NODES_ROOT / "ComfyUI-KJNodes"
    _require_directory(kjnodes, "ComfyUI-KJNodes from the existing notebook setup")

    try:
        sage_version = importlib.metadata.version("sageattention")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "SageAttention is not installed. Run the notebook's existing SageAttention "
            "cell after the CUDA 13 PyTorch install, then rerun this setup cell."
        ) from exc
    if sage_version != SAGEATTENTION_VERSION:
        raise RuntimeError(
            f"SageAttention {SAGEATTENTION_VERSION} is required; found {sage_version}."
        )

    return {
        "comfyui_commit": COMFYUI_COMMIT,
        "torch": torch_version,
        "cuda": cuda_version,
        "gpu": device_name,
        "compute_capability": ".".join(map(str, capability)),
        "nvcc": nvcc,
        "sageattention": sage_version,
    }


def _install_extra_dependencies() -> dict[str, str]:
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            f"comfy-kitchen=={COMFY_KITCHEN_VERSION}",
            f"triton=={TRITON_VERSION}",
            "av>=14,<16",
            "huggingface-hub<2.0",
        ]
    )
    _run([sys.executable, "-m", "pip", "check"])
    return {
        "comfy-kitchen": importlib.metadata.version("comfy-kitchen"),
        "triton": importlib.metadata.version("triton"),
        "av": importlib.metadata.version("av"),
        "huggingface-hub": importlib.metadata.version("huggingface-hub"),
    }


def _validate_existing_model_assets() -> None:
    # These are intentionally not downloaded here; Cell 2 already owns them.
    existing_assets = (
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "loras/pika_h3_flex_fl2va_v1_bf16.safetensors",
        "loras/minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
    )
    for relative in existing_assets:
        _require_file(MODELS_ROOT / relative, f"existing notebook asset {relative}")


def _download_native_int8_vae(hf_token: str) -> dict[str, str | int]:
    target = MODELS_ROOT / NATIVE_INT8_VAE
    if target.is_file() and target.stat().st_size == NATIVE_INT8_VAE_BYTES:
        return {
            "path": str(target),
            "status": "present",
            "bytes": target.stat().st_size,
            "revision": NATIVE_INT8_VAE_REVISION,
        }

    if target.exists():
        raise RuntimeError(
            f"Native INT8 VAE exists with an unexpected size ({target.stat().st_size}); "
            "refusing to overwrite it. Remove the incomplete/wrong file and rerun."
        )
    if not hf_token:
        raise RuntimeError(
            "Colab Secret HF_TOKEN is required to download the native INT8 VAE."
        )

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=HF_REPOSITORY,
        revision=NATIVE_INT8_VAE_REVISION,
        local_dir=str(MODELS_ROOT),
        allow_patterns=[NATIVE_INT8_VAE],
        token=hf_token,
        max_workers=8,
    )
    _require_file(target, "native INT8 ConvRot video VAE")
    if target.stat().st_size != NATIVE_INT8_VAE_BYTES:
        raise RuntimeError(
            f"Downloaded native INT8 VAE has {target.stat().st_size} bytes; "
            f"expected {NATIVE_INT8_VAE_BYTES}."
        )
    return {
        "path": str(target),
        "status": "downloaded",
        "bytes": target.stat().st_size,
        "revision": NATIVE_INT8_VAE_REVISION,
    }


def _ensure_benchmark_checkout(github_token: str) -> None:
    if not BENCHMARK_ROOT.exists():
        if not github_token:
            raise RuntimeError(
                "Colab Secret GITHUB_TOKEN is required to clone the private benchmark repository."
            )
        clone_environment = os.environ.copy()
        clone_environment["GIT_CONFIG_COUNT"] = "1"
        clone_environment["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
        clone_environment["GIT_CONFIG_VALUE_0"] = (
            f"AUTHORIZATION: bearer {github_token}"
        )
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                BENCHMARK_TAG,
                BENCHMARK_REPOSITORY,
                str(BENCHMARK_ROOT),
            ],
            env=clone_environment,
        )
    else:
        _require_directory(BENCHMARK_ROOT / ".git", "benchmark repository Git metadata")
        if _capture(["git", "status", "--porcelain"], cwd=BENCHMARK_ROOT):
            raise RuntimeError(
                f"Benchmark checkout is dirty: {BENCHMARK_ROOT}. "
                "Refusing to overwrite notebook-side changes."
            )

    _require_git_commit(BENCHMARK_ROOT, BENCHMARK_COMMIT, "benchmark repository")


def _ensure_cutlass_checkout() -> None:
    if not CUTLASS_ROOT.exists():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                CUTLASS_TAG,
                "https://github.com/NVIDIA/cutlass.git",
                str(CUTLASS_ROOT),
            ]
        )
    _require_directory(CUTLASS_ROOT / ".git", "CUTLASS Git metadata")
    actual_tag_commit = _capture(["git", "rev-parse", "HEAD"], cwd=CUTLASS_ROOT)
    expected_tag_commit = _capture(
        ["git", "rev-list", "-n", "1", f"refs/tags/{CUTLASS_TAG}"],
        cwd=CUTLASS_ROOT,
    )
    if actual_tag_commit != expected_tag_commit:
        raise RuntimeError(
            f"CUTLASS checkout is {actual_tag_commit}, not pinned {CUTLASS_TAG} "
            f"({expected_tag_commit})."
        )
    _require_file(CUTLASS_ROOT / "include/cutlass/cutlass.h", "CUTLASS headers")


def _build_and_link_speedkit() -> dict[str, str]:
    sys.path.insert(0, str(BENCHMARK_ROOT))
    from integration.pika_flex_colab import install_speedkit

    report = install_speedkit(
        repository_root=BENCHMARK_ROOT,
        comfy_root=COMFY_ROOT,
        cutlass_root=CUTLASS_ROOT,
    )
    native_root = BENCHMARK_ROOT / "speedkit" / "h3_speedkit" / "_native"
    _require_file(native_root / "build.json", "SpeedKit kernel manifest")
    build_manifest = json.loads(
        (native_root / "build.json").read_text(encoding="utf-8")
    )
    if build_manifest.get("status") != "compiled; numerical validation required":
        raise RuntimeError(
            f"SpeedKit build is not complete: {build_manifest.get('status')!r}"
        )
    for kernel_name in (
        "dense",
        "norm",
        "residual",
        "convrot",
        "qkv",
        "sample",
        "anchor",
        "fc1",
        "gate",
    ):
        _require_file(
            native_root / f"{kernel_name}.so", f"SpeedKit {kernel_name} kernel"
        )

    return {
        **report,
        "kernel_manifest": str(native_root / "build.json"),
        "kernel_status": build_manifest["status"],
        "speedkit_node": str(COMFY_ROOT / "custom_nodes/ComfyUI-H3-SpeedKit"),
        "vae_guard_node": str(COMFY_ROOT / "custom_nodes/h3_vae_guard"),
    }


def _verify_installation() -> None:
    speedkit_node = CUSTOM_NODES_ROOT / "ComfyUI-H3-SpeedKit"
    guard_node = CUSTOM_NODES_ROOT / "h3_vae_guard"
    _require_directory(speedkit_node, "linked SpeedKit custom node")
    _require_directory(guard_node, "linked native INT8 VAE guard custom node")
    _require_file(speedkit_node / "__init__.py", "SpeedKit custom node entry point")
    _require_file(guard_node / "__init__.py", "INT8 VAE guard entry point")


def _validate_secrets_before_mutation(hf_token: str, github_token: str) -> None:
    native_vae = MODELS_ROOT / NATIVE_INT8_VAE
    if (
        not (
            native_vae.is_file() and native_vae.stat().st_size == NATIVE_INT8_VAE_BYTES
        )
        and not hf_token
    ):
        raise RuntimeError(
            "Colab Secret HF_TOKEN is required because the native INT8 VAE is not present."
        )
    if not BENCHMARK_ROOT.exists() and not github_token:
        raise RuntimeError(
            "Colab Secret GITHUB_TOKEN is required to clone the private benchmark repository."
        )


# Execution is intentionally top-level: paste this file into one Colab cell.
print(f"Preparing optimized Pika Flex notebook environment at {COMFY_ROOT}", flush=True)
runtime_report = _check_runtime_before_mutation()
_validate_existing_model_assets()
hf_token = _secret("HF_TOKEN")
github_token = _secret("GITHUB_TOKEN")
_validate_secrets_before_mutation(hf_token, github_token)
dependency_report = _install_extra_dependencies()
vae_report = _download_native_int8_vae(hf_token)
_ensure_benchmark_checkout(github_token)
_ensure_cutlass_checkout()
speedkit_report = _build_and_link_speedkit()
_verify_installation()

print(
    json.dumps(
        {
            "runtime": runtime_report,
            "extra_dependencies": dependency_report,
            "native_int8_vae": vae_report,
            "benchmark_checkout": {
                "path": str(BENCHMARK_ROOT),
                "tag": BENCHMARK_TAG,
                "commit": BENCHMARK_COMMIT,
            },
            "cutlass": {"path": str(CUTLASS_ROOT), "tag": CUTLASS_TAG},
            "speedkit": speedkit_report,
            "next_step": "Restart the ComfyUI server before queueing either optimized runner.",
        },
        indent=2,
        sort_keys=True,
    ),
    flush=True,
)
