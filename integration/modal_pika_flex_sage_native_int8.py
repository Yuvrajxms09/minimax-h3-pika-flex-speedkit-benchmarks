"""Run the fixed SpeedKit fused kernels plus SageAttention plus native INT8 ConvRot VAE Pika Flex arm on Modal.

Compared with the baseline, it adds SpeedKit's SM120 fused kernels and the
native INT8 ConvRot video VAE while keeping SageAttention.
The runner keeps the production Pika Flex LoRA at strength 1.0, the six-step
LCM schedule, 704x704 output, 124 frames at 24 FPS, CUDA 13, ComfyUI 0.39,
Comfy-Kitchen 0.2.36, and RTX PRO 6000 / SM120. It measures the complete
prompt-to-MP4 request through native SaveVideo.

This file is intentionally self-contained. It contains only the dependencies,
weights, image definition, fixed graph construction, inference loop, timing,
and result serialization needed for this arm.
"""

import copy
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal


COMFY = "/opt/ComfyUI"
COMFYUI_REF = "v0.39.0"
COMFYUI_COMMIT = "b0b743566f65daafc423b4fea8a2fbda94b3384a"
KITCHEN_VERSION = "0.2.36"
TORCH_VERSION_PREFIX = "2.12.0"
CUDA_VERSION = "13.0"
TRITON_VERSION = "3.7.0"
GPU_COMPUTE_CAPABILITY = (12, 0)
GPU = "RTX-PRO-6000"

ATTENTION_BACKEND = "sage"
VIDEO_VAE_BACKEND = "native_int8_convrot"
USE_SPEEDKIT = True
USE_NATIVE_INT8_VAE = True
RELEASE_EMBEDDINGS = False
WIDTH = 704
HEIGHT = 704
FPS = 24
APP_NAME = "h3-pika-flex-sage-int8-vae-v039"

WEIGHTS_ROOT = "/weights"
WEIGHTS_VOLUME_NAME = "h3-weights"
SAGEATTENTION_VERSION = "v2.2.0"
SPEEDKIT_SOURCE_COMMIT = "c96d05099ef67fd4594655c51180cc929f82bccc"
SPEEDKIT_EMBEDDED_SOURCE_SHA256 = "353ea548d201ac4ad797e230e328bb1cb0143894179438f2aba5c4418f4fcb54"

_MODULE_PATH = Path(__file__).resolve()
WORKFLOW_DEFAULT = (
    _MODULE_PATH.with_name("workflows") / "i2v_v1_pika_flex.json"
    if (_MODULE_PATH.with_name("workflows") / "i2v_v1_pika_flex.json").is_file()
    else Path("/tmp/i2v_v1_pika_flex.json")
)
FIRST_FRAME_DEFAULT = Path("/Users/yuvraj/Downloads/rdj_far.webp")
RESULTS_DEFAULT = _MODULE_PATH.with_name("results") / "pika_flex_modal_sage_native_int8_convrot_v039_704x704.json"

MODEL_FILES = (
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "loras/minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
)
NATIVE_INT8_VAE_FILE = (
    "vae/minimax_h3_video_vae_int8_convrot.safetensors"
    if USE_NATIVE_INT8_VAE
    else None
)
NATIVE_INT8_VAE_REVISION = (
    "4b53a35191437de05370da548e59aeabe2a5a09a"
    if USE_NATIVE_INT8_VAE
    else None
)
REQUIRED_WEIGHT_FILES = MODEL_FILES + (
    (NATIVE_INT8_VAE_FILE,) if NATIVE_INT8_VAE_FILE else ()
)
HF_REPO = "Comfy-Org/MiniMax-H3"

SPEEDKIT_ROOT = (
    _MODULE_PATH.parent.parent / "speedkit"
    if (_MODULE_PATH.parent.parent / "speedkit").is_dir()
    else Path(f"{COMFY}/custom_nodes/ComfyUI-H3-SpeedKit")
)

def speedkit_source_hash() -> str:
    """Hash the vendored SpeedKit source used to build the image."""
    files = []
    for directory in ("h3_speedkit", "kernels", "tools", "configs"):
        files.extend(
            path
            for path in (SPEEDKIT_ROOT / directory).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and "_native" not in path.parts
        )
    files.extend(SPEEDKIT_ROOT / name for name in ("pyproject.toml", "__init__.py"))

    digest = hashlib.sha256()
    for path in sorted(files):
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
        "python -c \"import torch, torchaudio; assert torch.__version__.startswith('2.12.0'); assert torchaudio.__version__.startswith('2.11.0')\"",
        f"git clone --branch {SAGEATTENTION_VERSION} --depth 1 https://github.com/thu-ml/SageAttention.git /tmp/sage",
        "cd /tmp/sage && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=8 pip install . --no-build-isolation",
        "rm -rf /tmp/sage",
        "python -c \"import sageattention; import importlib.metadata as md; assert md.version('sageattention') == '2.2.0'\"",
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
    .run_commands(
        "git clone --branch v4.5.0 --depth 1 https://github.com/NVIDIA/cutlass.git /opt/cutlass",
        f"cd {COMFY}/custom_nodes/ComfyUI-H3-SpeedKit && python tools/build_kernels.py --cutlass /opt/cutlass",
        f"PYTHONPATH={COMFY}/custom_nodes/ComfyUI-H3-SpeedKit python -m h3_speedkit --probe-cuda",
    )

)

def _download_missing_assets() -> dict[str, str]:
    from huggingface_hub import snapshot_download

    root = Path(WEIGHTS_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    statuses: dict[str, str] = {}
    missing_model_files = []
    for name in MODEL_FILES:
        path = root / name
        if path.is_file() and path.stat().st_size > 0:
            statuses[name] = "present"
        else:
            missing_model_files.append(name)

    if missing_model_files:
        snapshot_download(
            repo_id=HF_REPO,
            local_dir=WEIGHTS_ROOT,
            allow_patterns=missing_model_files,
            token=os.environ.get("HF_TOKEN") or None,
            max_workers=8,
        )

    if NATIVE_INT8_VAE_FILE and not (root / NATIVE_INT8_VAE_FILE).is_file():
        snapshot_download(
            repo_id=HF_REPO,
            revision=NATIVE_INT8_VAE_REVISION,
            local_dir=WEIGHTS_ROOT,
            allow_patterns=[NATIVE_INT8_VAE_FILE],
            token=os.environ.get("HF_TOKEN") or None,
            max_workers=8,
        )

    lora_source = root / "loras/pika_h3_flex_fl2va_v1_bf16.safetensors"
    lora_target = root / "loras/minimax/pika_h3_flex_fl2va_v1_bf16.safetensors"
    if lora_source.is_file() and not lora_target.is_file():
        lora_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(lora_source), str(lora_target))

    for name in REQUIRED_WEIGHT_FILES:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing H3 asset: {path}")
        statuses.setdefault(name, "snapshot_downloaded")

    return statuses


@app.function(image=image, volumes={WEIGHTS_ROOT: weights}, timeout=60 * 60)
def ensure_assets() -> dict[str, str]:
    statuses = _download_missing_assets()
    if any(value != "present" for value in statuses.values()):
        weights.commit()
    print(
        f"Assets ready: {len(statuses)} files "
        f"({', '.join(sorted(set(statuses.values())))})",
        flush=True,
    )
    return statuses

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
    snapshot = dict(zip(("name", "memory_used_mib", "memory_total_mib", "driver_version"), fields))
    for name in ("memory_used_mib", "memory_total_mib"):
        if name in snapshot:
            try:
                snapshot[name] = int(snapshot[name])
            except ValueError:
                pass
    return snapshot


def _latest_comfy_execution_seconds(log_path: Path) -> float | None:
    matches = re.findall(
        r"Prompt executed in ([0-9]+(?:\.[0-9]+)?) seconds",
        log_path.read_text(errors="replace"),
    )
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
                outputs.append(
                    {
                        "filename": filename,
                        "subfolder": str(value.get("subfolder", "")),
                        "type": str(value.get("type", "output")),
                        "bytes": path.stat().st_size if path.is_file() else None,
                    }
                )
    return outputs


def _execution_error_summary(status: dict[str, Any]) -> dict[str, Any]:
    for message in status.get("messages", []):
        if not isinstance(message, list) or len(message) != 2 or message[0] != "execution_error":
            continue
        payload = message[1]
        if isinstance(payload, dict):
            return {
                key: payload[key]
                for key in (
                    "node_id",
                    "node_type",
                    "exception_type",
                    "exception_message",
                    "traceback",
                )
                if key in payload
            }
    return {"status_str": status.get("status_str")}


def _speedkit_evidence(lines: list[str]) -> dict[str, Any]:
    speedkit_lines = [line for line in lines if "SpeedKit" in line or "speedkit" in line]
    hit_reports = [line for line in speedkit_lines if "hit report" in line.lower()]
    failures = [
        line
        for line in speedkit_lines
        if re.search(r"fallback|strict .*fail|verification failed|error", line, re.IGNORECASE)
    ]
    required = ("'qkv': 50", "'attention': 50", "'norm_quant': 100", "'fc1': 50", "'gate': 100")
    complete = bool(hit_reports) and all(
        any(token in line for line in hit_reports) for token in required
    )
    return {
        "hit_report": hit_reports[-1] if hit_reports else None,
        "complete": complete,
        "failures": failures,
    }


def _sage_fallback_lines(lines: list[str]) -> list[str]:
    return [
        line
        for line in lines
        if re.search(r"sage.*(fallback|pytorch)|using pytorch.*attention", line, re.IGNORECASE)
    ]

@app.cls(
    image=image,
    volumes={WEIGHTS_ROOT: weights},
    gpu=GPU,
    timeout=60 * 60,
    startup_timeout=60 * 20,
    scaledown_window=60 * 10,
    max_containers=1,
)
class PikaFlexSpeedKitRunner:
    @modal.enter()
    def start(self):
        import importlib.metadata
        import requests
        import torch

        self.requests = requests
        self.log_path = Path("/tmp/comfyui.log")
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        self.server_process = subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "0.0.0.0",
                "--port",
                "8188",
                "--disable-auto-launch",
            ],
            cwd=COMFY,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

        deadline = time.time() + 60 * 20
        while time.time() < deadline:
            try:
                response = requests.get("http://127.0.0.1:8188/system_stats", timeout=5)
                if response.ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            tail = self.log_path.read_text(errors="replace")[-8000:]
            raise RuntimeError(f"ComfyUI did not start:\n{tail}")

        if not str(torch.__version__).startswith(TORCH_VERSION_PREFIX):
            raise RuntimeError(f"Expected PyTorch {TORCH_VERSION_PREFIX}.*, got {torch.__version__}")
        if str(torch.version.cuda) != CUDA_VERSION:
            raise RuntimeError(f"Expected CUDA {CUDA_VERSION}, got {torch.version.cuda}")
        capability = tuple(torch.cuda.get_device_capability())
        if capability != GPU_COMPUTE_CAPABILITY:
            raise RuntimeError(f"Expected SM120, got SM{capability[0]}{capability[1]}")
        if importlib.metadata.version("comfy-kitchen") != KITCHEN_VERSION:
            raise RuntimeError("Comfy-Kitchen version does not match the runner")
        if importlib.metadata.version("triton") != TRITON_VERSION:
            raise RuntimeError("Triton version does not match the runner")
        if importlib.metadata.version("sageattention") != SAGEATTENTION_VERSION.lstrip("v"):
            raise RuntimeError("SageAttention version does not match the runner")

        actual_commit = subprocess.check_output(
            ["git", "-C", COMFY, "rev-parse", "HEAD"], text=True
        ).strip()
        if actual_commit != COMFYUI_COMMIT:
            raise RuntimeError(f"ComfyUI checkout mismatch: {actual_commit}")

        print(
            f"Runtime ready: ComfyUI {COMFYUI_REF} | CUDA {torch.version.cuda} | "
            f"PyTorch {torch.__version__} | GPU {torch.cuda.get_device_name(0)}",
            flush=True,
        )

    def _validate_graph_nodes(self, graph: dict[str, Any]) -> dict[str, Any]:
        required_nodes = {
            str(node.get("class_type"))
            for node in graph.values()
            if isinstance(node, dict) and node.get("class_type")
        }
        response = self.requests.get("http://127.0.0.1:8188/object_info", timeout=30)
        response.raise_for_status()
        registered = response.json()
        missing = sorted(node for node in required_nodes if node not in registered)
        if missing:
            raise RuntimeError(f"ComfyUI did not register required nodes: {missing}")
        return {"required_nodes": len(required_nodes)}

    def _new_log_lines(self, offset: int) -> list[str]:
        self.log_handle.flush()
        with self.log_path.open("r", encoding="utf-8", errors="replace") as handle:
            handle.seek(offset)
            return handle.read().splitlines()

    def _run_once(
        self,
        graph: dict[str, Any],
        first_frame_name: str,
        first_frame_bytes: bytes,
        seed: int,
        label: str,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        prompt = copy.deepcopy(graph)
        prompt["114"]["inputs"]["image"] = first_frame_name
        prompt["115"]["inputs"]["image"] = ""
        prompt["151"]["inputs"]["value"] = width
        prompt["152"]["inputs"]["value"] = height
        prompt["105:15"]["inputs"]["noise_seed"] = seed
        prompt["92"]["inputs"]["filename_prefix"] = (
            "benchmark/pika_flex_speedkit" if USE_SPEEDKIT else "benchmark/pika_flex_baseline"
        )

        client_id = str(uuid.uuid4())
        log_offset = self.log_path.stat().st_size
        started = time.perf_counter()
        upload = self.requests.post(
            "http://127.0.0.1:8188/upload/image",
            files={"image": (first_frame_name, first_frame_bytes, "image/webp")},
            data={"type": "input", "overwrite": "true"},
            timeout=120,
        )
        upload.raise_for_status()
        prompt_response = self.requests.post(
            "http://127.0.0.1:8188/prompt",
            json={"prompt": prompt, "client_id": client_id},
            timeout=120,
        )
        prompt_response.raise_for_status()
        prompt_id = prompt_response.json()["prompt_id"]

        history = None
        deadline = time.time() + 60 * 20
        while time.time() < deadline:
            response = self.requests.get(
                f"http://127.0.0.1:8188/history/{prompt_id}",
                timeout=30,
            )
            response.raise_for_status()
            history_payload = response.json()
            if prompt_id in history_payload:
                history = history_payload[prompt_id]
                status = history.get("status") or {}
                if status.get("status_str") == "error":
                    raise RuntimeError(json.dumps(_execution_error_summary(status), sort_keys=True))
                break
            time.sleep(0.25)

        if history is None:
            raise TimeoutError(f"ComfyUI did not finish prompt {prompt_id}")

        wall_seconds = time.perf_counter() - started
        comfy_seconds = _latest_comfy_execution_seconds(self.log_path)
        if comfy_seconds is None:
            raise RuntimeError(f"ComfyUI did not emit execution timing for {prompt_id}")

        log_delta = self._new_log_lines(log_offset)
        speedkit = _speedkit_evidence(log_delta)
        sage_fallbacks = _sage_fallback_lines(log_delta)

        if USE_SPEEDKIT:
            if not speedkit["complete"]:
                raise RuntimeError(f"SpeedKit did not report all fused kernels for {label}: {speedkit}")
            if speedkit["failures"]:
                raise RuntimeError(f"SpeedKit reported a fallback or failure for {label}: {speedkit['failures']}")
        elif speedkit["hit_report"] or speedkit["failures"]:
            raise RuntimeError(f"Baseline unexpectedly emitted SpeedKit evidence: {speedkit}")

        if ATTENTION_BACKEND == "sage" and sage_fallbacks:
            raise RuntimeError(f"SageAttention reported a fallback for {label}: {sage_fallbacks}")

        outputs = _output_metadata(history)
        if not outputs:
            raise RuntimeError(f"ComfyUI returned no output metadata for {prompt_id}")

        print(
            f"{label}: wall={wall_seconds:.3f}s comfy={comfy_seconds:.3f}s "
            f"output={len(outputs)}",
            flush=True,
        )
        return {
            "label": label,
            "seed": seed,
            "prompt_id": prompt_id,
            "wall_seconds": wall_seconds,
            "comfy_execution_seconds": comfy_seconds,
            "speedkit": speedkit if USE_SPEEDKIT else None,
            "sage_fallback_lines": sage_fallbacks,
            "outputs": outputs,
        }

    @staticmethod
    def _summary(runs: list[dict[str, Any]]) -> dict[str, float]:
        values = [float(run["wall_seconds"]) for run in runs]
        return {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        }

    @modal.method()
    def benchmark(
        self,
        workflow: dict[str, Any],
        first_frame_name: str,
        first_frame_bytes: bytes,
        warmup_runs: int = 5,
        measured_runs: int = 5,
        base_seed: int = 257954614085182,
        width: int = WIDTH,
        height: int = HEIGHT,
    ) -> str:
        if warmup_runs < 0 or measured_runs < 1:
            raise ValueError("warmup_runs must be non-negative and measured_runs must be positive")
        if (width, height) != (WIDTH, HEIGHT):
            raise ValueError(f"This runner is fixed to {WIDTH}x{HEIGHT}")
        if not isinstance(workflow.get("92"), dict) or workflow["92"].get("class_type") != "SaveVideo":
            raise ValueError("The standalone runner requires the native SaveVideo output")
        if ATTENTION_BACKEND == "sage":
            if workflow.get("121", {}).get("class_type") != "PathchSageAttentionKJ":
                raise ValueError("SageAttention graph node is missing")
        elif "121" in workflow:
            raise ValueError("Dense SpeedKit graph must not retain the Sage override node")

        if USE_SPEEDKIT:
            speedkit_nodes = [
                node for node in workflow.values()
                if isinstance(node, dict) and node.get("class_type") == "H3SpeedKitOptimize"
            ]
            if len(speedkit_nodes) != 1:
                raise ValueError("SpeedKit graph node is missing")
            if workflow["105:11"]["inputs"].get("vae_name") != NATIVE_INT8_VAE_FILE:
                raise ValueError("Native INT8 ConvRot VAE is not loaded")
        else:
            if any(
                isinstance(node, dict) and node.get("class_type") == "H3SpeedKitOptimize"
                for node in workflow.values()
            ):
                raise ValueError("Baseline graph unexpectedly contains SpeedKit")
            if workflow["105:11"]["inputs"].get("vae_name") != "minimax_h3_video_vae_fp16.safetensors":
                raise ValueError("Baseline must load the production FP16 video VAE")

        runtime = self._validate_graph_nodes(workflow)
        warmups = []
        for index in range(warmup_runs):
            warmups.append(
                self._run_once(
                    workflow, first_frame_name, first_frame_bytes,
                    base_seed + index, f"warmup-{index + 1}", width, height,
                )
            )

        measured = [
            self._run_once(
                workflow, first_frame_name, first_frame_bytes,
                base_seed + warmup_runs + index, f"measured-{index + 1}", width, height,
            )
            for index in range(measured_runs)
        ]

        result_dir = Path(WEIGHTS_ROOT) / "benchmark_results"
        result_dir.mkdir(parents=True, exist_ok=True)
        remote_result = result_dir / (
            f"pika_flex_{'speedkit' if USE_SPEEDKIT else 'baseline'}_{ATTENTION_BACKEND}_"
            f"{VIDEO_VAE_BACKEND}_native_save_video.json"
        )
        preview_path = result_dir / (
            f"pika_flex_{'speedkit' if USE_SPEEDKIT else 'baseline'}_{ATTENTION_BACKEND}_"
            f"{VIDEO_VAE_BACKEND}_native_save_video_preview.mp4"
        )
        for item in measured[-1]["outputs"]:
            source = Path("/tmp/comfy/output") / item["subfolder"] / item["filename"]
            if source.is_file():
                shutil.copy2(source, preview_path)
                break

        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "app": APP_NAME,
            "runtime": {
                "gpu_request": GPU,
                "gpu": _gpu_snapshot(),
                "cuda": CUDA_VERSION,
                "torch_prefix": TORCH_VERSION_PREFIX,
                "comfyui_ref": COMFYUI_REF,
                "comfyui_commit": COMFYUI_COMMIT,
                "comfy_kitchen": KITCHEN_VERSION,
                "triton": TRITON_VERSION,
                "required_nodes": runtime["required_nodes"],
            },
            "configuration": {
                "attention": ATTENTION_BACKEND,
                "video_vae": VIDEO_VAE_BACKEND,
                "speedkit": USE_SPEEDKIT,
                "speedkit_source_commit": SPEEDKIT_SOURCE_COMMIT,
                "native_int8_vae_revision": NATIVE_INT8_VAE_REVISION,
                "width": width,
                "height": height,
                "frames": 124,
                "fps": FPS,
                "steps": 6,
                "sampler": "lcm",
                "lora": "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
                "lora_strength": 1.0,
                "output": "native_save_video",
            },
            "graph_sha256": graph_sha256(workflow),
            "warmup_runs": warmup_runs,
            "measured_runs": measured_runs,
            "warmup": [
                {"label": run["label"], "wall_seconds": run["wall_seconds"]}
                for run in warmups
            ],
            "measured": measured,
            "summary": {
                "wall_seconds": self._summary(measured),
                "comfy_execution_seconds": {
                    "count": len(measured),
                    "mean": statistics.mean(run["comfy_execution_seconds"] for run in measured),
                    "median": statistics.median(run["comfy_execution_seconds"] for run in measured),
                },
            },
            "preview_artifact": str(preview_path) if preview_path.exists() else None,
        }
        remote_result.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        weights.commit()
        result["remote_result"] = str(remote_result)
        return json.dumps(result)

    @modal.exit()
    def stop(self):
        if getattr(self, "server_process", None) is not None:
            self.server_process.terminate()
            try:
                self.server_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.server_process.kill()
        if getattr(self, "log_handle", None) is not None:
            self.log_handle.close()

@app.local_entrypoint()
def main(
    workflow_path: str = str(WORKFLOW_DEFAULT),
    first_frame_path: str = str(FIRST_FRAME_DEFAULT),
    warmup_runs: int = 5,
    measured_runs: int = 5,
    base_seed: int = 257954614085182,
    result_path: str = str(RESULTS_DEFAULT),
):
    if warmup_runs < 0 or measured_runs < 1:
        raise ValueError("warmup_runs must be non-negative and measured_runs must be positive")

    workflow_file = Path(workflow_path)
    first_frame_file = Path(first_frame_path)
    if not workflow_file.is_file():
        raise FileNotFoundError(workflow_file)
    if not first_frame_file.is_file():
        raise FileNotFoundError(first_frame_file)

    sys.path.insert(0, str(_MODULE_PATH.parent))
    from pika_flex_workflow import (
        apply_speedkit_native_int8_vae,
        build_variant,
        graph_sha256,
        load_workflow,
    )

    source_graph = load_workflow(workflow_file)
    if USE_SPEEDKIT:
        graph = apply_speedkit_native_int8_vae(
            source_graph,
            release_embeddings=RELEASE_EMBEDDINGS,
            attention_backend=ATTENTION_BACKEND,
            include_vae_guard=False,
        )
    else:
        graph = build_variant(source_graph, "baseline")

    source_hash = speedkit_source_hash() if USE_SPEEDKIT else None
    if USE_SPEEDKIT and source_hash != SPEEDKIT_EMBEDDED_SOURCE_SHA256:
        raise RuntimeError(
            f"SpeedKit source hash mismatch: expected {SPEEDKIT_EMBEDDED_SOURCE_SHA256}, got {source_hash}"
        )

    print(
        f"Starting {APP_NAME}: attention={ATTENTION_BACKEND}, vae={VIDEO_VAE_BACKEND}, "
        f"resolution={WIDTH}x{HEIGHT}, warmups={warmup_runs}, measured={measured_runs}, "
        f"graph={graph_sha256(graph)}",
        flush=True,
    )
    ensure_assets.remote()
    result_json = PikaFlexSpeedKitRunner().benchmark.remote(
        graph,
        first_frame_file.name,
        first_frame_file.read_bytes(),
        warmup_runs,
        measured_runs,
        base_seed,
        WIDTH,
        HEIGHT,
    )

    output = Path(result_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(json.loads(result_json), indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved benchmark result to {output}", flush=True)
