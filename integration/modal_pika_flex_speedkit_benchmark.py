"""Run the fixed Pika Flex I2V graph with SpeedKit's native SM120 path.

This is an isolated Modal app. It reuses the existing ``h3-weights`` volume,
builds SpeedKit from the checked-out source in this workspace, and fails the
request if SpeedKit cannot prove that its strict path handled all 50 DiT
blocks. The three warmup requests are kept separate from the steady-state
measurements because the first exact Pika Flex request can be slower.

Run from the workspace root:

    modal run optimization_repos/modal_pika_flex_speedkit_benchmark.py

The ``dense_int8`` arm installs SpeedKit's native dense attention. The
``sage`` arm retains the production Sage node and uses SpeedKit's fused
norm/QKV/RoPE and projection/MLP kernels around that attention backend.

Qualification runs are hard-gated to ComfyUI 0.39.0, CUDA 13.0, and the
RTX PRO 6000/SM120 stack. The old v0.34 profile remains in this file only as
historical compatibility context and is rejected before a Modal app can run.
"""

from __future__ import annotations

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
APP_NAME = f"h3-pika-flex-speedkit-{COMFYUI_PROFILE}-20261201"
COMFY = "/opt/ComfyUI"
WEIGHTS_ROOT = "/weights"
WEIGHTS_VOLUME_NAME = "h3-weights"
GPU = "RTX-PRO-6000"
COMFYUI_REF = COMFYUI_CONFIG["ref"]
COMFYUI_COMMIT = COMFYUI_CONFIG["commit"]
KITCHEN_VERSION = COMFYUI_CONFIG["kitchen"]
RELEASE_EMBEDDINGS = COMFYUI_CONFIG["release_embeddings"]
SPEEDKIT_SOURCE_COMMIT = "c96d05099ef67fd4594655c51180cc929f82bccc"
SAGEATTENTION_REF = "v2.2.0"
SPEEDKIT_ROOT = Path(__file__).resolve().parent.parent / "speedkit"
WORKFLOW_DEFAULT = Path(__file__).with_name("workflows") / "i2v_v1_pika_flex.json"
FIRST_FRAME_DEFAULT = Path("/Users/yuvraj/Downloads/rdj_far.webp")
RESULTS_DEFAULT = (
    Path(__file__).with_name("results")
    / f"pika_flex_modal_speedkit_{COMFYUI_PROFILE}_dense_int8.json"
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
HF_REPO = "Comfy-Org/MiniMax-H3"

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
    .pip_install("setuptools", "wheel", "packaging", "ninja", "requests")
    .run_commands(
        f"git clone --branch {COMFYUI_REF} --depth 1 https://github.com/comfyanonymous/ComfyUI.git {COMFY}",
        f"cd {COMFY} && git fetch --depth 1 origin {COMFYUI_COMMIT} && git checkout --detach {COMFYUI_COMMIT}",
        f"pip install --no-cache-dir -r {COMFY}/requirements.txt",
        f"pip install --no-cache-dir 'comfy-kitchen=={KITCHEN_VERSION}' 'huggingface-hub<2.0'",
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
    return result


@app.function(image=image, volumes={WEIGHTS_ROOT: weights}, timeout=60 * 60)
def ensure_assets() -> dict[str, str]:
    result = _download_missing_assets()
    if any(status != "present" for status in result.values()):
        weights.commit()
    print("H3 asset status:\n" + json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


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


@app.cls(
    image=image,
    volumes={WEIGHTS_ROOT: weights},
    gpu=GPU,
    timeout=60 * 60,
    startup_timeout=60 * 20,
    scaledown_window=60 * 10,
    max_containers=1,
)
class PikaFlexSpeedKitBenchmark:
    @modal.enter()
    def start(self) -> None:
        for directory in ("input", "output", "user", "temp"):
            Path("/tmp/comfy", directory).mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update({
            "PYTHONNOUSERSITE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        })
        self.log_path = Path("/tmp/comfy/comfyui.log")
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        self.started_at = time.perf_counter()
        self.process = subprocess.Popen(
            [
                "python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
                "--disable-auto-launch", "--dont-print-server", "--disable-cuda-malloc",
                "--extra-model-paths-config", f"{COMFY}/extra_model_paths.yaml",
                "--input-directory", "/tmp/comfy/input", "--output-directory", "/tmp/comfy/output",
                "--user-directory", "/tmp/comfy/user", "--temp-directory", "/tmp/comfy/temp",
            ],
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
    ) -> dict[str, Any]:
        import requests

        graph = copy.deepcopy(workflow)
        graph["105:15"]["inputs"]["noise_seed"] = seed
        graph["92"]["inputs"]["filename_prefix"] = f"benchmark/pika_flex_speedkit/{label}_{seed}"
        client_id = uuid.uuid4().hex
        log_before = len(self.log_path.read_text(errors="replace"))
        started = time.perf_counter()
        before = _gpu_snapshot()
        response = requests.post(
            "http://127.0.0.1:8188/prompt",
            json={"prompt": graph, "client_id": client_id},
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
        evidence = _speedkit_evidence(log_delta)
        sage_lines = _sage_lines(log_delta)
        sage_fallback_lines = _sage_fallback_lines(log_delta)
        sage_dispatch_seen = any("attention_backend=sage" in line for line in evidence["hit_reports"])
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
            "outputs": _output_metadata(history),
        }
        print(
            f"{label}: wall={item['wall_seconds']:.3f}s "
            f"comfy={item['comfy_execution_seconds']}s "
            f"speedkit=50-block-hit attention={attention_backend}",
            flush=True,
        )
        return item

    @modal.method()
    def benchmark(
        self,
        workflow: dict[str, Any],
        first_frame_name: str,
        first_frame_bytes: bytes,
        warmup_runs: int = 5,
        measured_runs: int = 5,
        base_seed: int = 257954614085182,
        width: int = 576,
        height: int = 1024,
        attention_backend: str = "dense_int8",
        comfyui_profile: str = QUALIFICATION_COMFYUI_PROFILE,
        comfyui_ref: str = QUALIFICATION_COMFYUI_REF,
        comfyui_commit: str = QUALIFICATION_COMFYUI_COMMIT,
        kitchen_version: str = QUALIFICATION_KITCHEN_VERSION,
        release_embeddings: bool = False,
    ) -> str:
        if attention_backend not in ("dense_int8", "sage"):
            raise ValueError(f"Unsupported SpeedKit attention backend: {attention_backend!r}")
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
            )
            for index in range(warmup_runs)
        ]
        measured = [
            self._run_once(
                workflow,
                f"steady_{index + 1}",
                base_seed + warmup_runs + index,
                attention_backend=attention_backend,
            )
            for index in range(measured_runs)
        ]
        if attention_backend == "sage" and not all(
            item["sage_dispatch_seen"] for item in [*warmups, *measured]
        ):
            raise RuntimeError("Sage backend dispatch evidence was missing from at least one completed run")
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
            "comfy_server_ready_seconds": self.server_ready_seconds,
            "preflight": self.preflight_report,
            "contract": {
                "attention": attention_backend,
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
            },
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
        preview_target = Path("/weights/benchmark_results/pika_flex_speedkit_preview_latest.mp4")
        preview_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(preview_source, preview_target)
        result["preview_artifact"] = {
            "volume_path": "benchmark_results/pika_flex_speedkit_preview_latest.mp4",
            "source_filename": preview["filename"],
            "bytes": preview_target.stat().st_size,
            "seed": measured[-1]["seed"],
        }
        serialized = json.dumps(result, indent=2, sort_keys=True)
        remote_result = (
            Path("/weights/benchmark_results")
            / f"pika_flex_modal_speedkit_{comfyui_profile}_{attention_backend}.json"
        )
        remote_result.parent.mkdir(parents=True, exist_ok=True)
        remote_result.write_text(serialized + "\n", encoding="utf-8")
        weights.commit()
        print(serialized, flush=True)
        return serialized

    @modal.exit()
    def stop(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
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
    width: int = 576,
    height: int = 1024,
    attention_backend: str = "dense_int8",
) -> None:
    workflow_file = Path(workflow_path).expanduser().resolve()
    first_frame_file = Path(first_frame_path).expanduser().resolve()
    if not workflow_file.is_file():
        raise FileNotFoundError(workflow_file)
    if not first_frame_file.is_file():
        raise FileNotFoundError(first_frame_file)
    if warmup_runs < 1:
        raise ValueError("warmup_runs must be positive")
    actual_speedkit_commit = subprocess.check_output(
        ["git", "-C", str(SPEEDKIT_ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual_speedkit_commit != SPEEDKIT_SOURCE_COMMIT:
        raise RuntimeError(
            f"SpeedKit checkout changed; expected {SPEEDKIT_SOURCE_COMMIT}, got {actual_speedkit_commit}"
        )

    from pika_flex_workflow import (
        apply_speedkit_sm120,
        apply_speedkit_sm120_with_sage,
        load_workflow,
        graph_sha256,
        validate_variant,
    )

    if attention_backend == "sage":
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
    print(f"Starting isolated {APP_NAME}; graph={graph_sha256(graph)}; GPU={GPU}", flush=True)
    print("SpeedKit strict mode is enabled; any unsupported shape, verification mismatch, or fallback aborts the run.", flush=True)
    print(f"SpeedKit attention backend: {attention_backend}", flush=True)
    print(json.dumps(ensure_assets.remote(), indent=2, sort_keys=True), flush=True)
    result_json = PikaFlexSpeedKitBenchmark().benchmark.remote(
        workflow=graph,
        first_frame_name=first_frame_file.name,
        first_frame_bytes=first_frame_file.read_bytes(),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        base_seed=base_seed,
        width=width,
        height=height,
        attention_backend=attention_backend,
        comfyui_profile=COMFYUI_PROFILE,
        comfyui_ref=COMFYUI_REF,
        comfyui_commit=COMFYUI_COMMIT,
        kitchen_version=KITCHEN_VERSION,
        release_embeddings=RELEASE_EMBEDDINGS,
    )
    result = json.loads(result_json)
    output_path = Path(result_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved benchmark result to {output_path}", flush=True)
