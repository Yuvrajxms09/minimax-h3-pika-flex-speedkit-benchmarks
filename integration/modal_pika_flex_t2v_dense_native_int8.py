"""Modal benchmark runner for Dense SpeedKit plus native INT8 video VAE T2V.

Baseline delta:
- Replaces SageAttention with strict Dense SpeedKit INT8 attention.
- Enables SpeedKit SM120 fused DiT kernels.
- Replaces the FP16 video VAE with native INT8 ConvRot.
- Keeps the supplied Pika Flex T2V LoRA, six-step LCM schedule, dimensions,
  frame count, and native SaveVideo output unchanged.

Additional build/runtime inputs:
- Runtime SpeedKit source: the `speedkit/` directory in
  https://github.com/Yuvrajxms09/minimax-h3-pika-flex-speedkit-benchmarks,
  copied into the image as the ComfyUI-H3-SpeedKit custom node.
  Upstream repository (reference only):
  https://github.com/Tokha233/ComfyUI-H3-SpeedKit. The runner does not clone
  the upstream repository.
- CUTLASS source: https://github.com/NVIDIA/cutlass, tag `v4.5.0`; it is
  cloned during image build to compile SpeedKit's native SM120 kernels.
- Native video VAE: `minimax_h3_video_vae_int8_convrot.safetensors` from
  https://huggingface.co/Comfy-Org/MiniMax-H3/blob/4b53a35191437de05370da548e59aeabe2a5a09a/vae/minimax_h3_video_vae_int8_convrot.safetensors.
  The file must exist at `vae/minimax_h3_video_vae_int8_convrot.safetensors`
  in the `h3-weights` Modal Volume; this runner does not download weights at
  runtime.

Qualification result on CUDA 13 / ComfyUI 0.39 / RTX PRO 6000 at 576x576:
the three-warmup, ten-measured-run benchmark produced a 9.353s median versus
10.773s for the Sage + FP16 baseline: 13.18% lower latency, 15.18% faster.
The benchmark also supports the explicitly qualified square resolutions
704x704 and 1024x1024.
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

ATTENTION_BACKEND = "dense_int8"
VIDEO_VAE_BACKEND = "native_int8_convrot"
RELEASE_EMBEDDINGS = False
WIDTH = 576
HEIGHT = 576
SUPPORTED_RESOLUTIONS = {(576, 576), (704, 704), (1024, 1024)}
FPS = 24
APP_NAME = "h3-pika-flex-t2v-dense-int8-vae-v039"

WEIGHTS_ROOT = "/weights"
WEIGHTS_VOLUME_NAME = "h3-weights"
SAGEATTENTION_VERSION = "v2.2.0"
SPEEDKIT_SOURCE_COMMIT = "c96d05099ef67fd4594655c51180cc929f82bccc"

_MODULE_PATH = Path(__file__).resolve()
WORKFLOW_DEFAULT = _MODULE_PATH.with_name("workflows") / "t2v_v1_pika_flex.json"
RESULTS_DEFAULT = _MODULE_PATH.with_name("results") / (
    "pika_flex_modal_t2v_dense_int8_native_int8_convrot_v039_576x576.json"
)

MODEL_FILES = (
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_video_vae_fp16.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    "loras/minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
)
NATIVE_INT8_VAE_FILE = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
NATIVE_INT8_VAE_REVISION = "4b53a35191437de05370da548e59aeabe2a5a09a"
REQUIRED_WEIGHT_FILES = MODEL_FILES + (NATIVE_INT8_VAE_FILE,)

SPEEDKIT_ROOT = (
    _MODULE_PATH.parent.parent / "speedkit"
    if (_MODULE_PATH.parent.parent / "speedkit").is_dir()
    else Path(f"{COMFY}/custom_nodes/ComfyUI-H3-SpeedKit")
)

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
        f"pip install --no-cache-dir 'comfy-kitchen=={KITCHEN_VERSION}' 'transformers==4.57.6' 'huggingface-hub==0.36.2'",
        "pip install --no-cache-dir 'diffusers==0.32.2'",
        f"cd {COMFY}/custom_nodes && git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git",
        f"cd {COMFY}/custom_nodes && git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
        f"cd {COMFY}/custom_nodes && for d in */; do [ -f \"$d/requirements.txt\" ] && pip install --no-cache-dir -r \"$d/requirements.txt\"; done; true",
        "pip uninstall -y kernels",
        "python -c \"import huggingface_hub, transformers; assert huggingface_hub.__version__ == '0.36.2'; assert transformers.__version__ == '4.57.6'\"",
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


def _graph_sha256(graph: dict[str, Any]) -> str:
    payload = json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_resolution(width: int, height: int) -> None:
    if (width, height) not in SUPPORTED_RESOLUTIONS:
        supported = ", ".join(f"{w}x{h}" for w, h in sorted(SUPPORTED_RESOLUTIONS))
        raise ValueError(f"T2V benchmark resolution must be one of: {supported}")



@app.cls(
    image=image,
    volumes={WEIGHTS_ROOT: weights},
    gpu=GPU,
    timeout=60 * 60,
    startup_timeout=60 * 20,
    scaledown_window=60 * 10,
    max_containers=1,
)
class PikaFlexT2VSpeedKitRunner:
    @modal.enter()
    def start(self):
        import requests

        for directory in ("input", "output", "user", "temp"):
            Path("/tmp/comfy", directory).mkdir(parents=True, exist_ok=True)
        self.requests = requests
        self.log_path = Path("/tmp/comfyui.log")
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        environment = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        self.server_process = subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "0.0.0.0",
                "--port",
                "8188",
                "--disable-auto-launch",
                "--disable-cuda-malloc",
                "--disable-comfy-compiler",
                "--input-directory",
                "/tmp/comfy/input",
                "--output-directory",
                "/tmp/comfy/output",
                "--user-directory",
                "/tmp/comfy/user",
                "--temp-directory",
                "/tmp/comfy/temp",
            ],
            cwd=COMFY,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            env=environment,
        )

        deadline = time.time() + 60 * 20
        while time.time() < deadline:
            if self.server_process.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-12000:]
                raise RuntimeError(
                    f"ComfyUI exited during startup with code {self.server_process.returncode}:\n{tail}"
                )
            try:
                response = requests.get("http://127.0.0.1:8188/system_stats", timeout=5)
                if response.ok:
                    print("ComfyUI ready", flush=True)
                    return
            except requests.RequestException:
                time.sleep(1)

        tail = self.log_path.read_text(errors="replace")[-8000:]
        raise RuntimeError(f"ComfyUI did not start:\n{tail}")

    def _run_once(
        self,
        graph: dict[str, Any],
        seed: int,
        label: str,
        width: int,
        height: int,
        filename_prefix: str,
    ) -> dict[str, Any]:
        prompt = copy.deepcopy(graph)
        prompt["118"]["inputs"]["value"] = height
        prompt["119"]["inputs"]["value"] = width
        prompt["105:15"]["inputs"]["noise_seed"] = seed
        prompt["92"]["inputs"]["filename_prefix"] = filename_prefix

        started = time.perf_counter()
        prompt_response = self.requests.post(
            "http://127.0.0.1:8188/prompt",
            json={"prompt": prompt, "client_id": str(uuid.uuid4())},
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
            payload = response.json()
            candidate = payload.get(prompt_id)
            if isinstance(candidate, dict):
                status = candidate.get("status") or {}
                if status.get("status_str") == "error":
                    raise RuntimeError(json.dumps(status, sort_keys=True))
                if status.get("completed") is True:
                    history = candidate
                    break
            time.sleep(0.25)

        if history is None:
            raise TimeoutError(f"ComfyUI did not finish prompt {prompt_id}")

        wall_seconds = time.perf_counter() - started
        comfy_seconds = _latest_comfy_execution_seconds(self.log_path)
        outputs = _output_metadata(history)
        if comfy_seconds is None or not outputs:
            raise RuntimeError(f"ComfyUI returned incomplete results for {prompt_id}")

        print(f"{label}: wall={wall_seconds:.3f}s comfy={comfy_seconds:.3f}s", flush=True)
        return {
            "label": label,
            "seed": seed,
            "prompt_id": prompt_id,
            "wall_seconds": wall_seconds,
            "comfy_execution_seconds": comfy_seconds,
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
        warmup_runs: int = 3,
        measured_runs: int = 10,
        base_seed: int = 257954614085182,
        width: int = WIDTH,
        height: int = HEIGHT,
    ) -> str:
        if warmup_runs < 0 or measured_runs < 1:
            raise ValueError("warmup_runs must be non-negative and measured_runs must be positive")
        _validate_resolution(width, height)

        warmups = [
            self._run_once(
                workflow,
                base_seed + index,
                f"warmup-{index + 1}",
                width,
                height,
                f"benchmark/t2v_dense/warmup_{index + 1}_{base_seed + index}",
            )
            for index in range(warmup_runs)
        ]
        measured = [
            self._run_once(
                workflow,
                base_seed + warmup_runs + index,
                f"measured-{index + 1}",
                width,
                height,
                f"benchmark/t2v_dense/measured_{index + 1}_{base_seed + warmup_runs + index}",
            )
            for index in range(measured_runs)
        ]

        result_dir = Path(WEIGHTS_ROOT) / "benchmark_results"
        result_dir.mkdir(parents=True, exist_ok=True)
        resolution = f"{width}x{height}"
        remote_result = result_dir / f"pika_flex_t2v_dense_native_save_video_{resolution}.json"
        preview_path = result_dir / f"pika_flex_t2v_dense_native_save_video_{resolution}_preview.mp4"
        for item in measured[-1]["outputs"]:
            source = Path("/tmp/comfy/output") / item["subfolder"] / item["filename"]
            if source.is_file() and source.suffix.lower() == ".mp4":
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
            },
            "configuration": {
                "workflow": "t2v_v1_pika_flex.json",
                "attention": "dense_int8",
                "video_vae": "native_int8_convrot",
                "speedkit": True,
                "speedkit_source_commit": SPEEDKIT_SOURCE_COMMIT,
                "native_int8_vae_revision": NATIVE_INT8_VAE_REVISION,
                "width": width,
                "height": height,
                "frames": 124,
                "fps": FPS,
                "duration_seconds": 5.0,
                "steps": 6,
                "sampler": "lcm",
                "lora": "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
                "lora_strength": 1.0,
                "output": "native_save_video",
            },
            "graph_sha256": _graph_sha256(workflow),
            "warmup_runs": warmup_runs,
            "measured_runs": measured_runs,
            "warmup": [
                {"label": run["label"], "wall_seconds": run["wall_seconds"]}
                for run in warmups
            ],
            "measured": measured,
            "summary": self._summary(measured),
            "comfy_execution_summary": {
                "mean": statistics.mean(run["comfy_execution_seconds"] for run in measured),
                "median": statistics.median(run["comfy_execution_seconds"] for run in measured),
                "min": min(run["comfy_execution_seconds"] for run in measured),
                "max": max(run["comfy_execution_seconds"] for run in measured),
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
    warmup_runs: int = 3,
    measured_runs: int = 10,
    base_seed: int = 257954614085182,
    width: int = WIDTH,
    height: int = HEIGHT,
    result_path: str | None = None,
) -> None:
    workflow_file = Path(workflow_path).expanduser().resolve()
    if not workflow_file.is_file():
        raise FileNotFoundError(workflow_file)
    if warmup_runs < 1 or measured_runs < 1:
        raise ValueError("warmup_runs and measured_runs must be positive")
    _validate_resolution(width, height)
    if result_path is None:
        result_path = str(
            _MODULE_PATH.with_name("results")
            / f"pika_flex_modal_t2v_dense_int8_native_int8_convrot_v039_{width}x{height}.json"
        )

    sys.path.insert(0, str(_MODULE_PATH.parent))
    from pika_flex_workflow import graph_sha256, load_workflow, apply_t2v_speedkit_native_int8_vae

    source_graph = load_workflow(workflow_file)
    graph = apply_t2v_speedkit_native_int8_vae(
        source_graph,
        release_embeddings=RELEASE_EMBEDDINGS,
        attention_backend=ATTENTION_BACKEND,
    )

    print(
        f"Starting {APP_NAME}: attention={ATTENTION_BACKEND}, vae={VIDEO_VAE_BACKEND}, "
        f"resolution={width}x{height}, warmups={warmup_runs}, measured={measured_runs}, "
        f"graph={graph_sha256(graph)}",
        flush=True,
    )
    result_json = PikaFlexT2VSpeedKitRunner().benchmark.remote(
        graph,
        warmup_runs,
        measured_runs,
        base_seed,
        width,
        height,
    )

    result = json.loads(result_json)
    output = Path(result_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved benchmark result to {output}", flush=True)
