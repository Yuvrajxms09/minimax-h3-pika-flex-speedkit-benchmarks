"""Single-request Modal inference runner for the qualified Pika Flex I2V path.

Compared with the Sage + FP16 baseline, this runner uses:

* Dense SpeedKit INT8 attention and the SpeedKit SM120 fused DiT kernels.
* The native INT8 ConvRot video VAE
  (``minimax_h3_video_vae_int8_convrot.safetensors``).
* The same Pika Flex LoRA, six-step LCM schedule, dimensions, frame count,
  audio VAE, and native ``SaveVideo`` output as the baseline graph.

Runtime sources:

* SpeedKit runtime: https://github.com/Yuvrajxms09/minimax-h3-pika-flex-speedkit-benchmarks
  (the repository's ``speedkit/`` directory is copied into the image).
* SpeedKit upstream reference: https://github.com/Tokha233/ComfyUI-H3-SpeedKit
  (the runner does not clone this upstream repository).
* CUTLASS build source: https://github.com/NVIDIA/cutlass, tag ``v4.5.0``.
* Native INT8 VAE:
  https://huggingface.co/Comfy-Org/MiniMax-H3/blob/4b53a35191437de05370da548e59aeabe2a5a09a/vae/minimax_h3_video_vae_int8_convrot.safetensors

The image uses CUDA 13.0, ComfyUI 0.39.0, Comfy-Kitchen 0.2.36, and the
RTX PRO 6000 target. The INT8 VAE file must already be present in the
``h3-weights`` Modal Volume. This file submits one request, copies the MP4 to
the volume, and returns its path; it does not benchmark, loop over requests,
or write timing statistics.
"""

from __future__ import annotations

import copy
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import modal


COMFY = "/opt/ComfyUI"
COMFYUI_REF = "v0.39.0"
COMFYUI_COMMIT = "b0b743566f65daafc423b4fea8a2fbda94b3384a"
KITCHEN_VERSION = "0.2.36"
GPU = "RTX-PRO-6000"

ATTENTION_BACKEND = "dense_int8"
RELEASE_EMBEDDINGS = False
WIDTH = 704
HEIGHT = 704
APP_NAME = "h3-pika-flex-dense-int8-vae-inference-v039"

WEIGHTS_ROOT = "/weights"
WEIGHTS_VOLUME_NAME = "h3-weights"

_MODULE_PATH = Path(__file__).resolve()
WORKFLOW_DEFAULT = _MODULE_PATH.with_name("workflows") / "i2v_v1_pika_flex.json"
SPEEDKIT_ROOT = _MODULE_PATH.parent.parent / "speedkit"
if not SPEEDKIT_ROOT.is_dir():
    raise FileNotFoundError(f"SpeedKit source directory is missing: {SPEEDKIT_ROOT}")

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
        f"cd {COMFY}/custom_nodes && set -e && for d in */; do if [ -f \"$d/requirements.txt\" ]; then pip install --no-cache-dir -r \"$d/requirements.txt\"; fi; done",
        "pip uninstall -y kernels",
        "python -c \"import huggingface_hub, transformers; assert huggingface_hub.__version__ == '0.36.2'; assert transformers.__version__ == '4.57.6'\"",
        "python -m pip install --no-cache-dir --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu130 'torchaudio==2.11.0+cu130'",
        "python -c \"import torch, torchaudio; assert torch.__version__.startswith('2.12.0'); assert torchaudio.__version__.startswith('2.11.0')\"",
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


def _find_mp4_output(history: dict[str, Any]) -> Path:
    for node_output in (history.get("outputs") or {}).values():
        if not isinstance(node_output, dict):
            continue
        for values in node_output.values():
            if not isinstance(values, list):
                continue
            for value in values:
                if not isinstance(value, dict):
                    continue
                filename = str(value.get("filename", ""))
                if Path(filename).suffix.lower() != ".mp4":
                    continue
                source = Path("/tmp/comfy/output") / str(value.get("subfolder", "")) / filename
                if source.is_file():
                    return source
    raise RuntimeError("ComfyUI completed without producing an MP4 output")


def _volume_output_path(output_name: str) -> Path:
    path = Path(output_name)
    if path.name != output_name or path.suffix.lower() != ".mp4":
        raise ValueError("output_name must be a single .mp4 filename")
    return Path(WEIGHTS_ROOT) / "inference_outputs" / "i2v" / path.name


@app.cls(
    image=image,
    volumes={WEIGHTS_ROOT: weights},
    gpu=GPU,
    timeout=60 * 60,
    startup_timeout=60 * 20,
    scaledown_window=60 * 10,
    max_containers=1,
)
class PikaFlexDenseI2VInference:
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

        deadline = time.monotonic() + 60 * 20
        while time.monotonic() < deadline:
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

    @modal.method()
    def infer(
        self,
        workflow: dict[str, Any],
        first_frame_name: str,
        first_frame_bytes: bytes,
        seed: int | None = None,
        output_name: str = "pika_flex_i2v.mp4",
    ) -> str:
        prompt = copy.deepcopy(workflow)
        prompt["114"]["inputs"]["image"] = first_frame_name
        prompt["115"]["inputs"]["image"] = ""
        prompt["151"]["inputs"]["value"] = WIDTH
        prompt["152"]["inputs"]["value"] = HEIGHT
        prompt["92"]["inputs"]["filename_prefix"] = "inference/pika_flex_i2v"
        if seed is not None:
            prompt["105:15"]["inputs"]["noise_seed"] = seed

        mime_type = mimetypes.guess_type(first_frame_name)[0] or "application/octet-stream"
        upload = self.requests.post(
            "http://127.0.0.1:8188/upload/image",
            files={"image": (first_frame_name, first_frame_bytes, mime_type)},
            data={"type": "input", "overwrite": "true"},
            timeout=120,
        )
        upload.raise_for_status()
        upload_info = upload.json()
        uploaded_name = str(upload_info.get("name", first_frame_name))
        uploaded_subfolder = str(upload_info.get("subfolder", ""))
        prompt["114"]["inputs"]["image"] = (
            f"{uploaded_subfolder}/{uploaded_name}" if uploaded_subfolder else uploaded_name
        )

        prompt_response = self.requests.post(
            "http://127.0.0.1:8188/prompt",
            json={"prompt": prompt, "client_id": str(uuid.uuid4())},
            timeout=120,
        )
        prompt_response.raise_for_status()
        prompt_id = prompt_response.json()["prompt_id"]

        history = None
        deadline = time.monotonic() + 60 * 20
        while time.monotonic() < deadline:
            response = self.requests.get(
                f"http://127.0.0.1:8188/history/{prompt_id}",
                timeout=30,
            )
            response.raise_for_status()
            candidate = response.json().get(prompt_id)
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

        source = _find_mp4_output(history)
        destination = _volume_output_path(output_name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        weights.commit()
        print(f"Saved output to {destination}", flush=True)
        return str(destination)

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
    first_frame_path: str,
    workflow_path: str = str(WORKFLOW_DEFAULT),
    seed: int | None = None,
    output_name: str = "pika_flex_i2v.mp4",
) -> None:
    workflow_file = Path(workflow_path).expanduser().resolve()
    first_frame_file = Path(first_frame_path).expanduser().resolve()
    if not workflow_file.is_file():
        raise FileNotFoundError(workflow_file)
    if not first_frame_file.is_file():
        raise FileNotFoundError(first_frame_file)

    sys.path.insert(0, str(_MODULE_PATH.parent))
    from pika_flex_workflow import apply_speedkit_native_int8_vae, load_workflow

    graph = apply_speedkit_native_int8_vae(
        load_workflow(workflow_file),
        release_embeddings=RELEASE_EMBEDDINGS,
        attention_backend=ATTENTION_BACKEND,
        include_vae_guard=False,
    )
    result = PikaFlexDenseI2VInference().infer.remote(
        graph,
        first_frame_file.name,
        first_frame_file.read_bytes(),
        seed,
        output_name,
    )
    print(result, flush=True)
