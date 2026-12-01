"""Qualify isolated Sage-preserving DiT candidates on the fixed Pika graph.

The runner intentionally supports only one DiT patch owner per invocation:

* ``rowchunk_1024``, ``rowchunk_2048`` or ``rowchunk_4096``;
* ``rapid_h3_sm120`` for Rapid-H3 ``int8_rot`` linears.

All runs are hard-gated to the production qualification stack: RTX PRO 6000
(SM120), CUDA 13.0, PyTorch 2.12, Triton 3.7, ComfyUI 0.39.0 at the pinned
commit, Comfy-Kitchen 0.2.36, SageAttention 2.2.0, the fixed Pika Flex LoRA,
and the six-transition LCM graph. Missing candidate hit evidence or fallback
evidence aborts the run; this runner never relabels a baseline execution as an
optimized result.

Run from the repository root, without deploying the production app:

    modal run integration/modal_pika_flex_sage_candidates_benchmark.py \
      --candidate-variant rowchunk_2048 \
      --warmup-runs 5 --measured-runs 5 \
      --width 576 --height 1024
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


COMFY = "/opt/ComfyUI"
WEIGHTS_ROOT = "/weights"
WEIGHTS_VOLUME_NAME = "h3-weights"
GPU = "RTX-PRO-6000"
APP_NAME = "h3-pika-flex-sage-candidates-20261201"

COMFYUI_REF = "v0.39.0"
COMFYUI_COMMIT = "b0b743566f65daafc423b4fea8a2fbda94b3384a"
KITCHEN_VERSION = "0.2.36"
TORCH_PREFIX = "2.12.0"
CUDA_VERSION = "13.0"
TRITON_VERSION = "3.7.0"
COMPUTE_CAPABILITY = (12, 0)
SAGEATTENTION_REF = "v2.2.0"
ROWCHUNK_COMMIT = "269e9ef20a2c6d36c6fb93361c38df4140547ad9"
RAPID_H3_COMMIT = "b9c78763122a172d7efad51799c1ce10ca1af598"
CUTLASS_REF = "v4.5.0"
QUALIFICATION_PATCH_SHA256 = "cf9a2d710d0bbb394b318fb4ae661c2837b2e6661cd1a767290ed38d49beb19f"
QUALIFICATION_ADAPTER_SHA256 = "96954124d9d1a18506552ada2c06a387469bfcfaa5eaa683b89737f2c32a80d4"

ROWCHUNK_URL = "https://github.com/barkeslim-ops/ComfyUI-H3-Int8RowChunk.git"
RAPID_H3_URL = "https://github.com/jeet0733/Rapid-H3.git"
CUTLASS_URL = "https://github.com/NVIDIA/cutlass.git"

WORKFLOW_DEFAULT = Path(__file__).with_name("workflows") / "i2v_v1_pika_flex.json"
FIRST_FRAME_DEFAULT = Path("/Users/yuvraj/Downloads/rdj_far.webp")
RESULTS_DEFAULT = Path(__file__).with_name("results") / "pika_flex_sage_candidate.json"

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
SUPPORTED_VARIANTS = {
    "rowchunk_1024",
    "rowchunk_2048",
    "rowchunk_4096",
    "rapid_h3_sm120",
    "rapid_h3_int8_attention_190_strict_ab",
}

weights = modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=False)
app = modal.App(APP_NAME)


def _pinned_checkout(url: str, directory: str, commit: str) -> str:
    return (
        f"git init {directory} && git -C {directory} remote add origin {url} && "
        f"git -C {directory} fetch --depth 1 origin {commit} && "
        f"git -C {directory} checkout --detach FETCH_HEAD"
    )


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
    .pip_install(
        "setuptools",
        "wheel",
        "packaging",
        "ninja",
        "requests",
        "triton==3.7.0",
    )
    .add_local_dir(
        Path(__file__).with_name("rapid_h3_qualification"),
        "/opt/qualification",
        copy=True,
    )
    .run_commands(
        _pinned_checkout(ROWCHUNK_URL, "/opt/src/rowchunk", ROWCHUNK_COMMIT),
        _pinned_checkout(RAPID_H3_URL, "/opt/src/rapid_h3", RAPID_H3_COMMIT),
        _pinned_checkout(CUTLASS_URL, "/opt/cutlass", CUTLASS_REF),
        "git -C /opt/src/rapid_h3 apply /opt/qualification/rapid_h3_qualification.patch",
        f"git init {COMFY} && git -C {COMFY} remote add origin https://github.com/comfyanonymous/ComfyUI.git && "
        f"git -C {COMFY} fetch --depth 1 origin {COMFYUI_COMMIT} && git -C {COMFY} checkout --detach {COMFYUI_COMMIT}",
        f"pip install --no-cache-dir -r {COMFY}/requirements.txt",
        f"pip install --no-cache-dir 'comfy-kitchen=={KITCHEN_VERSION}' 'huggingface-hub<2.0'",
        f"mkdir -p {COMFY}/custom_nodes && cd {COMFY}/custom_nodes && git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git && git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
        f"cd {COMFY}/custom_nodes && for d in */; do [ -f \"$d/requirements.txt\" ] && pip install --no-cache-dir -r \"$d/requirements.txt\"; done; true",
        "python -m pip install --no-cache-dir --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu130 'torchaudio==2.11.0+cu130'",
        f"mkdir -p {COMFY}/custom_nodes/ComfyUI-H3-Int8RowChunk && cp /opt/src/rowchunk/__init__.py {COMFY}/custom_nodes/ComfyUI-H3-Int8RowChunk/__init__.py",
        f"cp -a /opt/src/rapid_h3/custom_nodes/rapid_h3 {COMFY}/custom_nodes/rapid_h3",
        f"mkdir -p {COMFY}/custom_nodes/ZZ-H3RapidQualification && cp /opt/qualification/__init__.py {COMFY}/custom_nodes/ZZ-H3RapidQualification/__init__.py",
        f"git clone --branch {SAGEATTENTION_REF} --depth 1 https://github.com/thu-ml/SageAttention.git /tmp/sage",
        "cd /tmp/sage && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=8 pip install . --no-build-isolation",
        "rm -rf /tmp/sage",
        f"cat > {COMFY}/extra_model_paths.yaml <<'EOF'\n"
        f"h3:\n  base_path: {WEIGHTS_ROOT}\n"
        f"  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n"
        f"  vae: vae\n  loras: loras\nEOF",
        "python -c \"import torch; assert torch.__version__.startswith('2.12.0'), torch.__version__; assert torch.version.cuda == '13.0', torch.version.cuda; print('candidate image ABI:', torch.__version__, torch.version.cuda)\"",
    )
)


def _download_missing_assets() -> dict[str, str]:
    from huggingface_hub import snapshot_download

    target_root = Path(WEIGHTS_ROOT)
    before = {
        target: (target_root / target).is_file() and (target_root / target).stat().st_size > 0
        for target in MODEL_FILES
    }
    missing = [target for target, present in before.items() if not present]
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
        result[name] = "present" if before[name] else "snapshot_downloaded"
    return result


@app.function(image=image, volumes={WEIGHTS_ROOT: weights}, timeout=60 * 60)
def ensure_assets() -> dict[str, str]:
    result = _download_missing_assets()
    if any(status != "present" for status in result.values()):
        weights.commit()
    print("H3 asset status:\n" + json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def _gpu_snapshot() -> dict[str, Any]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return {"error": str(error)}
    fields = [field.strip() for field in output.splitlines()[0].split(",")]
    snapshot = dict(zip(("name", "memory_used_mib", "memory_total_mib", "driver_version"), fields))
    for key in ("memory_used_mib", "memory_total_mib"):
        try:
            snapshot[key] = int(snapshot[key])
        except (KeyError, ValueError):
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
                outputs.append({
                    "filename": filename,
                    "subfolder": str(value.get("subfolder", "")),
                    "type": str(value.get("type", "output")),
                    "bytes": path.stat().st_size if path.is_file() else None,
                })
    return outputs


def _execution_error_summary(status: dict[str, Any]) -> dict[str, Any]:
    for message in status.get("messages", []):
        if not isinstance(message, list) or len(message) != 2 or message[0] != "execution_error":
            continue
        payload = message[1]
        if isinstance(payload, dict):
            return {
                key: payload[key]
                for key in ("node_id", "node_type", "exception_type", "exception_message", "traceback")
                if key in payload
            }
    return {"status_str": status.get("status_str"), "messages": status.get("messages", [])[-1:]}


def _candidate_evidence(variant: str, lines: list[str]) -> dict[str, Any]:
    row_lines = [line for line in lines if "h3_int8_rowchunk" in line]
    row_splits = [
        int(match.group(1))
        for line in row_lines
        for match in [re.search(r",\s*(\d+)\s+INT8 linears split", line)]
        if match
    ]
    rapid_lines = [line for line in lines if "rapid-h3" in line.lower()]
    rapid_patched = [
        int(match.group(1))
        for line in rapid_lines
        for match in [re.search(r"int8_rot:\s*(\d+)\s+linears patched", line, re.IGNORECASE)]
        if match
    ]
    custom_attention_lines = [
        line for line in rapid_lines if "custom_int8_attention call" in line.lower()
    ]
    custom_attention_calls = [
        int(match.group(1))
        for line in custom_attention_lines
        for match in [re.search(r"call=(\d+)", line, re.IGNORECASE)]
        if match
    ]
    if custom_attention_lines and not custom_attention_calls:
        custom_attention_calls = list(range(1, len(custom_attention_lines) + 1))
    scoped = row_lines if variant.startswith("rowchunk_") else rapid_lines
    failures = [
        line for line in scoped
        if re.search(r"fallback|disabled|unavailable|unsupported|error|failed", line, re.IGNORECASE)
    ]
    sage_lines = [
        line for line in lines
        if re.search(r"sage.*attention|attention.*sage", line, re.IGNORECASE)
    ]
    sage_fallbacks = [
        line for line in lines
        if re.search(r"sage.*(fallback|pytorch)|using pytorch.*attention", line, re.IGNORECASE)
    ]
    return {
        "rowchunk_lines": row_lines,
        "rowchunk_split_counts": row_splits,
        "rapid_h3_lines": rapid_lines,
        "rapid_h3_patched_counts": rapid_patched,
        "rapid_h3_custom_attention_lines": custom_attention_lines,
        "rapid_h3_custom_attention_calls": custom_attention_calls,
        "candidate_failure_or_fallback_lines": failures,
        "sage_lines": sage_lines,
        "sage_fallback_lines": sage_fallbacks,
    }


@app.cls(
    image=image,
    volumes={WEIGHTS_ROOT: weights},
    gpu=GPU,
    timeout=60 * 60,
    startup_timeout=60 * 20,
    scaledown_window=60 * 10,
    max_containers=1,
)
class PikaFlexSageCandidateBenchmark:
    @modal.enter()
    def start(self) -> None:
        for directory in ("input", "output", "user", "temp"):
            Path("/tmp/comfy", directory).mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update({
            "PYTHONNOUSERSITE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "RAPIDH3_VAE_FAST": "0",
            "RAPIDH3_CUTLASS": "/opt/cutlass",
            "RAPIDH3_BUILD": "/tmp/rapid_h3_build",
            "RAPIDH3_QUALIFICATION_LOG": "1",
        })
        self.log_path = Path("/tmp/comfy/comfyui.log")
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        self.started_at = time.perf_counter()
        self.process = subprocess.Popen(
            [
                "python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
                "--disable-auto-launch", "--dont-print-server", "--disable-cuda-malloc",
                "--disable-comfy-compiler",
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
                raise RuntimeError(
                    f"ComfyUI exited during startup with code {self.process.returncode}\n"
                    f"{self.log_path.read_text(errors='replace')[-16000:]}"
                )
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

    def _preflight_graph(self, workflow: dict[str, Any], variant: str) -> dict[str, Any]:
        import importlib.metadata
        import requests
        import torch

        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"unsupported candidate variant: {variant}")
        if str(torch.__version__)[:5] != TORCH_PREFIX[:5]:
            raise RuntimeError(f"qualification requires PyTorch {TORCH_PREFIX}.*, got {torch.__version__}")
        if str(torch.version.cuda) != CUDA_VERSION:
            raise RuntimeError(f"qualification requires CUDA {CUDA_VERSION}, got {torch.version.cuda}")
        capability = tuple(torch.cuda.get_device_capability(0))
        if capability != COMPUTE_CAPABILITY:
            raise RuntimeError(f"qualification requires SM120, got {capability}")
        gpu_name = torch.cuda.get_device_name(0)
        if "RTX PRO 6000" not in gpu_name.upper():
            raise RuntimeError(f"qualification requires RTX PRO 6000, got {gpu_name!r}")
        kitchen = importlib.metadata.version("comfy-kitchen")
        triton = importlib.metadata.version("triton")
        sage = importlib.metadata.version("sageattention")
        if kitchen != KITCHEN_VERSION or triton != TRITON_VERSION or sage != "2.2.0":
            raise RuntimeError(
                f"qualification package mismatch: comfy-kitchen={kitchen}, triton={triton}, sageattention={sage}"
            )
        actual_comfy = subprocess.check_output(["git", "-C", COMFY, "rev-parse", "HEAD"], text=True).strip()
        if actual_comfy != COMFYUI_COMMIT:
            raise RuntimeError(f"ComfyUI checkout mismatch: expected {COMFYUI_COMMIT}, got {actual_comfy}")
        rowchunk_actual = subprocess.check_output(
            ["git", "-C", "/opt/src/rowchunk", "rev-parse", "HEAD"], text=True
        ).strip()
        rapid_actual = subprocess.check_output(
            ["git", "-C", "/opt/src/rapid_h3", "rev-parse", "HEAD"], text=True
        ).strip()
        if rowchunk_actual != ROWCHUNK_COMMIT or rapid_actual != RAPID_H3_COMMIT:
            raise RuntimeError(
                f"candidate source mismatch: rowchunk={rowchunk_actual}, rapid_h3={rapid_actual}"
            )
        qualification_patch = Path("/opt/qualification/rapid_h3_qualification.patch")
        rapid_source = Path("/opt/src/rapid_h3/custom_nodes/rapid_h3/__init__.py")
        patch_hash = hashlib.sha256(qualification_patch.read_bytes()).hexdigest()
        adapter_hash = hashlib.sha256(Path("/opt/qualification/__init__.py").read_bytes()).hexdigest()
        if patch_hash != QUALIFICATION_PATCH_SHA256 or adapter_hash != QUALIFICATION_ADAPTER_SHA256:
            raise RuntimeError(
                "Rapid-H3 qualification adapter hash mismatch: "
                f"patch={patch_hash}, adapter={adapter_hash}"
            )
        if "RAPIDH3_QUALIFICATION_LOG" not in rapid_source.read_text(errors="replace"):
            raise RuntimeError("Rapid-H3 qualification source patch is not applied")

        object_info = requests.get("http://127.0.0.1:8188/object_info", timeout=60)
        object_info.raise_for_status()
        registered = object_info.json()
        required_nodes = sorted({
            node.get("class_type")
            for node in workflow.values()
            if isinstance(node, dict) and isinstance(node.get("class_type"), str)
        })
        missing_nodes = [node for node in required_nodes if node not in registered]
        if missing_nodes:
            raise RuntimeError(
                f"node-registration preflight failed: missing={missing_nodes}\n"
                f"log_tail={self.log_path.read_text(errors='replace')[-16000:]}"
            )
        if "121" not in workflow or workflow["121"].get("class_type") != "PathchSageAttentionKJ":
            raise RuntimeError("candidate graph must retain the production Sage node")
        if variant == "rapid_h3_int8_attention_190_strict_ab":
            final_ref = workflow["105:16"]["inputs"].get("model")
            final_node = workflow.get(str(final_ref[0])) if isinstance(final_ref, list) else None
            if not isinstance(final_node, dict) or final_node.get("class_type") != "PikaFlexRapidH3Int8Attention":
                raise RuntimeError("strict Rapid-H3 attention candidate is missing its explicit adapter node")
        if any(
            isinstance(node, dict) and node.get("class_type") == "ModelSparseAttention"
            for node in workflow.values()
        ):
            raise RuntimeError("Sol/sparse attention is forbidden in the qualification graph")
        report = {
            "candidate_variant": variant,
            "comfyui_ref": COMFYUI_REF,
            "comfyui_commit": actual_comfy,
            "comfy_kitchen": kitchen,
            "torch": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "triton": triton,
            "sageattention": sage,
            "gpu": gpu_name,
            "compute_capability": list(capability),
            "rowchunk_commit": rowchunk_actual,
            "rapid_h3_commit": rapid_actual,
            "cutlass_ref": CUTLASS_REF,
            "rapid_h3_qualification_patch_sha256": patch_hash,
            "rapid_h3_qualification_adapter_sha256": adapter_hash,
            "required_nodes": required_nodes,
            "registered_nodes": len(registered),
            "system_stats": requests.get("http://127.0.0.1:8188/system_stats", timeout=30).json(),
            "launch_flags": ["--disable-cuda-malloc", "--disable-comfy-compiler"],
            "sage_runtime_contract": "PathchSageAttentionKJ present; sageattention imported; fallback lines fatal",
        }
        print("Candidate preflight passed:\n" + json.dumps(report, indent=2, sort_keys=True), flush=True)
        return report

    def _run_once(self, workflow: dict[str, Any], variant: str, label: str, seed: int) -> dict[str, Any]:
        import requests

        graph = copy.deepcopy(workflow)
        graph["105:15"]["inputs"]["noise_seed"] = seed
        graph["92"]["inputs"]["filename_prefix"] = f"benchmark/pika_flex_{variant}/{label}_{seed}"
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
            candidate = result.json().get(prompt_id)
            if isinstance(candidate, dict):
                status = candidate.get("status") or {}
                if status.get("completed") is True:
                    history = candidate
                    break
                if status.get("status_str") == "error":
                    raise RuntimeError(
                        "ComfyUI prompt failed; candidate qualification has no fallback: "
                        + json.dumps(_execution_error_summary(status), sort_keys=True)[:12000]
                    )
            time.sleep(0.25)
        if history is None:
            raise TimeoutError(f"ComfyUI did not complete prompt {prompt_id}")

        finished = time.perf_counter()
        after = _gpu_snapshot()
        log_delta = self.log_path.read_text(errors="replace")[log_before:].splitlines()
        evidence = _candidate_evidence(variant, log_delta)
        if evidence["candidate_failure_or_fallback_lines"] or evidence["sage_fallback_lines"]:
            raise RuntimeError(
                f"candidate fallback/error evidence for {variant}:\n"
                + "\n".join((evidence["candidate_failure_or_fallback_lines"] + evidence["sage_fallback_lines"])[-30:])
            )
        item = {
            "label": label,
            "seed": seed,
            "prompt_id": prompt_id,
            "wall_seconds": finished - started,
            "comfy_execution_seconds": _latest_comfy_execution_seconds(self.log_path),
            "gpu_before": before,
            "gpu_after": after,
            "candidate_evidence": evidence,
            "outputs": _output_metadata(history),
        }
        print(
            f"{label}: wall={item['wall_seconds']:.3f}s comfy={item['comfy_execution_seconds']}s "
            f"candidate={variant}",
            flush=True,
        )
        return item

    @modal.method()
    def benchmark(
        self,
        workflow: dict[str, Any],
        first_frame_name: str,
        first_frame_bytes: bytes,
        candidate_variant: str,
        warmup_runs: int = 5,
        measured_runs: int = 5,
        base_seed: int = 257954614085182,
        width: int = 576,
        height: int = 1024,
    ) -> str:
        if candidate_variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"unsupported candidate variant: {candidate_variant}")
        if warmup_runs < 5 or measured_runs < 5:
            raise ValueError("qualification requires at least five warmup and five measured runs")
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError(f"width and height must be positive multiples of 32, got {width}x{height}")
        workflow = copy.deepcopy(workflow)
        workflow["151"]["inputs"]["value"] = width
        workflow["152"]["inputs"]["value"] = height
        self.preflight_report = self._preflight_graph(workflow, candidate_variant)
        Path("/tmp/comfy/input", first_frame_name).write_bytes(first_frame_bytes)
        workflow["114"]["inputs"]["image"] = first_frame_name
        workflow["115"]["inputs"]["image"] = ""

        warmups = [
            self._run_once(workflow, candidate_variant, f"warmup_{index + 1}", base_seed + index)
            for index in range(warmup_runs)
        ]
        measured = [
            self._run_once(
                workflow,
                candidate_variant,
                f"steady_{index + 1}",
                base_seed + warmup_runs + index,
            )
            for index in range(measured_runs)
        ]
        all_evidence = [
            item["candidate_evidence"]
            for item in [*warmups, *measured]
        ]
        split_counts = [count for evidence in all_evidence for count in evidence["rowchunk_split_counts"]]
        patched_counts = [count for evidence in all_evidence for count in evidence["rapid_h3_patched_counts"]]
        custom_attention_calls = [
            count
            for evidence in all_evidence
            for count in evidence["rapid_h3_custom_attention_calls"]
        ]
        if candidate_variant.startswith("rowchunk_"):
            if not split_counts or max(split_counts) <= 0:
                raise RuntimeError("RowChunk candidate produced no positive split-count evidence")
        elif candidate_variant == "rapid_h3_int8_attention_190_strict_ab":
            if not custom_attention_calls or max(custom_attention_calls) <= 0:
                raise RuntimeError("Rapid-H3 custom-attention candidate produced no dispatch evidence")
        else:
            if not patched_counts or max(patched_counts) <= 0:
                raise RuntimeError("Rapid-H3 candidate produced no positive int8_rot patch evidence")

        steady_wall = [item["wall_seconds"] for item in measured]
        steady_comfy = [
            item["comfy_execution_seconds"]
            for item in measured
            if item["comfy_execution_seconds"] is not None
        ]
        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "app": APP_NAME,
            "candidate_variant": candidate_variant,
            "gpu_request": GPU,
            "qualification_stack": {
                "gpu": GPU,
                "compute_capability": "sm_120",
                "cuda": CUDA_VERSION,
                "pytorch": "2.12.0+cu130",
                "triton": TRITON_VERSION,
                "comfyui": COMFYUI_REF,
                "comfyui_commit": COMFYUI_COMMIT,
                "comfy_kitchen": KITCHEN_VERSION,
                "sageattention": SAGEATTENTION_REF,
                "warmup_runs": warmup_runs,
                "measured_runs": measured_runs,
            },
            "source_commits": {
                "rowchunk": ROWCHUNK_COMMIT,
                "rapid_h3": RAPID_H3_COMMIT,
                "cutlass": CUTLASS_REF,
                "rapid_h3_qualification_patch_sha256": QUALIFICATION_PATCH_SHA256,
                "rapid_h3_qualification_adapter_sha256": QUALIFICATION_ADAPTER_SHA256,
            },
            "preflight": self.preflight_report,
            "contract": {
                "attention": (
                    "rapid_int8"
                    if candidate_variant == "rapid_h3_int8_attention_190_strict_ab"
                    else "sage"
                ),
                "sol_attention": False,
                "production_default": candidate_variant != "rapid_h3_int8_attention_190_strict_ab",
                "lora": "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
                "lora_strength": 1.0,
                "sampler": "lcm",
                "steps": 6,
                "sigmas": "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0",
                "shape": [width, height],
                "frames": 124,
                "fps": 24,
                "offload_requested": False,
                "candidate_isolated_from_speedkit": True,
            },
            "graph_sha256": hashlib.sha256(
                json.dumps(workflow, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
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
            "candidate_evidence_summary": {
                "rowchunk_split_counts": split_counts,
                "rapid_h3_patched_counts": patched_counts,
                "rapid_h3_custom_attention_calls": custom_attention_calls,
                "sage_fallback_lines": [
                    line
                    for evidence in all_evidence
                    for line in evidence["sage_fallback_lines"]
                ],
            },
        }
        preview = measured[-1]["outputs"][0] if measured[-1]["outputs"] else None
        if preview is None:
            raise RuntimeError("candidate benchmark produced no output artifact to preview")
        preview_source = Path("/tmp/comfy/output") / preview["subfolder"] / preview["filename"]
        if not preview_source.is_file() or preview_source.stat().st_size == 0:
            raise RuntimeError(f"candidate preview artifact is missing or empty: {preview_source}")
        remote_dir = Path("/weights/benchmark_results")
        remote_dir.mkdir(parents=True, exist_ok=True)
        preview_name = f"pika_flex_{candidate_variant}_preview_latest.mp4"
        shutil.copy2(preview_source, remote_dir / preview_name)
        result["preview_artifact"] = {
            "volume_path": f"benchmark_results/{preview_name}",
            "source_filename": preview["filename"],
            "bytes": (remote_dir / preview_name).stat().st_size,
            "seed": measured[-1]["seed"],
        }
        serialized = json.dumps(result, indent=2, sort_keys=True)
        result_file = remote_dir / f"pika_flex_{candidate_variant}.json"
        result_file.write_text(serialized + "\n", encoding="utf-8")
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
    candidate_variant: str = "rowchunk_2048",
    warmup_runs: int = 5,
    measured_runs: int = 5,
    base_seed: int = 257954614085182,
    result_path: str = str(RESULTS_DEFAULT),
    width: int = 576,
    height: int = 1024,
) -> None:
    if candidate_variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"candidate_variant must be one of {sorted(SUPPORTED_VARIANTS)}")
    if warmup_runs < 5 or measured_runs < 5:
        raise ValueError("qualification requires at least five warmup and five measured runs")
    workflow_file = Path(workflow_path).expanduser().resolve()
    first_frame_file = Path(first_frame_path).expanduser().resolve()
    if not workflow_file.is_file():
        raise FileNotFoundError(workflow_file)
    if not first_frame_file.is_file():
        raise FileNotFoundError(first_frame_file)

    from pika_flex_workflow import (
        build_variant,
        graph_sha256,
        load_manifest,
        load_workflow,
        validate_variant,
        validate_variant_combination,
    )

    manifest = load_manifest()
    validate_variant_combination([candidate_variant], manifest=manifest)
    graph = build_variant(load_workflow(workflow_file), candidate_variant, manifest=manifest)
    validate_variant(graph, candidate_variant, manifest=manifest)
    print(
        f"Starting isolated {APP_NAME}; candidate={candidate_variant}; "
        f"graph={graph_sha256(graph)}; GPU={GPU}; stack=CUDA13/ComfyUI0.39",
        flush=True,
    )
    print("Candidate evidence is strict: missing kernel hits, unsupported paths, and fallbacks abort.", flush=True)
    print(json.dumps(ensure_assets.remote(), indent=2, sort_keys=True), flush=True)
    result_json = PikaFlexSageCandidateBenchmark().benchmark.remote(
        workflow=graph,
        first_frame_name=first_frame_file.name,
        first_frame_bytes=first_frame_file.read_bytes(),
        candidate_variant=candidate_variant,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        base_seed=base_seed,
        width=width,
        height=height,
    )
    result = json.loads(result_json)
    output_path = Path(result_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved candidate benchmark result to {output_path}", flush=True)
