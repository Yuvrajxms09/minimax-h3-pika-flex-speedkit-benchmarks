# Colab integration for the two approved Pika Flex configurations

The attached `minimax_new_v4.ipynb` already submits the same API-format Pika
Flex workflow used by the benchmark runner. Its I2V cell changes the first
frame, prompt, canvas, duration, seed, fixed sigma schedule, sampler and LoRA,
then posts the graph to the local ComfyUI server. The optimization therefore
belongs in the graph-construction and installation cells, not in the HTTP
polling or MP4 download code.

The reusable notebook adapter is
[`integration/pika_flex_colab.py`](../integration/pika_flex_colab.py). It uses
the existing fail-closed transforms in
[`integration/pika_flex_workflow.py`](../integration/pika_flex_workflow.py),
installs the checked-in SpeedKit source as a ComfyUI custom node, builds its
SM120 kernels, installs the native INT8 VAE guard, downloads the native INT8
checkpoint with `snapshot_download`, and emits one of exactly two graph arms:

1. **Dense SpeedKit + native INT8 ConvRot VAE + native `SaveVideo`** — measured
   at **15.709350 s** in the fixed Modal qualification workload.
2. **Fused SpeedKit + SageAttention + native INT8 ConvRot VAE + native
   `SaveVideo`** — measured at **16.589912 s** in the same workload.

Both preserve the fixed Pika Flex LoRA at strength `1.0`, six LCM forwards,
the seven-value sigma schedule, the FP32 audio VAE and the native `SaveVideo`
boundary. Sol, sparse attention, alternate LoRAs, alternate step counts and
ComfyStreamer output are not part of this notebook integration.

## Maintained paste-ready artifacts

The notebook cell copies and the extra installation cell are kept together in
[`integration/colab/`](../integration/colab/):

- `pika_flex_i2v_inference.py` and `pika_flex_t2v_inference.py` are the original
  control cells;
- `pika_flex_i2v_inference_optimized.py` and
  `pika_flex_t2v_inference_optimized.py` are the explicit SpeedKit/native-INT8
  graph arms; and
- `pika_flex_colab_optimized_setup.py` is the top-level cell to paste after the
  notebook's existing base asset/KJNodes/Sage setup and before starting
  ComfyUI.

Use the setup file as the maintained installation cell. It does not repeat the
base model downloads or install Sage/KJNodes; it verifies those existing
artifacts, installs Comfy-Kitchen 0.2.36/Triton 3.7/PyAV, downloads only the
native INT8 video VAE with `snapshot_download`, builds the pinned SM120
SpeedKit kernels, links the two custom nodes and prints a reproducibility
report. It requires Colab Secrets `HF_TOKEN` and `GITHUB_TOKEN` when the
corresponding asset/checkout is not already present. It hard-fails on the
current CUDA 12.1 notebook setup; replace that with the pinned CUDA 13.0
environment first.

The original I2V control supports both first-frame I2V and last-frame L2V. The
optimized I2V cell currently has a first-frame-only graph contract and must not
be used for L2V until its `last_frame` branch is explicitly ported and tested.

## Notebook corrections required for matching the measured stack

Use `/content` consistently. The notebook currently allows Cell 0 to choose
`/workspace/ComfyUI` while later cells hard-code `/content/ComfyUI`; set one
`COMFY_ROOT = Path("/content/ComfyUI")` and use it in every cell.

The current installation cell also points at the CUDA 12.1 PyTorch index and
does not pin the qualification environment. The measured stack is:

- CUDA 13.0 and PyTorch `2.12.0+cu130`;
- Triton `3.7.0` and Comfy-Kitchen `0.2.36`;
- ComfyUI commit `b0b743566f65daafc423b4fea8a2fbda94b3384a`;
- SageAttention `v2.2.0` for the Sage arm;
- RTX PRO 6000/SM120 for the measured kernel path.

The adapter intentionally fails on another GPU or Torch/CUDA stack. It does
not silently fall back to native/BF16 attention or the FP16 VAE.

## Installation cell

Run this after `/content/ComfyUI` exists and before starting the server. The
benchmark repository is private, so keep `GITHUB_TOKEN` in Colab Secrets; do
not put it in a cell or notebook output. `BENCHMARK_REF` is a pinned tag in
the remote repository, not an unpinned branch.

```python
from pathlib import Path
import json
import os
import subprocess
import sys

from google.colab import userdata

COMFY_ROOT = Path("/content/ComfyUI").resolve()
MODELS_ROOT = COMFY_ROOT / "models"
BENCHMARK_ROOT = Path("/content/minimax_h3_pika_flex_speedkit_benchmarks").resolve()
BENCHMARK_REF = "colab-speedkit-v1"
CUTLASS_ROOT = Path("/content/h3-cutlass").resolve()

if not COMFY_ROOT.is_dir():
    raise FileNotFoundError(COMFY_ROOT)

github_token = (userdata.get("GITHUB_TOKEN") or "").strip()
if not BENCHMARK_ROOT.exists():
    clone_url = "https://github.com/Yuvrajxms09/minimax-h3-pika-flex-speedkit-benchmarks.git"
    clone_command = [
        "git", "clone", "--depth", "1", "--branch", BENCHMARK_REF,
        clone_url, str(BENCHMARK_ROOT),
    ]
    clone_environment = os.environ.copy()
    if github_token:
        clone_environment["GIT_CONFIG_COUNT"] = "1"
        clone_environment["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
        clone_environment["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: bearer {github_token}"
    subprocess.run(clone_command, env=clone_environment, check=True)

sys.path.insert(0, str(BENCHMARK_ROOT))
from integration.pika_flex_colab import ensure_h3_assets, install_speedkit

hf_token = (userdata.get("HF_TOKEN") or "").strip()
asset_report = ensure_h3_assets(MODELS_ROOT, hf_token=hf_token)
install_report = install_speedkit(
    repository_root=BENCHMARK_ROOT,
    comfy_root=COMFY_ROOT,
    cutlass_root=CUTLASS_ROOT,
)
print(json.dumps({"assets": asset_report, "speedkit": install_report}, indent=2, sort_keys=True))
```

The existing KJNodes installation is retained because the Sage arm uses
`PathchSageAttentionKJ`. The dense arm removes that node from its graph and
selects SpeedKit dense attention explicitly; leaving KJNodes installed is
harmless, but leaving its node in the dense graph would be a configuration
error and the adapter will not do that.

## Exact Torch/CUDA preflight

Replace the notebook's CUDA 12.1 install line with the pinned environment
before installing ComfyUI requirements, then assert versions after all pip
installs:

```python
subprocess.run([
    sys.executable, "-m", "pip", "install", "--no-cache-dir",
    "torch==2.12.0", "torchvision==0.27.0",
    "--index-url", "https://download.pytorch.org/whl/cu130",
], check=True)
subprocess.run([
    sys.executable, "-m", "pip", "install", "--no-cache-dir",
    "-r", str(COMFY_ROOT / "requirements.txt"),
    "comfy-kitchen==0.2.36", "huggingface-hub<2.0", "av>=14,<16",
], check=True)

import importlib.metadata
import torch

assert str(torch.version.cuda) == "13.0", torch.version.cuda
assert torch.__version__.startswith("2.12.0"), torch.__version__
assert tuple(torch.cuda.get_device_capability(0)) == (12, 0)
assert "RTX PRO 6000" in torch.cuda.get_device_name(0).upper()
assert importlib.metadata.version("comfy-kitchen") == "0.2.36"
assert importlib.metadata.version("triton") == "3.7.0"
```

Install SageAttention `v2.2.0` exactly as the notebook already does, after the
Torch pin is final, and build it with `TORCH_CUDA_ARCH_LIST=12.0`.

## Build each graph variant in the I2V cell

Keep the notebook's prompt enhancement, image staging, `resolve_canvas`, and
polling functions. Replace the direct workflow mutation block beginning at
`workflow = json.loads(...)` with:

```python
from integration.pika_flex_colab import configure_pika_flex_graph, graph_report

base_workflow = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

# Run the cell once for each explicit arm. Do not mix both transforms in one graph.
ATTENTION_BACKEND = "dense_int8"  # or "sage"
workflow = configure_pika_flex_graph(
    base_workflow,
    attention_backend=ATTENTION_BACKEND,
    prompt=EFFECTIVE_PROMPT,
    seed=SEED,
    width=WIDTH,
    height=HEIGHT,
    duration_seconds=DURATION_SECONDS,
    first_frame_filename=FIRST_FRAME_INPUT,
    filename_prefix=f"video/MiniMax_H3_{I2V_MODE}_PikaFlex6_{ATTENTION_BACKEND}",
)
print(json.dumps(graph_report(workflow, attention_backend=ATTENTION_BACKEND), indent=2, sort_keys=True))
```

The existing `requests.post`, history polling and MP4 download logic can stay
unchanged. Restart ComfyUI after custom nodes and compiled kernels are
installed; otherwise ComfyUI will not register the new nodes. Before
submitting, query `/object_info` and assert that `H3SpeedKitOptimize` and
`H3VAEInt8Guard` are registered.

## Assets and repository boundaries

Do not put the 20+ GB model files, native INT8 VAE, first-frame images,
`.env`, HF/GitHub tokens or compiled `_native` CUDA binaries in Git. The
repository contains source, graph transforms, tests and pinned revisions. The
notebook downloads the model assets into `/content/ComfyUI/models` using the
HF allowlist, and `snapshot_download` resumes existing files.

For a clean A/B, use identical input bytes, prompt, seed, duration, canvas,
warmup state and native `SaveVideo` output for both arms. The Modal medians
are complete-request measurements; a new notebook timing must be labeled
separately because Colab GPU type, driver clocks, caching and runtime versions
can differ.
