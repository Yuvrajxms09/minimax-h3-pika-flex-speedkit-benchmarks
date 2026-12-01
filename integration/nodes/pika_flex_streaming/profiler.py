"""Opt-in PyTorch trace of one complete Pika Flex ComfyUI prompt.

Installed only in the isolated benchmark worker. The request's ``extra_data``
selects one prompt; normal benchmark requests incur only a boolean check.
"""

from __future__ import annotations

import contextvars
import json
import logging
import time
from pathlib import Path


_ACTIVE = contextvars.ContextVar("pika_e2e_profile_active", default=False)
_NODE_WALL = contextvars.ContextVar("pika_e2e_node_wall", default=None)
_MODEL_FORWARD_WALL = contextvars.ContextVar("pika_e2e_model_forward_wall", default=None)
_INSTALLED = False
LOGGER = logging.getLogger("pika_flex_profiler")
PROFILE_DIR = Path("/tmp/comfy/output/profiles")


def install() -> None:
    """Attach profiler scopes to the pinned ComfyUI worker entry points."""
    global _INSTALLED
    if _INSTALLED:
        return
    import execution
    import comfy.sd
    import comfy.ldm.minimax.model
    import torch

    original_execute = execution.execute
    original_prompt = execution.PromptExecutor.execute
    original_vae_encode = comfy.sd.VAE.encode
    original_clip_encode = comfy.sd.CLIP.encode_from_tokens_scheduled
    original_model_forward = comfy.ldm.minimax.model.MiniMaxH3Model.forward

    async def execute_node(server, dynprompt, caches, current_item, extra_data,
                           executed, prompt_id, execution_list, pending_subgraph_results,
                           pending_async_nodes, ui_outputs, asset_manager):
        if not _ACTIVE.get():
            return await original_execute(server, dynprompt, caches, current_item, extra_data,
                                          executed, prompt_id, execution_list,
                                          pending_subgraph_results, pending_async_nodes,
                                          ui_outputs, asset_manager)
        class_type = dynprompt.get_node(current_item)["class_type"]
        label = f"pika/node/{current_item}/{class_type}"
        started = time.perf_counter()
        try:
            with torch.profiler.record_function(label):
                return await original_execute(server, dynprompt, caches, current_item,
                                              extra_data, executed, prompt_id, execution_list,
                                              pending_subgraph_results, pending_async_nodes,
                                              ui_outputs, asset_manager)
        finally:
            _NODE_WALL.get().append({"node_id": current_item, "class_type": class_type,
                                     "wall_ms": (time.perf_counter() - started) * 1000})

    def encode_video(self, *args, **kwargs):
        if not _ACTIVE.get():
            return original_vae_encode(self, *args, **kwargs)
        with torch.profiler.record_function("pika/substage/video_vae_encode"):
            return original_vae_encode(self, *args, **kwargs)

    def encode_text(self, *args, **kwargs):
        if not _ACTIVE.get():
            return original_clip_encode(self, *args, **kwargs)
        with torch.profiler.record_function("pika/substage/text_encode"):
            return original_clip_encode(self, *args, **kwargs)

    def forward_model(self, *args, **kwargs):
        if not _ACTIVE.get():
            return original_model_forward(self, *args, **kwargs)
        started = time.perf_counter()
        try:
            with torch.profiler.record_function("pika/substage/dit_forward"):
                return original_model_forward(self, *args, **kwargs)
        finally:
            _MODEL_FORWARD_WALL.get().append((time.perf_counter() - started) * 1000)

    def execute_prompt(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):
        if extra_data.get("pika_e2e_profile") is not True:
            return original_prompt(self, prompt, prompt_id, extra_data, execute_outputs)
        if not any(node.get("class_type") == "ComfyStreamerH3BenchmarkOutput"
                   for node in prompt.values()):
            raise RuntimeError("Pika E2E profile requires the streaming output graph")
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        node_wall = []
        model_forward_wall = []
        active_token = _ACTIVE.set(True)
        wall_token = _NODE_WALL.set(node_wall)
        forward_token = _MODEL_FORWARD_WALL.set(model_forward_wall)
        started = time.perf_counter()
        try:
            with torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ], record_shapes=False, profile_memory=False, with_stack=False) as profiler:
                original_prompt(self, prompt, prompt_id, extra_data, execute_outputs)
                torch.cuda.synchronize()
        finally:
            _NODE_WALL.reset(wall_token)
            _MODEL_FORWARD_WALL.reset(forward_token)
            _ACTIVE.reset(active_token)
        if not self.success:
            raise RuntimeError("Cannot publish a profiler trace for a failed prompt")
        trace_path = PROFILE_DIR / f"{prompt_id}.trace.json"
        profiler.export_chrome_trace(str(trace_path))
        ranges = []
        for event in profiler.key_averages():
            if event.key.startswith("pika/"):
                ranges.append({
                    "name": event.key,
                    "calls": event.count,
                    "cpu_total_ms": event.cpu_time_total / 1000,
                    "device_total_ms": getattr(event, "device_time_total", 0) / 1000,
                })
        summary = {
            "schema": "pika-flex-e2e-torch-profile/1",
            "prompt_id": prompt_id,
            "diagnostic_only": True,
            "wall_seconds_including_profiler": time.perf_counter() - started,
            "node_wall_ms": node_wall,
            "model_forward_wall_ms": model_forward_wall,
            "torch_ranges": ranges,
            "trace_file": trace_path.name,
            "interpretation": "Node wall times can overlap asynchronous CUDA work. Device totals are summed correlated events and can overlap across streams. NVENC thread timing is in the streaming report. This profiled wall time is not a steady-state benchmark.",
        }
        (PROFILE_DIR / f"{prompt_id}.summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        LOGGER.info("PIKA_E2E_PROFILE_READY prompt_id=%s trace=%s", prompt_id, trace_path)

    execution.execute = execute_node
    execution.PromptExecutor.execute = execute_prompt
    comfy.sd.VAE.encode = encode_video
    comfy.sd.CLIP.encode_from_tokens_scheduled = encode_text
    comfy.ldm.minimax.model.MiniMaxH3Model.forward = forward_model
    _INSTALLED = True
