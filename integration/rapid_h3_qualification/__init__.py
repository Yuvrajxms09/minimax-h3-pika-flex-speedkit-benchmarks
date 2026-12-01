"""Explicit strict Rapid-H3 custom-attention adapter for the A/B graph."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import threading


_LOCK = threading.Lock()
_CALLS = 0


def _rapid_h3_module():
    """Return the pinned Rapid-H3 custom-node module loaded by ComfyUI.

    ComfyUI v0.39 loads directory custom nodes from their absolute path rather
    than making ``custom_nodes`` importable as a package.  A normal
    ``from rapid_h3 import ...`` therefore depends on incidental ``sys.path``
    state and fails when this adapter is executed later from a graph.  Reuse
    ComfyUI's already-loaded module when available; otherwise load the pinned
    package from its explicit sibling directory with a real package spec so
    Rapid-H3's relative imports remain valid.
    """
    package_dir = Path(os.environ.get("RAPID_H3_PACKAGE_DIR", Path(__file__).resolve().parent.parent / "rapid_h3"))
    module_key = str(package_dir).replace(".", "_x_")
    loaded = sys.modules.get(module_key)
    if loaded is not None and hasattr(loaded, "RapidH3Int8Attention"):
        return loaded

    module_name = "pika_flex_rapid_h3_upstream"
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return loaded

    init_file = package_dir / "__init__.py"
    if not init_file.is_file():
        raise RuntimeError(f"Pinned Rapid-H3 package is missing: {init_file}")
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_file,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not construct an import spec for Rapid-H3: {init_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    print(f"[rapid-h3-qualification] loaded pinned package from {init_file}", flush=True)
    return module


def _supported_shape(args, kwargs) -> bool:
    if len(args) < 3:
        return False
    q, k, v = args[:3]
    mask = kwargs.get("mask", args[4] if len(args) > 4 else None)
    return bool(
        mask is None
        and kwargs.get("skip_reshape")
        and getattr(q, "dim", lambda: -1)() == 4
        and q.shape[0] == 1
        and q.shape == k.shape == v.shape
        and q.shape[-1] == 128
        and q.shape[2] >= 1024
        and str(q.dtype).endswith("bfloat16")
    )


class PikaFlexRapidH3Int8Attention:
    """Rapid-H3 attention with an explicit no-delegation qualification contract."""

    CATEGORY = "Rapid-H3"
    FUNCTION = "patch"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "config": ("INT", {"default": 190, "min": 0, "max": 299}),
            },
            "optional": {"exact_rows": ("STRING", {"default": ""})},
        }

    def patch(self, model, config, exact_rows=""):
        # Resolve the dependency only when the graph uses this explicit node,
        # after all custom nodes have registered.  The resolver is explicit
        # because ComfyUI v0.39 does not expose custom-node directories as
        # ordinary top-level Python packages.
        RapidH3Int8Attention = _rapid_h3_module().RapidH3Int8Attention

        if exact_rows:
            raise RuntimeError("Pika Flex Rapid-H3 qualification forbids exact_rows overrides")
        result = RapidH3Int8Attention().patch(model, config, exact_rows)
        patched_model = result[0]
        options = patched_model.model_options["transformer_options"]
        upstream_override = options["optimized_attention_override"]
        config_id = int(config) % 100

        def strict_override(func, *args, **kwargs):
            global _CALLS
            if not _supported_shape(args, kwargs):
                raise RuntimeError(
                    "Pika Flex Rapid-H3 custom attention rejected an unsupported "
                    "shape/mask/layout instead of delegating to Sage or SDPA"
                )
            with _LOCK:
                _CALLS += 1
                call_number = _CALLS
            q = args[0]
            print(
                f"[rapid-h3-qualification] custom_int8_attention call={call_number} "
                f"shape={list(q.shape)} config={config_id}",
                flush=True,
            )
            return upstream_override(func, *args, **kwargs)

        # Rapid-H3's fused block reads these explicit attributes from the
        # active override to select its fused Q/K RMSNorm+RoPE pre-pass.
        for attribute in ("rapidh3_rmsrope", "rapidh3_rrcheck"):
            if hasattr(upstream_override, attribute):
                setattr(strict_override, attribute, getattr(upstream_override, attribute))
        options["optimized_attention_override"] = strict_override
        print(
            f"[rapid-h3-qualification] strict adapter active config={config_id}",
            flush=True,
        )
        return result


NODE_CLASS_MAPPINGS = {
    "PikaFlexRapidH3Int8Attention": PikaFlexRapidH3Int8Attention,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PikaFlexRapidH3Int8Attention": "Pika Flex Rapid-H3 INT8 Attention (strict A/B)",
}
