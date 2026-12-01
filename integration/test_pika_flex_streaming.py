import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


NODES_ROOT = Path(__file__).resolve().parent / "nodes"
if str(NODES_ROOT) not in sys.path:
    sys.path.insert(0, str(NODES_ROOT))

from pika_flex_streaming import nodes  # noqa: E402


class PikaFlexStreamingAdapterTest(unittest.TestCase):
    def test_stream_report_is_explicit_and_bounded(self):
        fake_imports = {
            "probe_encoder": lambda codec: {"codec": codec, "available": True},
            "triton_pack_available": lambda: (True, "available"),
        }
        fake_input_impl = types.SimpleNamespace(VideoFromFile=lambda path: path)
        comfy_api = types.ModuleType("comfy_api")
        comfy_api.__path__ = []
        comfy_latest = types.ModuleType("comfy_api.latest")
        comfy_latest.InputImpl = fake_input_impl
        with patch.object(nodes, "_stream_imports", return_value=fake_imports), \
             patch.dict(sys.modules, {"comfy_api": comfy_api, "comfy_api.latest": comfy_latest}):
            report, = nodes.PikaFlexStreamReport().create("nonce", 17)
        self.assertEqual(report["benchmark_output_backend"], "nvenc")
        self.assertTrue(report["run_knobs"]["fused_output_pack"])
        self.assertEqual(report["run_knobs"]["output_host_copy"], "pinned")
        self.assertTrue(report["run_knobs"]["retain_final_frame_only"])
        self.assertFalse(report["run_knobs"]["audio_overlap"])
        self.assertEqual(report["run_knobs"]["audio_execution"], "serial_comfyui_node")

    def test_resolves_loaded_comfystreamer_namespace(self):
        custom_nodes = types.ModuleType("custom_nodes")
        custom_nodes.__path__ = []
        package = types.ModuleType("custom_nodes.comfystreamerh3")
        package.__path__ = []
        package.NODE_CLASS_MAPPINGS = {}
        submodules = {
            "benchmark_report": {
                "_decode_report": lambda *_args, **_kwargs: None,
                "serialize_report": lambda value: value,
            },
            "decoder_stream": {
                "abandon_stream_session": lambda *_: None,
                "push_finalized_bcthw": lambda *_args, **_kwargs: None,
                "register_stream_session": lambda *_args, **_kwargs: None,
                "start_stream_session": lambda *_args, **_kwargs: None,
                "wrap_decode_temporal": lambda *_args, **_kwargs: None,
            },
            "compact_output": {
                "probe_encoder": lambda codec: {"codec": codec, "available": True},
            },
            "output_packing": {
                "triton_pack_available": lambda: (True, "available"),
            },
        }
        fake_modules = {
            "custom_nodes": custom_nodes,
            "custom_nodes.comfystreamerh3": package,
        }
        for suffix, members in submodules.items():
            module = types.ModuleType(f"custom_nodes.comfystreamerh3.{suffix}")
            for name, value in members.items():
                setattr(module, name, value)
            fake_modules[module.__name__] = module

        with patch.dict(sys.modules, fake_modules, clear=False):
            imports = nodes._stream_imports()
        self.assertIs(
            imports["start_stream"],
            fake_modules["custom_nodes.comfystreamerh3.decoder_stream"].start_stream_session,
        )
        self.assertNotIn("start_audio", imports)
        self.assertNotIn("abandon_audio", imports)


if __name__ == "__main__":
    unittest.main()
