"""Strict ComfyStreamerH3 adapter for the fixed Pika Flex graph."""

import os

from .nodes import PikaFlexStreamingVideoDecode, PikaFlexStreamReport
from .profiler import install as install_profiler

if os.environ.get("PIKA_PROFILE_WORKER") == "1":
    install_profiler()


NODE_CLASS_MAPPINGS = {
    "PikaFlexStreamingVideoDecode": PikaFlexStreamingVideoDecode,
    "PikaFlexStreamReport": PikaFlexStreamReport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PikaFlexStreamingVideoDecode": "Pika Flex Streaming Video Decode",
    "PikaFlexStreamReport": "Pika Flex Stream Report",
}
