"""Strict ComfyStreamerH3 adapter for the fixed Pika Flex graph."""

from .nodes import PikaFlexStreamingVideoDecode, PikaFlexStreamReport


NODE_CLASS_MAPPINGS = {
    "PikaFlexStreamingVideoDecode": PikaFlexStreamingVideoDecode,
    "PikaFlexStreamReport": PikaFlexStreamReport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PikaFlexStreamingVideoDecode": "Pika Flex Streaming Video Decode",
    "PikaFlexStreamReport": "Pika Flex Stream Report",
}
