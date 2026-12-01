"""Production output adapter for ComfyStreamerH3's temporal NVENC path.

The adapter intentionally does not replace the sampler or the DiT model. It
starts the upstream bounded encoder, wraps the native Comfy temporal decode,
and hard-fails unless finalized temporal chunks are actually emitted through
Triton RGB24 packing. The output node later consumes the registered encoder
session and publishes the finalized MP4.
"""

from __future__ import annotations

import importlib
import logging
import sys
import time
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("pika_flex_streaming")
_STREAM_MODES = {"temporal_write_part", "temporal_write_part_replay"}


def _stream_imports():
    package_name = None
    for name, module in tuple(sys.modules.items()):
        if (
            module is not None
            and name.endswith("comfystreamerh3")
            and hasattr(module, "NODE_CLASS_MAPPINGS")
        ):
            package_name = name
            break
    if package_name is None:
        custom_nodes_root = Path(__file__).resolve().parents[1]
        if (custom_nodes_root / "comfystreamerh3").is_dir():
            sys.path.insert(0, str(custom_nodes_root))
        for candidate in ("comfystreamerh3", "custom_nodes.comfystreamerh3"):
            try:
                module = importlib.import_module(candidate)
            except ModuleNotFoundError as error:
                if error.name not in {candidate, candidate.split(".")[0]}:
                    raise
                continue
            if hasattr(module, "NODE_CLASS_MAPPINGS"):
                package_name = candidate
                break
    if package_name is None:
        raise RuntimeError(
            "ComfyStreamerH3 is registered but its package namespace is unavailable"
        )

    report = importlib.import_module(f"{package_name}.benchmark_report")
    stream = importlib.import_module(f"{package_name}.decoder_stream")
    compact_output = importlib.import_module(f"{package_name}.compact_output")
    output_packing = importlib.import_module(f"{package_name}.output_packing")
    return {
        "decode_report": report._decode_report,
        "serialize_report": report.serialize_report,
        "abandon_stream": stream.abandon_stream_session,
        "push_finalized": stream.push_finalized_bcthw,
        "register_stream": stream.register_stream_session,
        "start_stream": stream.start_stream_session,
        "wrap_decode": stream.wrap_decode_temporal,
        "probe_encoder": compact_output.probe_encoder,
        "triton_pack_available": output_packing.triton_pack_available,
    }


class PikaFlexStreamReport:
    """Create the explicit run contract consumed by the streaming nodes."""

    RETURN_TYPES = ("H3_RUN_REPORT",)
    RETURN_NAMES = ("report",)
    FUNCTION = "create"
    CATEGORY = "Pika Flex/Benchmark"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "run_nonce": ("STRING", {"default": "", "multiline": False}),
                "seed": ("INT", {"default": 0, "min": 0}),
            }
        }

    def create(self, run_nonce: str, seed: int):
        if not isinstance(run_nonce, str) or not run_nonce.strip():
            raise ValueError("Pika Flex streaming requires a unique run_nonce")
        if type(seed) is not int or seed < 0:
            raise ValueError("Pika Flex streaming seed must be a non-negative integer")
        imports = _stream_imports()
        encoder_probe = imports["probe_encoder"]("h264_nvenc")
        if encoder_probe.get("available") is not True:
            raise RuntimeError(f"Pika Flex streaming h264_nvenc preflight failed: {encoder_probe!r}")
        triton_available, triton_reason = imports["triton_pack_available"]()
        if not triton_available:
            raise RuntimeError(
                f"Pika Flex streaming Triton RGB24 preflight failed: {triton_reason}"
            )
        try:
            from comfy_api.latest import InputImpl
        except Exception as error:
            raise RuntimeError(
                "Pika Flex streaming requires comfy_api.latest.InputImpl"
            ) from error
        if not callable(getattr(InputImpl, "VideoFromFile", None)):
            raise RuntimeError("Pika Flex streaming requires InputImpl.VideoFromFile")
        report = {
            "schema_version": 1,
            "run_nonce": run_nonce.strip(),
            "seed": seed,
            "status": "CREATED",
            "benchmark_output_backend": "nvenc",
            "run_knobs": {
                "comfystreamer_temporal_nvenc": True,
                "stream_finalized_tiles": True,
                "overlap_output": True,
                "fused_output_pack": True,
                "output_host_copy": "pinned",
                "retain_final_frame_only": True,
                "encode_backend": "nvenc",
                "fps": 24.0,
                "audio_overlap": False,
                "audio_execution": "serial_comfyui_node",
            },
            "output_preflight": {
                "h264_nvenc": encoder_probe,
                "triton_rgb24_packing": {"available": True},
                "file_backed_video_wrapper": "comfy_api.latest.InputImpl.VideoFromFile",
            },
        }
        LOGGER.info(
            "PIKA_STREAM_REPORT_CREATED nonce=%s backend=nvenc fused_output_pack=true "
            "output_host_copy=pinned preflight=h264_nvenc,triton,file_wrapper",
            report["run_nonce"],
        )
        return (report,)


class PikaFlexStreamingVideoDecode:
    """Decode the fixed Pika latent while streaming finalized chunks to NVENC."""

    RETURN_TYPES = ("IMAGE", "H3_RUN_REPORT")
    RETURN_NAMES = ("images", "report")
    FUNCTION = "decode"
    CATEGORY = "Pika Flex/Benchmark"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "report": ("H3_RUN_REPORT",),
                "audio_vae": ("VAE",),
            }
        }

    def decode(self, samples, vae, report, audio_vae):
        imports = _stream_imports()
        if not isinstance(report, dict):
            raise TypeError("Pika Flex streaming report must be a dict")
        nonce = report.get("run_nonce")
        if not isinstance(nonce, str) or not nonce:
            raise ValueError("Pika Flex streaming report has no run_nonce")
        if getattr(getattr(vae, "device", None), "type", None) != "cuda":
            raise RuntimeError("Pika Flex streaming requires a CUDA video VAE")
        if audio_vae is None:
            raise RuntimeError("Pika Flex streaming requires the production audio VAE")

        started = time.perf_counter()
        stream_session = None
        previous_device = getattr(vae, "output_device", None)
        try:
            stream_session, stream_info = imports["start_stream"](
                encode_backend="nvenc",
                fps=24.0,
                fused_output_pack=True,
                audio_sample_rate=44100,
            )
            if stream_session is None or stream_info.get("mode") == "skipped_reference":
                raise RuntimeError("Pika Flex streaming did not create an NVENC session")
            imports["register_stream"](nonce, stream_session)
            LOGGER.info(
                "PIKA_STREAM_DECODE_START nonce=%s codec=%s fused_output_pack=%s",
                nonce,
                stream_session.codec,
                stream_session.fused_output_pack,
            )

            # ComfyUI 0.39's global model-cache loader is not thread-safe.
            # The optional upstream side-stream audio decode can race a video
            # VAE load and corrupt current_loaded_models. The requested
            # optimization is the video decode/pack/NVENC path, so audio stays
            # on the normal ComfyUI node boundary.
            LOGGER.info(
                "PIKA_STREAM_AUDIO_MODE nonce=%s mode=serial_comfyui_node "
                "reason=comfyui_039_model_loader_thread_safety",
                nonce,
            )

            from nodes import VAEDecode

            vae.output_device = vae.device

            def emit(part):
                imports["push_finalized"](
                    stream_session,
                    part,
                    fused_output_pack=True,
                )

            with imports["wrap_decode"](vae, emit, retain_cpu=False) as wrap_meta:
                mode = wrap_meta.get("mode")
                if mode not in _STREAM_MODES:
                    raise RuntimeError(
                        "Pika Flex streaming requires native temporal decode; "
                        f"got {mode!r}"
                    )
                result, updated = imports["decode_report"](
                    report,
                    "video_decode",
                    lambda: VAEDecode().decode(vae, samples),
                )

            if stream_session.frame_count <= 0:
                raise RuntimeError("Pika Flex streaming emitted no finalized video frames")
            if stream_session.output_pack_report.get("backend") != "triton":
                raise RuntimeError(
                    "Pika Flex streaming did not prove Triton RGB24 packing: "
                    f"{stream_session.output_pack_report!r}"
                )
            updated = imports["serialize_report"](updated)
            updated.setdefault("run_knobs", {}).update(
                stream_finalized_tiles=True,
                overlap_output=True,
                encode_backend="nvenc",
                fused_output_pack=True,
                output_host_copy="pinned",
                retain_final_frame_only=True,
                audio_overlap=False,
                audio_execution="serial_comfyui_node",
            )
            updated["stream_decode_mode"] = mode
            updated["stream_encode_requested"] = "nvenc"
            updated["fused_output_pack_requested"] = True
            updated["output_host_copy"] = "pinned"
            updated["stream_encode"] = {
                **stream_info,
                "encode_backend": "nvenc",
                "mode": mode,
                "frames_queued": int(stream_session.frame_count),
            }
            decoded_frames = int(result.shape[0])
            if decoded_frames <= 0:
                raise RuntimeError("Pika Flex streaming decode returned no frames")
            updated["decoded_image_retention"] = {
                "mode": "final_frame",
                "decoded_frames": decoded_frames,
                "returned_frames": 1,
                "float_host_bytes_avoided": int(
                    (result.numel() - result[-1:].numel()) * result.element_size()
                ),
            }
            updated["frames"] = decoded_frames
            LOGGER.info(
                "PIKA_STREAM_DECODE_READY nonce=%s mode=%s frames=%d returned_frames=1 "
                "triton=true pinned_copy=true",
                nonce,
                mode,
                stream_session.frame_count,
            )
            updated.setdefault("timings_ms", {})["stream_decode_adapter"] = (
                time.perf_counter() - started
            ) * 1000.0
            return result[-1:].clone(), updated
        except Exception:
            if stream_session is not None:
                imports["abandon_stream"](nonce)
            LOGGER.exception("PIKA_STREAM_DECODE_FAILED nonce=%s", nonce)
            raise
        finally:
            if previous_device is not None:
                vae.output_device = previous_device
