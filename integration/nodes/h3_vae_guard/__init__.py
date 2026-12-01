"""Strict evidence node for the native MiniMax H3 INT8 ConvRot video VAE."""

import logging

import torch


LOGGER = logging.getLogger("h3_vae_guard")


class H3VAEInt8Guard:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "check"
    CATEGORY = "MiniMax_H3/Acceleration"

    def check(self, vae):
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        from comfy.quant_ops import QuantizedTensor

        model = vae.first_stage_model
        if not isinstance(model, MiniMaxH3VideoVAE):
            raise TypeError(f"Expected native MiniMaxH3VideoVAE, got {type(model).__name__}")
        blocks = model.decoder.transformer_blocks
        if len(blocks) != 36:
            raise RuntimeError(f"Expected 36 production VAE decoder blocks, got {len(blocks)}")
        checked = 0
        for index, block in enumerate(blocks):
            for name, layer in (
                ("qkv", block.attn.to_qkv),
                ("attention_out", block.attn.to_out),
                ("ffn_up", block.ff.w1),
                ("ffn_down", block.ff.w2),
            ):
                weight = layer.weight
                params = getattr(weight, "_params", None)
                qdata = getattr(weight, "_qdata", None)
                if (
                    not isinstance(weight, QuantizedTensor)
                    or getattr(weight, "_layout_cls", None) != "TensorWiseINT8Layout"
                    or qdata is None or qdata.dtype != torch.int8
                    or params is None or not params.convrot
                    or params.convrot_groupsize != 256
                    or params.scale.dtype != torch.float32
                    or params.scale.numel() != layer.out_features
                ):
                    raise RuntimeError(
                        f"VAE block {index} {name} is not INT8 ConvRot with FP32 per-row scales"
                    )
                checked += 1
        LOGGER.info("H3 VAE guard verified %d/144 INT8 ConvRot decoder linears across 36 blocks", checked)
        return (vae,)


NODE_CLASS_MAPPINGS = {"H3VAEInt8Guard": H3VAEInt8Guard}
NODE_DISPLAY_NAME_MAPPINGS = {"H3VAEInt8Guard": "MiniMax H3 INT8 VAE Guard"}
