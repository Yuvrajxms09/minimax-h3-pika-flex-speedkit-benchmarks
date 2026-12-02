import unittest
from pathlib import Path

from .pika_flex_workflow import (
    WorkflowContractError,
    build_variant,
    graph_sha256,
    load_manifest,
    load_workflow,
    apply_comfystreamer_output_stream,
    validate_production_graph,
    validate_comfystreamer_output_graph,
    validate_variant_combination,
    validate_variant,
)


ROOT = Path(__file__).resolve().parent


class PikaFlexWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest(ROOT / "pika_flex_optimization_manifest.json")
        cls.graph = load_workflow(ROOT / "workflows" / "i2v_v1_pika_flex.json")

    def test_source_graph_is_the_fixed_production_contract(self):
        validate_production_graph(self.graph)

    def test_rowchunk_is_inserted_after_lora(self):
        graph = build_variant(self.graph, "rowchunk_2048", manifest=self.manifest)
        validate_variant(graph, "rowchunk_2048")
        guider_model = graph["105:16"]["inputs"]["model"]
        patch = graph[str(guider_model[0])]
        self.assertEqual(patch["class_type"], "H3Int8RowChunk")
        self.assertEqual(patch["inputs"], {"model": ["122", 0], "chunk_rows": 2048})
        self.assertEqual(graph["122"]["inputs"]["strength_model"], 1.0)
        self.assertEqual(graph["121"]["inputs"]["sage_attention"], "auto")

    def test_rowchunk_thresholds_are_explicit_and_preserve_sage(self):
        for chunk_rows in (1024, 2048, 4096):
            variant = f"rowchunk_{chunk_rows}"
            graph = build_variant(self.graph, variant, manifest=self.manifest)
            validate_variant(graph, variant, manifest=self.manifest)
            patch = graph[str(graph["105:16"]["inputs"]["model"][0])]
            self.assertEqual(patch["class_type"], "H3Int8RowChunk")
            self.assertEqual(patch["inputs"]["chunk_rows"], chunk_rows)
            self.assertEqual(graph["121"]["class_type"], "PathchSageAttentionKJ")

    def test_pyopt_replaces_only_video_vae(self):
        graph = build_variant(self.graph, "pyopt_fp16", manifest=self.manifest)
        validate_variant(graph, "pyopt_fp16")
        self.assertEqual(graph["105:11"]["class_type"], "H3VAEPyOptLoader")
        self.assertEqual(graph["105:11"]["inputs"]["vae_name"], "minimax_h3_video_vae_fp16.safetensors")
        self.assertTrue(graph["105:11"]["inputs"]["decode_fusions"])
        self.assertFalse(graph["105:11"]["inputs"]["int8_decode"])
        self.assertEqual(graph["105:24"]["class_type"], "VAELoader")
        self.assertEqual(graph["105:24"]["inputs"]["vae_name"], "minimax_h3_audio_vae_fp32.safetensors")

    def test_combined_variant_preserves_both_boundaries(self):
        graph = build_variant(self.graph, "rowchunk_pyopt_2048", manifest=self.manifest)
        validate_variant(graph, "rowchunk_pyopt_2048")
        self.assertEqual(graph["105:11"]["class_type"], "H3VAEPyOptLoader")
        self.assertEqual(graph[str(graph["105:16"]["inputs"]["model"][0])]["class_type"], "H3Int8RowChunk")

    def test_rapid_fused_linears_preserve_sage_and_lora(self):
        graph = build_variant(self.graph, "rapid_h3_sm120", manifest=self.manifest)
        validate_variant(graph, "rapid_h3_sm120")
        guider_model = graph["105:16"]["inputs"]["model"]
        rapid = graph[str(guider_model[0])]
        self.assertEqual(rapid["class_type"], "RapidH3LinearQuant")
        self.assertEqual(rapid["inputs"]["model"], ["122", 0])
        self.assertEqual(rapid["inputs"]["mode"], "int8_rot")
        self.assertEqual(rapid["inputs"]["targets"], "qkv_proj,out_proj,fc1,fc2")
        self.assertEqual(graph["121"]["inputs"]["sage_attention"], "auto")

    def test_diT_patch_owners_are_not_combinable(self):
        invalid = (
            ("rowchunk_2048", "speedkit_sm120"),
            ("rowchunk_2048", "rapid_h3_sm120"),
            ("rapid_h3_sm120", "speedkit_sm120"),
        )
        for variants in invalid:
            with self.subTest(variants=variants):
                with self.assertRaisesRegex(WorkflowContractError, "cannot be combined"):
                    validate_variant_combination(variants, manifest=self.manifest)

    def test_vae_only_composition_remains_allowed(self):
        validate_variant_combination(
            ("rapid_h3_sm120", "pyopt_fp16"),
            manifest=self.manifest,
        )

    def test_rapid_attention_is_explicit_ab(self):
        graph = build_variant(self.graph, "rapid_h3_int8_attention_190_ab", manifest=self.manifest)
        validate_variant(graph, "rapid_h3_int8_attention_190_ab")
        attention = graph[str(graph["105:16"]["inputs"]["model"][0])]
        self.assertEqual(attention["class_type"], "RapidH3Int8Attention")
        self.assertEqual(attention["inputs"]["config"], 190)
        self.assertEqual(graph["121"]["inputs"]["sage_attention"], "auto")

    def test_rapid_attention_strict_ab_uses_explicit_adapter_node(self):
        graph = build_variant(
            self.graph,
            "rapid_h3_int8_attention_190_strict_ab",
            manifest=self.manifest,
        )
        validate_variant(graph, "rapid_h3_int8_attention_190_strict_ab", manifest=self.manifest)
        attention = graph[str(graph["105:16"]["inputs"]["model"][0])]
        self.assertEqual(attention["class_type"], "PikaFlexRapidH3Int8Attention")
        self.assertEqual(attention["inputs"]["config"], 190)

    def test_speedkit_removes_conflicting_sage_override(self):
        graph = build_variant(self.graph, "speedkit_sm120", manifest=self.manifest)
        validate_variant(graph, "speedkit_sm120")
        self.assertNotIn("121", graph)
        speedkit = graph[str(graph["105:16"]["inputs"]["model"][0])]
        self.assertEqual(speedkit["class_type"], "H3SpeedKitOptimize")
        self.assertEqual(speedkit["inputs"]["model"], ["122", 0])
        self.assertTrue(speedkit["inputs"]["strict"])
        self.assertEqual(speedkit["inputs"]["attention_backend"], "dense_int8")
        self.assertTrue(speedkit["inputs"]["release_embeddings"])

    def test_speedkit_sage_retains_sage_and_selects_sage_backend(self):
        from .pika_flex_workflow import apply_speedkit_sm120_with_sage

        graph = apply_speedkit_sm120_with_sage(self.graph)
        speedkit_ref = graph["105:16"]["inputs"]["model"]
        speedkit = graph[str(speedkit_ref[0])]
        self.assertEqual(speedkit["class_type"], "H3SpeedKitOptimize")
        self.assertEqual(speedkit["inputs"]["model"], ["122", 0])
        self.assertEqual(speedkit["inputs"]["attention_backend"], "sage")
        self.assertTrue(speedkit["inputs"]["release_embeddings"])
        self.assertEqual(graph["122"]["inputs"]["model"], ["121", 0])

    def test_native_int8_vae_can_be_qualified_with_sage(self):
        from .pika_flex_workflow import (
            apply_speedkit_native_int8_vae,
            validate_speedkit_sage_graph,
        )

        graph = apply_speedkit_native_int8_vae(
            self.graph, attention_backend="sage",
        )
        validate_speedkit_sage_graph(graph)
        self.assertEqual(
            graph["105:11"]["inputs"]["vae_name"],
            "minimax_h3_video_vae_int8_convrot.safetensors",
        )
        self.assertEqual(graph["122"]["inputs"]["model"], ["121", 0])
        speedkit = graph[str(graph["105:16"]["inputs"]["model"][0])]
        self.assertEqual(speedkit["inputs"]["attention_backend"], "sage")
        self.assertEqual(graph["105:10"]["inputs"]["vae"], ["160", 0])
        self.assertEqual(graph["105:104"]["inputs"]["vae"], ["160", 0])

    def test_native_int8_vae_can_use_direct_loader_path(self):
        from .pika_flex_workflow import apply_speedkit_native_int8_vae

        graph = apply_speedkit_native_int8_vae(
            self.graph,
            attention_backend="sage",
            include_vae_guard=False,
        )
        self.assertNotIn("160", graph)
        self.assertEqual(graph["105:10"]["inputs"]["vae"], ["105:11", 0])
        self.assertEqual(graph["105:104"]["inputs"]["vae"], ["105:11", 0])

    def test_comfystreamer_output_preserves_native_vae_and_replaces_only_output_boundary(self):
        from .pika_flex_workflow import apply_speedkit_native_int8_vae

        graph = apply_speedkit_native_int8_vae(
            self.graph, attention_backend="dense_int8",
        )
        graph = apply_comfystreamer_output_stream(graph)
        validate_comfystreamer_output_graph(graph)
        self.assertNotIn("92", graph)
        self.assertEqual(graph["105:10"]["class_type"], "PikaFlexStreamingVideoDecode")
        self.assertEqual(graph["105:10"]["inputs"]["vae"], ["160", 0])
        self.assertEqual(graph["105:23"]["class_type"], "ComfyStreamerH3BenchmarkVAEDecodeAudio")
        self.assertEqual(graph["105:91"]["class_type"], "ComfyStreamerH3BenchmarkOutput")
        self.assertEqual(graph["105:91"]["inputs"]["output_backend"], "nvenc")
        report_id = next(
            node_id for node_id, node in graph.items()
            if node.get("class_type") == "PikaFlexStreamReport"
        )
        self.assertEqual(graph["105:10"]["inputs"]["report"], [report_id, 0])

    def test_speedkit_can_disable_embedding_release_for_experimental_h3_revision(self):
        from .pika_flex_workflow import apply_speedkit_sm120

        graph = apply_speedkit_sm120(self.graph, release_embeddings=False)
        speedkit_ref = graph["105:16"]["inputs"]["model"]
        speedkit = graph[str(speedkit_ref[0])]
        self.assertFalse(speedkit["inputs"]["release_embeddings"])

    def test_flashattention_is_strict_h3_ab_with_sage_preserved(self):
        graph = build_variant(self.graph, "flashattention_ab", manifest=self.manifest)
        validate_variant(graph, "flashattention_ab")
        flash = graph[str(graph["105:16"]["inputs"]["model"][0])]
        self.assertEqual(flash["class_type"], "PikaFlexFlashAttention")
        self.assertEqual(flash["inputs"]["model"], ["122", 0])
        self.assertEqual(graph["121"]["inputs"]["sage_attention"], "auto")
        self.assertFalse(any(
            node.get("class_type") == "ModelSparseAttention"
            for node in graph.values() if isinstance(node, dict)
        ))

    def test_cuda_graph_wraps_only_the_pyopt_video_vae(self):
        graph = build_variant(self.graph, "compile_cuda_graph", manifest=self.manifest)
        validate_variant(graph, "compile_cuda_graph")
        self.assertEqual(graph["105:11"]["class_type"], "H3VAEPyOptLoader")
        wrapper_ref = graph["105:10"]["inputs"]["vae"]
        self.assertEqual(graph["105:104"]["inputs"]["vae"], wrapper_ref)
        wrapper = graph[str(wrapper_ref[0])]
        self.assertEqual(wrapper["class_type"], "PikaFlexVAEStaticGraph")
        self.assertEqual(wrapper["inputs"], {
            "vae": ["105:11", 0], "enabled": True, "warmup": 3,
        })
        self.assertEqual(graph["105:11"]["inputs"]["cache_namespace"], "pika_flex_cuda_graph")
        self.assertEqual(graph["105:23"]["inputs"]["vae"], ["105:24", 0])

    def test_instrumentation_is_not_a_plain_performance_graph(self):
        graph = build_variant(self.graph, "rapid_h3_linear_sage_instrumented", manifest=self.manifest)
        validate_variant(graph, "rapid_h3_linear_sage_instrumented")
        timer = graph[str(graph["105:16"]["inputs"]["model"][0])]
        self.assertEqual(timer["class_type"], "RapidH3StepTimer")
        self.assertEqual(set(timer["inputs"]), {"model"})

    def test_tensorrt_requires_an_actual_engine_name(self):
        with self.assertRaises(WorkflowContractError):
            build_variant(self.graph, "tensorrt_vae", manifest=self.manifest)
        with self.assertRaisesRegex(WorkflowContractError, "encoder engine"):
            build_variant(
                self.graph,
                "tensorrt_vae",
                manifest=self.manifest,
                decoder_engine="h3/video_decoder_576x1024.engine",
            )
        graph = build_variant(
            self.graph,
            "tensorrt_vae",
            manifest=self.manifest,
            decoder_engine="h3/video_decoder_576x1024.engine",
            encoder_engine="h3/video_encoder_576x1024.engine",
        )
        validate_variant(graph, "tensorrt_vae", manifest=self.manifest)
        self.assertEqual(graph["105:11"]["class_type"], "MiniMaxH3TRTVAELoader")
        self.assertEqual(graph["105:11"]["inputs"]["encoder"], "h3/video_encoder_576x1024.engine")

    def test_runtime_only_variant_is_not_emitted_as_baseline(self):
        with self.assertRaisesRegex(WorkflowContractError, "no graph-integrated"):
            build_variant(self.graph, "rapid_h3_vae_fast4", manifest=self.manifest)

    def test_graph_hash_is_stable(self):
        first = build_variant(self.graph, "rowchunk_2048", manifest=self.manifest)
        second = build_variant(self.graph, "rowchunk_2048", manifest=self.manifest)
        self.assertEqual(graph_sha256(first), graph_sha256(second))


if __name__ == "__main__":
    unittest.main()
