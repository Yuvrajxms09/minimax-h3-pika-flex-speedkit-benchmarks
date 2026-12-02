import unittest

from integration.pika_flex_colab import build_pika_flex_graph, configure_pika_flex_graph
from integration.pika_flex_workflow import WorkflowContractError, load_workflow


class PikaFlexColabGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = load_workflow()

    def test_dense_native_int8_graph_removes_sage(self):
        graph = build_pika_flex_graph(self.workflow, attention_backend="dense_int8")
        self.assertNotIn("121", graph)
        self.assertEqual(graph["122"]["inputs"]["model"], ["105:6", 0])
        self.assertEqual(
            graph["105:11"]["inputs"]["vae_name"],
            "minimax_h3_video_vae_int8_convrot.safetensors",
        )
        self.assertEqual(
            graph["122"]["inputs"]["lora_name"],
            "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors",
        )
        self.assertEqual(graph["122"]["inputs"]["strength_model"], 1.0)
        self.assertEqual(graph["160"]["class_type"], "H3VAEInt8Guard")
        speedkit_id = graph["105:16"]["inputs"]["model"][0]
        self.assertEqual(graph[speedkit_id]["inputs"]["attention_backend"], "dense_int8")

    def test_sage_native_int8_graph_retains_sage(self):
        graph = build_pika_flex_graph(self.workflow, attention_backend="sage")
        self.assertIn("121", graph)
        self.assertEqual(graph["122"]["inputs"]["model"], ["121", 0])
        speedkit_id = graph["105:16"]["inputs"]["model"][0]
        self.assertEqual(graph[speedkit_id]["inputs"]["attention_backend"], "sage")
        self.assertEqual(graph["160"]["class_type"], "H3VAEInt8Guard")

    def test_configure_preserves_fixed_pika_contract(self):
        graph = configure_pika_flex_graph(
            self.workflow,
            attention_backend="dense_int8",
            prompt="make the subject move",
            seed=7,
            width=704,
            height=704,
            duration_seconds=5.0,
            first_frame_filename="reference.webp",
        )
        self.assertEqual(graph["105:104"]["inputs"]["first_frame"], ["114", 0])
        self.assertEqual(graph["105:104"]["inputs"]["prompt"], "make the subject move")
        self.assertEqual(graph["151"]["inputs"]["value"], 704)
        self.assertEqual(graph["152"]["inputs"]["value"], 704)
        self.assertEqual(graph["105:15"]["inputs"]["noise_seed"], 7)
        self.assertEqual(graph["105:111"]["inputs"]["value"], 5.0)

    def test_unknown_attention_fails_closed(self):
        with self.assertRaises(WorkflowContractError):
            build_pika_flex_graph(self.workflow, attention_backend="sol")


if __name__ == "__main__":
    unittest.main()
